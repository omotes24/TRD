# common.py -- shared by the scripts of this directory: command line, one ID dataset with its denoiser and its development images, the bank of
#   5,000 training images, and the parts of the score.
#
#   Development images: val1 (OOD datasets that are not evaluated with the same ID dataset) and val2 (held-out images of those that are), noise
#   seed 0.  The bank holds 5,000 training images (trd.descriptors.dev_bank_indices).  Everything else is the method of the paper (trd/).
#   Keys in the output files (as in results/): 'f' = descriptor f_1, 'z' = descriptor f_2; rows 'devall-' and 'sel-' = val1 (ID, OOD), 'fresh-' = val2.
import os, sys, json, time, argparse
import numpy as np, torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
from trd import models                                                                                                      # noqa: E402
from trd.descriptors import Extractor, SYMMETRIES, TRANSFORMS, bank_indices, dev_bank_indices, shared_noise, to_tensor     # noqa: E402,F401
from trd.score import auroc, build_bank, fpr95, neg_log_dist                                                                # noqa: E402,F401

torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
CONFIG = json.load(open(os.path.join(REPO, 'configs', 'models.json'))); KEYS = list(CONFIG)
T = TRANSFORMS['transp']; T0 = time.time()


def log(*s): print(f'[{time.time() - T0:5.0f}s]', *s, flush=True)


def arguments(doc, *extra, model=True):
    """--model KEY --data DIR (uint8 arrays) --ckpt DIR (checkpoints) --out DIR [--device cuda:0], and the extra options [(flag, keywords), ...]"""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    if model: p.add_argument('--model', choices=KEYS)
    for flag, kw in extra: p.add_argument(flag, **kw)
    p.add_argument('--data'); p.add_argument('--ckpt'); p.add_argument('--out', required=True); p.add_argument('--device', default='cuda:0')
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True); return a


def natural(name): return '__' not in name and 'synth' not in name


def split_rows(split, key): return json.load(open(os.path.join(REPO, 'splits', split, f'{key}.json')))


def permute_weights(net):
    """Permutes the weights of every parameter tensor within the tensor (seed 0)."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in net.parameters():
            if p.numel() > 1: p.copy_(p.detach().flatten()[torch.randperm(p.numel(), generator=g).to(p.device)].view_as(p))


class Setting:
    """One ID dataset: denoiser, training images, development images, and the two descriptors (f_1 raw, in float32)."""
    def __init__(self, key, a, seed=0, fp16=True, permute=False, extractor=True, **changes):
        self.key, self.cfg, self.data, self.dev, self.seed = key, dict(CONFIG[key], **changes), a.data, torch.device(a.device), seed; self.batch = min(self.cfg['batch'], 250)
        self.den, self.net = models.load(self.cfg['kind'], os.path.join(a.ckpt, self.cfg['checkpoint']), self.dev, fp16=fp16)
        if permute: permute_weights(self.net)
        self.train = self.array(self.cfg['train']); self.bank_idx = dev_bank_indices(len(self.train))
        if extractor: self.ex = Extractor(self.den, self.net, self.cfg['readout'], to_tensor(np.array(self.train[:2]), self.dev), seed, half=False)
        v1, v2 = split_rows('val1', key), split_rows('val2', key); self.rows = v1 + v2; self.id1, self.id2 = v1[0][0], v2[0][0]
        self.ood1 = [r[0] for r in v1[1:] if natural(r[0])]; self.ood2 = [r[0] for r in v2[1:] if natural(r[0])]

    def array(self, name): return np.load(os.path.join(self.data, f'{name}.npy'), mmap_mode='r')

    def tensor(self, images, idx, transform='none'):
        return TRANSFORMS[transform](to_tensor(np.stack([images[int(j)] for j in idx]), self.dev))

    def batches(self, images, idx, transform='none', batch=None):
        n = batch or self.batch
        for i in range(0, len(idx), n): yield self.tensor(images, idx[i:i + n], transform)

    def describe(self, images, idx, transform='none', then=None):
        """raw descriptors (f_1 [n, 2C], f_2 [n, b_2], float32 arrays) of images[idx] after the row's transform and then the map `then`"""
        F1, F2 = [], []
        for x in self.batches(images, idx, transform): f1, f2 = self.ex(x if then is None else then(x)); F1.append(f1); F2.append(f2)
        return np.concatenate(F1), np.concatenate(F2)

    def bank_describe(self, then=None): return self.describe(self.train, self.bank_idx, 'none', then)


class Bank:
    """The upright bank: descriptors ready for distances (f_1 of unit length, f_2 standardized), dimensions d_j and weights w_k."""
    def __init__(self, f1, f2, dev):
        self.dev = dev; self.mu, self.sd = f2.mean(0), f2.std(0) + 1e-6; self.U = self.ready(f1, f2); self.N = len(f1)
        self.d = [build_bank(torch.stack([U, U], 1), unit)[2] for U, unit in zip(self.U, (True, False))]
        w = 1.0 / torch.arange(1, self.N + 1, device=dev).double(); self.w = w / w.sum()

    def tensor(self, a): return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(self.dev)

    def ready(self, f1, f2): return F.normalize(self.tensor(f1), dim=-1), self.tensor((f2 - self.mu) / self.sd)

    def log_tau(self, f1, f2):
        """log distance from every bank image to its copy, given the raw descriptors of the copies: the reference distances, one tensor per descriptor"""
        return [0.5 * ((U - V) ** 2).sum(1).clamp_min(1e-12).log().double() for U, V in zip(self.U, self.ready(f1, f2))]

    def parts(self, q, references, batch=256):
        """q = ready(f1, f2) of the inputs; references {name: [log tau_1, log tau_2]}.  Returns A = [A_1, A_2], the weighted means of -log r_j, and
        U[name] = [U_1, U_2], the weighted means of log tau_j over the same ranking; B_j = A_j + U_j and s = d_1 B_1 + d_2 B_2."""
        A, U = [], {k: [] for k in references}
        for j, unit in ((0, True), (1, False)):
            a, u = [], {k: [] for k in references}
            for i in range(0, len(q[j]), batch):
                l, ix = neg_log_dist(q[j][i:i + batch], self.U[j], unit).sort(1, descending=True); a.append((l * self.w[None]).sum(1))      # nearest first
                for k, lt in references.items(): u[k].append((lt[j][ix] * self.w[None]).sum(1))
            A.append(torch.cat(a).cpu().numpy())
            for k in references: U[k].append(torch.cat(u[k]).cpu().numpy())
        return A, U

    def scores(self, q, references):
        """{'none': no-reference score, name: score with that reference}"""
        A, U = self.parts(q, references); s = self.d[0] * A[0] + self.d[1] * A[1]
        return {'none': s, **{k: s + self.d[0] * u[0] + self.d[1] * u[1] for k, u in U.items()}}


def pair_aurocs(S, st, names):
    """S {set: {score name: values}} -> {score name: {'v1': {set: AUROC}, 'v2': ..., 'val1': mean, 'val2': mean}}"""
    R = {}
    for k in names:
        v1 = {n: auroc(S[st.id1][k], S[n][k]) for n in st.ood1}; v2 = {n: auroc(S[st.id2][k], S[n][k]) for n in st.ood2}
        R[k] = dict(v1=v1, v2=v2, val1=float(np.mean(list(v1.values()))), val2=float(np.mean(list(v2.values()))))
    return R


def save(path, obj):
    json.dump(obj, open(path, 'w'), indent=1); log('written', path)
