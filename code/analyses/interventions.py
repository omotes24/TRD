"""interventions.py -- the data and the network changed, everything else kept (Sections 6.4 and 6.5; Appendix I; Appendix L, permuted weights).

  python analyses/interventions.py --what id-data --model edmc10 --data DIR --ckpt DIR --out runs/interventions
        the five denoisers unchanged; ID data of the detector upright, or symmetrized: every image of the bank and every ID test image
        transposed with probability 1/2, drawn once with fixed seeds                                                    -> id_data_<key>.json
  python analyses/interventions.py --what training-data --checkpoint c10_p50/final.pt --name p50 --data DIR --ckpt DIR --out runs/interventions
        a CIFAR-10 denoiser trained by denoisers/train.py (on upright images, or on images transposed with probability 1/2), with both kinds
        of ID data; b_1 and b_2 chosen by the rules of Section 5.2 on training images                                    -> training_data_<name>.json
  python analyses/interventions.py --what weights --model edmc10 --data DIR --ckpt DIR --out runs/interventions
        the weights of the denoiser permuted within each parameter tensor (fp32), upright ID data                         -> weights_<key>.json

Development images, bank of 5,000 training images, noise seed 0.  Scores: 'none' (no reference), 'T' (reference made by the transposition), 'flip'
(by the left-right flip), 'shuf' (those of the transposition shuffled among the bank images); 'f_*': descriptor f_1 alone.  'gains': difference of the
mean AUROCs and its 95% interval from a paired bootstrap (2,000 draws of the ID images and of every OOD set, the same for both scores)."""
import os
import numpy as np, torch
import torch.nn.functional as F
from common import T, TRANSFORMS, Extractor, Setting, arguments, build_bank, log, neg_log_dist, save
from trd.blocks import list_blocks, part
from trd.descriptors import SYMMETRIES
from trd.readout import discriminability, readout_block

a = arguments(__doc__, ('--what', dict(choices=['id-data', 'training-data', 'weights'], required=True)), ('--checkpoint', {}), ('--name', {}), ('--draws', dict(type=int, default=2000)))
FLIP = TRANSFORMS['hflip']; VIEWS = [lambda x: x, T, FLIP, lambda x: FLIP(T(x))]           # upright, transposed, flipped, transposed and then flipped


def auc(x, y):
    """AUROC (%) by binary search (used for the bootstrap; equal to trd.score.auroc)"""
    ys = np.sort(y); return 100 * float((np.searchsorted(ys, x, 'left') + np.searchsorted(ys, x, 'right')).sum() / (2.0 * len(x) * len(y)))


class OwnDenoiser(Setting):
    """A CIFAR-10 denoiser trained by us: blocks chosen by the rules on 5,000 bank images and 5,000 other training images (upright)."""
    def __init__(self, path, a):
        super().__init__('edmc10', a, extractor=False, kind='own', checkpoint=path)
        order, shape = list_blocks(self.den, self.net, self.tensor(self.train, self.bank_idx[:2])); rest = np.setdiff1d(np.arange(len(self.train)), self.bank_idx)
        query = np.sort(np.random.RandomState(7).choice(rest, 5000, replace=False)); _, _, A = discriminability(self.den, self.net, self.train, self.bank_idx, query, self.dev, self.batch)
        b, r = readout_block(A); res = [shape[n][-1] for n in order]; last = [i for i, n in enumerate(order) if part(n) == 'dec' and res[i] == 2 * res[b]]; at = lambda s: float(A[b, r, SYMMETRIES[1:].index(s)])
        self.ex = Extractor(self.den, self.net, order[b], self.tensor(self.train, self.bank_idx[:2]), 0, half=False); assert self.ex.i_exit == last[-1]
        self.info = dict(blocks=order, res=res, part=[part(n) for n in order], b1=b, b1_name=order[b], b2=last[-1], b2_name=order[last[-1]], A=A.mean(2).max(1).tolist(), A_at_b1=float(A.mean(2).max(1)[b]),
                         transp_at_b1=at('transp'), hflip_at_b1=at('hflip'))
        log('rules', a.name, 'b1', b, order[b], 'b2', order[last[-1]], {k: round(v, 2) for k, v in self.info.items() if k.endswith('at_b1')})


def term(q, R, log_tau, unit, w):
    """B_j with the given log reference distances (zeros: no reference)"""
    out = []
    for i in range(0, len(q), 64): l, ix = neg_log_dist(q[i:i + 64], R, unit).sort(1, descending=True); out.append(((l + log_tau[ix]) * w[None]).sum(1))
    return torch.cat(out)


def evaluate(st, V, Q, QT, symmetrized):
    """V: descriptors of the bank in the four views, (f_1 [N, 4, 2C], f_2 [N, 4, b_2]); Q, QT: those of every set, and of the transposed ID sets"""
    N = len(V[0]); at = np.arange(N); t = lambda x: torch.from_numpy(np.ascontiguousarray(np.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4), np.float32)).to(st.dev)
    m = (np.random.RandomState(0).rand(N) < 0.5).astype(int) if symmetrized else np.zeros(N, int)              # view of every bank image: 0 upright, 1 transposed
    me, tr, fl = m, 1 - m, 2 + m; mu, sd = V[1][at, me].mean(0), V[1][at, me].std(0) + 1e-6
    bank = lambda o: (build_bank(F.normalize(t(np.stack([V[0][at, me], V[0][at, o]], 1)), dim=-1), True), build_bank(t((np.stack([V[1][at, me], V[1][at, o]], 1) - mu) / sd)))
    (b1, b2), (h1, h2) = bank(tr), bank(fl); w = 1.0 / torch.arange(1, N + 1, device=st.dev).double(); w = w / w.sum(); shuffle = torch.from_numpy(np.random.RandomState(0).permutation(N)).to(st.dev); S = {}
    for n, (f1, f2) in Q.items():
        if symmetrized and n in QT:
            k = np.random.RandomState(1 if n == st.id1 else 2).rand(len(f1)) < 0.5; f1, f2 = np.where(k[:, None], QT[n][0], f1), np.where(k[:, None], QT[n][1], f2)
        q1, q2 = F.normalize(t(f1), dim=-1), t((f2 - mu) / sd); B = lambda l1, l2: (term(q1, b1[0], l1, True, w), term(q2, b2[0], l2, False, w)); zero = torch.zeros_like(b1[1])
        R = dict(none=B(zero, zero), T=B(b1[1], b2[1]), flip=B(h1[1], h2[1]), shuf=B(b1[1][shuffle], b2[1][shuffle]))
        S[n] = {**{k: (b1[2] * x + b2[2] * y).cpu().numpy() for k, (x, y) in R.items()}, **{f'f_{k}': R[k][0].cpu().numpy() for k in ('none', 'T', 'flip')}}
    keys = list(S[st.id1]); pairs = {k: dict(val1={n: auc(S[st.id1][k], S[n][k]) for n in st.ood1}, val2={n: auc(S[st.id2][k], S[n][k]) for n in st.ood2}) for k in keys}
    mean = {k: [float(np.mean(list(pairs[k][v].values()))) for v in ('val1', 'val2')] for k in keys}; rng = np.random.RandomState(0); gains = {}
    for x, y in (('T', 'none'), ('flip', 'none'), ('shuf', 'none'), ('f_T', 'f_none'), ('f_flip', 'f_none')):
        g = gains[f'{x}-{y}'] = {}
        for v, (split, i, ns) in enumerate((('val1', st.id1, st.ood1), ('val2', st.id2, st.ood2))):
            D = []
            for _ in range(a.draws):
                I = rng.randint(0, len(S[i][x]), len(S[i][x])); d = []
                for n in ns: J = rng.randint(0, len(S[n][x]), len(S[n][x])); d.append(auc(S[i][x][I], S[n][x][J]) - auc(S[i][y][I], S[n][y][J]))
                D.append(np.mean(d))
            g[split] = dict(gain=mean[x][v] - mean[y][v], ci=[float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))])
    tau = dict(f=float(b1[1].exp().median()), z=float(b2[1].exp().median()), f_flip=float(h1[1].exp().median()), z_flip=float(h2[1].exp().median()))
    return dict(mean=mean, pairs=pairs, gains=gains, tau_median=tau, d=[b1[2], b2[2]])


def run():
    if a.what == 'training-data': st = OwnDenoiser(a.checkpoint, a); out = f'training_data_{a.name}'; info = dict(name=a.name, checkpoint=a.checkpoint, **st.info)
    else: st = Setting(a.model, a, fp16=a.what != 'weights', permute=a.what == 'weights'); out = f"{'weights' if a.what == 'weights' else 'id_data'}_{a.model}"; info = dict(tag=a.model, shuffled=a.what == 'weights')
    V = [np.stack(v, 1) for v in zip(*(st.bank_describe(view) for view in VIEWS))]; Q = {n: st.describe(st.array(d), idx, pre) for n, d, idx, pre in st.rows}
    QT = {n: st.describe(st.array(d), idx, pre, T) for n, d, idx, pre in st.rows if n in (st.id1, st.id2)}; log(out, 'descriptors')
    RES = dict(info, U=st.ex.i_readout, X=st.ex.i_exit, N=len(st.bank_idx), sets=dict(val1=st.ood1, val2=st.ood2))
    for k, symmetrized in (('up', False),) + ((('sym', True),) if a.what != 'weights' else ()):
        RES[k] = evaluate(st, V, Q, QT, symmetrized); log(k, {s: [round(x, 2) for x in v] for s, v in RES[k]['mean'].items()}); g = RES[k]['gains']['T-none']['val2']; log(k, f"gain on val2 {g['gain']:+.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}]")
    save(os.path.join(a.out, f'{out}.json'), RES)


if __name__ == '__main__': run()
