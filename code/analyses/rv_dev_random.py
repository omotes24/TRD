# rv_dev_random.py <gpu> <tag> -- runs/rv/PROTOCOL_RV.md, part D (DEVELOPMENT ONLY; noise seed 0): control with a network that has not learned the distribution.
#   The entries of every weight tensor of the denoiser are shuffled within the tensor (seed 0): same architecture, same weight statistics, no learned structure.  Blocks U and X as in BURST.
#   BURST and the score without tau from this network (5,000 development-bank images, the rows devall- / sel- / fresh-); fp32.   -> runs/rv/dev/random_<tag>.json
import os, sys, json, time
os.environ['DG_FP16'] = '0'
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prior_detectors'))   # dgcore.py, ct_extract_defs.py
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, bank_indices
from sx_m_burst_score import build_bank, term
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; spec, bankset, bs = SPEC[tag]; bs = min(bs, 250); t0 = time.time(); log = lambda *s: print(*s, flush=True)
fd = f'{ROOT}/runs/up/feat/s0/{tag}'; BL = json.load(open(f'{fd}/meta.json'))['blocks']; MA = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{tag}/ap/meta.json')); bu, bx = MA['i_upright'], MA['i_exit']; nb = bx + 1
den, net = dgcore.load_model(spec, dev); g = torch.Generator().manual_seed(0); n_par = 0
with torch.no_grad():
    for p in net.parameters():
        if p.numel() > 1: p.copy_(p.flatten()[torch.randperm(p.numel(), generator=g).to(p.device)].view_as(p)); n_par += p.numel()
mods = dict(net.named_modules()); store = {}
class Stop(Exception): pass
def mk(i):
    def f(m, inp, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mu = o.mean((2, 3)); store[i] = (o - mu[..., None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
        if i == bu: store['u'] = torch.cat([mu, o.std((2, 3), correction=0)], 1)
        if i == bx: raise Stop()
    return f
for i in range(nb): mods[BL[i]].register_forward_hook(mk(i))
@torch.no_grad()
def both(x):
    eps = shared_noise(x.shape[1:], 0, 0, 0, dev); store.clear()
    try: den(x + 0.01 * eps, 0.01)
    except Stop: pass
    return store['u'].cpu().numpy().astype(np.float32), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy().astype(np.float32)
full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, _ = bank_indices(len(full)); bi = bidx[np.load(f'{fd}/views__idx.npy')]; Fo, Zo = [], []
for i in range(0, len(bi), bs):
    x = to_t(np.stack([full[j] for j in bi[i:i + bs]]), dev); r = [both(x), both(TF['transp'][0](x))]; Fo.append(np.stack([a for a, _ in r], 1)); Zo.append(np.stack([b for _, b in r], 1))
BF, BZ = np.concatenate(Fo), np.concatenate(Zo); bad = float((~np.isfinite(BF)).mean() + (~np.isfinite(BZ)).mean())
rows = [r for r in json.load(open(f'{ROOT}/runs/ok/sets_{tag}.json')) if r[0].startswith(('devall-', 'sel-', 'fresh-')) and os.path.exists(f'{NPY}/{r[1]}.npy')]; Q = {}
for name, data, idx, pre in rows:
    xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); idx = np.asarray(idx, np.int64); Fo, Zo = [], []
    for i in range(0, len(idx), bs):
        x = to_t(np.stack([xs[j] for j in idx[i:i + bs]]), dev); a, b = both(x if pre in ('none', 'id') else TF[pre][0](x)); Fo.append(a); Zo.append(b)
    Q[name] = (np.concatenate(Fo), np.concatenate(Zo))
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
names = list(Q); idv, idf = f'devall-{IDN[tag]}', f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(np.nan_to_num(a, nan=0.0, posinf=1e4, neginf=-1e4))).to(dev).float(); mu, sd = BZ[:, 0].mean(0), BZ[:, 0].std(0) + 1e-6
bf = build_bank(F.normalize(t_(BF), dim=-1), True); bz = build_bank(t_((BZ - mu) / sd)); o = lambda b: torch.zeros_like(b[1]); S = {}
for n in names:
    qf = F.normalize(t_(Q[n][0]), dim=-1); qz = t_((Q[n][1] - mu) / sd)
    S[n] = dict(tau=(bf[2] * term(qf, bf[0], bf[1], True) + bz[2] * term(qz, bz[0], bz[1], False)).cpu().numpy(), none=(bf[2] * term(qf, bf[0], o(bf), True) + bz[2] * term(qz, bz[0], o(bz), False)).cpu().numpy(),
                f_tau=term(qf, bf[0], bf[1], True).cpu().numpy(), f_none=term(qf, bf[0], o(bf), True).cpu().numpy())
val = lambda k: [float(np.mean([auc(S[idv][k], S[n][k]) for n in sel])), float(np.mean([auc(S[idf][k], S[n][k]) for n in nat]))]
# discriminability of the transposition at U with this network: 1-NN distance to the upright bank, transposed copies against upright images (leave-one-out for the upright ones)
U = F.normalize(t_(BF[:, 0]), dim=-1); V = F.normalize(t_(BF[:, 1]), dim=-1); su = U @ U.T; su.fill_diagonal_(-9); disc = auc(su.max(1).values.cpu().numpy(), (V @ U.T).max(1).values.cpu().numpy())
RES = dict(tag=tag, shuffled_parameters=n_par, nonfinite=bad, U=bu, X=bx, d=[bf[2], bz[2]], BURST=dict(none=val('none'), tau=val('tau')), f_only=dict(none=val('f_none'), tau=val('f_tau')), discriminability_transposition=disc, seconds=time.time() - t0)
json.dump(RES, open(f'{ROOT}/runs/rv/dev/random_{tag}.json', 'w'), indent=1); log('RV_DEV_RANDOM', tag, json.dumps({k: RES[k] for k in ('nonfinite', 'BURST', 'f_only', 'discriminability_transposition')}))
