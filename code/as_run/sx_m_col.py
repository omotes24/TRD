# sx_m_col.py -- addendum M, DEVELOPMENT (train images and val1 / val2, noise seed 0; no test image): the COLOUR symmetries as the unit of length (derived from sx_q_or.py).
#   Orthogonal maps of the colour space applied to every pixel alike (they keep the noise law and every spatial adjacency): the five non-identity permutations of the channels
#   (rbg, bgr, grb, gbr, brg) and rotations of the hue about the grey axis by 90 and 180 degrees (h90, h180).  Units: one transformation; geometric means (col = five permutations;
#   tr+X = transposition and X; D4+col).   -> runs/sx/m/col/<tag>.npz, runs/sx/m/col_<tag>.json
# (header of the parent script follows)
#   The 5,000 bank images of runs/sx/q/gx in OTHER transformations than the square's symmetries: negative, 2x2 block average (half resolution), swap of the diagonal quadrants,
#   horizontal half shift, another noise image, centre zoom (3/4), channel mean (grey).  One pass stopped at X per view: f = [mean, std] of U, z = amplitude profile.
#   Then TRD on the dev sets with the unit of train image i = its distance to the transformed copy.   usage: python code/sx_q_or.py <gpu> <tag>  -> runs/sx/q/or/<tag>.npz, runs/sx/q/or_<tag>.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, SIGS, bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; spec, bankset, bs = SPEC[tag]; sig = SIGS[0]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
fd = f'{ROOT}/runs/up/feat/s0/{tag}'; M = json.load(open(f'{fd}/meta.json')); BL = M['blocks']; MA = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{tag}/ap/meta.json')); bu, bx = MA['i_upright'], MA['i_exit']; nb = bx + 1
OD = f'{ROOT}/runs/sx/m/col'; os.makedirs(OD, exist_ok=True); QD = f'{ROOT}/runs/sx/q/gx/{tag}'
def zoom(x): H = x.shape[-1]; c = H // 8; return F.interpolate(x[..., c:H - c, c:H - c], size=(H, H), mode='bilinear', align_corners=False)
def hue(deg):
    import math
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg)); k = torch.tensor([1.0, 1.0, 1.0]) / math.sqrt(3.0); K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = c * torch.eye(3) + s_ * K + (1 - c) * torch.outer(k, k)                      # rotation of the colour space about the grey axis (orthogonal)
    return lambda x: torch.einsum('ab,nbhw->nahw', R.to(x), x) if x.shape[1] == 3 else x
perm = lambda idx: (lambda x: x[:, idx] if x.shape[1] == 3 else x)
TR = {'rbg': perm([0, 2, 1]), 'bgr': perm([2, 1, 0]), 'grb': perm([1, 0, 2]), 'gbr': perm([1, 2, 0]), 'brg': perm([2, 0, 1]), 'h90': hue(90), 'h180': hue(180)}
if not os.path.exists(f'{OD}/{tag}.npz'):
    den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); store = {}
    class Stop(Exception): pass
    def mk(i):
        def f(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mu = o.mean((2, 3)); store[i] = (o - mu[..., None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if i == bu: store['u'] = torch.cat([mu, o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return f
    for i in range(nb): mods[BL[i]].register_forward_hook(mk(i))
    @torch.no_grad()
    def both(x, seed=0):
        eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
        try: den(x + sig * eps, sig)
        except Stop: pass
        return store['u'].cpu().numpy().astype(np.float32), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy().astype(np.float32)
    full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); pos = np.load(f'{fd}/views__idx.npy'); Fo, Zo = [], []
    for i in range(0, len(pos), bs):
        x = to_t(np.stack([full[j] for j in bidx[pos[i:i + bs]]]), dev); r = [both(fn(x), 0) for k, fn in TR.items()]; Fo.append(np.stack([a for a, _ in r], 1)); Zo.append(np.stack([b for _, b in r], 1))
    np.savez(f'{OD}/{tag}.npz', f=np.concatenate(Fo), z=np.concatenate(Zo)); log(tag, 'bank views', list(TR), f'range of x: {float(x.min()):.2f} .. {float(x.max()):.2f}', f'{time.time() - t0:.0f}s'); del den, net; torch.cuda.empty_cache()
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
B = np.load(f'{QD}/bank.npz'); O = np.load(f'{OD}/{tag}.npz'); C = B['f'].shape[-1] // 5; N = len(B['f']); names = sorted(f[:-4] for f in os.listdir(QD) if f.endswith('.npz') and f != 'bank.npz'); Q = {n: np.load(f'{QD}/{n}.npz') for n in names}
idv = f'devall-{IDN[tag]}'; idf = f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]; vf = idf + '__vflip'
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); RS = [1, 2, 5, 10, 20]; lR = np.log(RS); wk = 1.0 / torch.arange(1, N + 1, device=dev).double(); wk = wk / wk.sum(); KS = list(TR); T = {}
def lneg(q, U, cos): d2 = 2 - 2 * q @ U.T if cos else (q * q).sum(1, keepdim=True) + (U * U).sum(1)[None] - 2 * q @ U.T; return -0.5 * torch.log(d2.clamp_min(1e-12)).double()
def run(g, Bk, Ok, Qs, cos):        # Bk [N, 8, D] (square's symmetries), Ok [N, V, D] (other transformations)
    U = Bk[:, 0].contiguous(); l8 = 0.5 * ((Bk[:, :1] - Bk[:, 1:]) ** 2).sum(-1).clamp_min(1e-12).double().log(); lo = 0.5 * ((U[:, None] - Ok) ** 2).sum(-1).clamp_min(1e-12).double().log()
    LS = dict(D4=l8.mean(1), tr=l8[:, 5], none=torch.zeros(N, device=dev).double(), **{k: lo[:, j] for j, k in enumerate(KS)}); LS['col'] = lo[:, :5].mean(1); LS['tr+col'] = (l8[:, 5] + lo[:, :5].mean(1)) / 2; LS['tr+gbr'] = (l8[:, 5] + lo[:, 3]) / 2; LS['tr+bgr'] = (l8[:, 5] + lo[:, 1]) / 2; LS['tr+h180'] = (l8[:, 5] + lo[:, 6]) / 2; LS['D4+col'] = torch.cat([l8, lo[:, :5]], 1).mean(1); LS['max(tr,col)'] = torch.maximum(l8[:, 5], lo[:, :5].mean(1)); LS['min(tr,col)'] = torch.minimum(l8[:, 5], lo[:, :5].mean(1)); top = []
    for i in range(0, N, 500):
        s = lneg(U[i:i + 500], U, cos); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); top.append(s.topk(20, dim=1).values[:, [r - 1 for r in RS]])
    d = float(-1 / np.polyfit(lR, torch.cat(top).mean(0).cpu().numpy(), 1)[0])
    for n in names:
        s, j = lneg(Qs[n], U, cos).sort(1, descending=True)
        for u, ls in LS.items(): T[(g, u, n)] = d * ((s + ls[j]) * wk[None]).sum(1).cpu().numpy()
    return {k: float(v.mean()) for k, v in LS.items()}
un = lambda a: F.normalize(t_(a), dim=-1); m1 = run('f', un(B['f'][..., :2 * C]), un(O['f']), {n: un(Q[n]['f'][:, :2 * C]) for n in names}, True)
bz = B['z'][..., 0]; mu, sd = bz[:, 0].mean(0), bz[:, 0].std(0) + 1e-6; m2 = run('z', t_((bz - mu) / sd), t_((O['z'] - mu) / sd), {n: t_((Q[n]['z'][..., 0] - mu) / sd) for n in names}, False); RES = {}
for u in ['D4', 'tr', 'none'] + KS + ['col', 'tr+col', 'tr+gbr', 'tr+bgr', 'tr+h180', 'D4+col', 'max(tr,col)', 'min(tr,col)']:
    for gs in ('fz', 'f', 'z'):
        S = {n: sum(T[(g, u, n)] for g in gs) for n in names}; a1 = [auc(S[idv], S[n]) for n in sel]; a2 = [auc(S[idf], S[n]) for n in nat]
        RES[f'{u}|{gs}'] = dict(val1=float(np.mean(a1)), val2=float(np.mean(a2)), ud=auc(S[idf], S[vf]) if vf in S else None, fpr1=float(np.mean([fpr95(S[idv], S[n]) for n in sel])), fpr2=float(np.mean([fpr95(S[idf], S[n]) for n in nat])), v2=dict(zip(nat, a2)))
for k, r in RES.items():
    if k.endswith('|fz'): log(tag, f"{k:16s} val1 {r['val1']:.2f} | val2 {r['val2']:.2f}  ud {r['ud']:.1f}  fpr2 {r['fpr2']:.1f}   " + ' '.join(f'{a[6:][:9]} {b:.1f}' for a, b in r['v2'].items()))
json.dump(dict(res=RES, mean_log_unit=dict(f=m1, z=m2)), open(f'{ROOT}/runs/sx/m/col_{tag}.json', 'w')); log('SX_M_COL_DONE', tag, 'mean log unit (f): ' + ' '.join(f'{k} {v:.2f}' for k, v in m1.items()), f'{time.time() - t0:.0f}s')
