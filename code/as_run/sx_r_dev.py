# sx_r_dev.py -- PROTOCOL_SX.md, addendum L.  DEVELOPMENT (train images and val1 / val2, noise seed 0; no test image is read).
#   Which unit of length?  The 5,000 bank images of runs/sx/q/gx (eight orientations of the square) and runs/sx/q/or (seven other transformations); nothing is passed through the network here.
#   Score of every variant:  s(x) = sum_g d_g * sum_k w_k * ( -log r_g(x, i_k) + log unit_g(i_k) ),  w_k = (1/k) / H_N.
#   Units: each of the seven non-identity symmetries alone (e:<name>), groups (D4 = all seven, side = rot90 rot270 transp atransp, down = rot180 vflip, rot = the three rotations),
#          none, local scales (nn10, nnh), the transposed unit assigned to the wrong train images (shuf0..4: a random permutation of the train images), the seven other transformations (t:<name>).
#   Variants of the detector with the transposed unit: one descriptor, no d_g, the R nearest only (R = 1, 10, 100, 1000), other exponents.
#   Moments (fz): mean / variance of the distance part A and of the unit part T per set, and their covariance.
#   usage: python code/sx_r_dev.py <gpu> <tag>   -> runs/sx/r/dev_<tag>.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
QD = f'{ROOT}/runs/sx/q/gx/{tag}'; OD = f'{ROOT}/runs/sx/r'; os.makedirs(OD, exist_ok=True)
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
B = np.load(f'{QD}/bank.npz'); O = np.load(f'{ROOT}/runs/sx/q/or/{tag}.npz'); C = B['f'].shape[-1] // 5; N = len(B['f'])
names = sorted(f[:-4] for f in os.listdir(QD) if f.endswith('.npz') and f != 'bank.npz'); Q = {n: np.load(f'{QD}/{n}.npz') for n in names}; assert not any(n.startswith(('test2-', 'testc-')) for n in names)
idv = f'devall-{IDN[tag]}'; idf = f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]; vf = idf + '__vflip'
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); RS = [1, 2, 5, 10, 20]; lR = np.log(RS); wk = 1.0 / torch.arange(1, N + 1, device=dev).double(); wk = wk / wk.sum()
wl = 1.0 / torch.arange(1, N, device=dev).double(); wl = wl / wl.sum()
ORI = ['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']; KS = ['neg', 'blur', 'qswap', 'hshift', 'noise', 'zoom', 'grey']; PART = {}; VAR = {}; NSH = 5
def lneg(q, U, cos): d2 = 2 - 2 * q @ U.T if cos else (q * q).sum(1, keepdim=True) + (U * U).sum(1)[None] - 2 * q @ U.T; return -0.5 * torch.log(d2.clamp_min(1e-12)).double()
def run(g, Bk, Ok, Qs, cos):        # Bk [N, 8, D] (the square's symmetries), Ok [N, 7, D] (other transformations)
    U = Bk[:, 0].contiguous(); l8 = 0.5 * ((Bk[:, :1] - Bk[:, 1:]) ** 2).sum(-1).clamp_min(1e-12).double().log(); lo = 0.5 * ((U[:, None] - Ok) ** 2).sum(-1).clamp_min(1e-12).double().log()
    LS = {'e:' + k: l8[:, j] for j, k in enumerate(ORI)}; LS.update(D4=l8.mean(1), side=l8[:, [0, 2, 5, 6]].mean(1), down=l8[:, [1, 4]].mean(1), rot=l8[:, [0, 1, 2]].mean(1), none=torch.zeros(N, device=dev).double())
    LS.update({'t:' + k: lo[:, j] for j, k in enumerate(KS)}); top, n10, nh = [], [], []
    for i in range(0, N, 500):
        s = lneg(U[i:i + 500], U, cos); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); ss = s.sort(1, descending=True).values[:, :N - 1]
        top.append(ss[:, [r - 1 for r in RS]]); n10.append(-ss[:, 9]); nh.append(-(ss * wl[None]).sum(1))
    LS['nn10'] = torch.cat(n10); LS['nnh'] = torch.cat(nh); d = float(-1 / np.polyfit(lR, torch.cat(top).mean(0).cpu().numpy(), 1)[0]); gen = torch.Generator(); gen.manual_seed(20261126)
    for j in range(NSH): LS[f'shuf{j}'] = l8[:, 5][torch.randperm(N, generator=gen).to(dev)]
    for n in names:
        s, j = lneg(Qs[n], U, cos).sort(1, descending=True); PART[(g, 'A', n)] = (d * (s * wk[None]).sum(1)).cpu().numpy()
        for u, ls in LS.items(): PART[(g, u, n)] = (d * (ls[j] * wk[None]).sum(1)).cpu().numpy()
        t = s + LS['e:transp'][j]; c = t.cumsum(1); VAR[(g, 'nod', n)] = (t * wk[None]).sum(1).cpu().numpy()
        for R in (1, 10, 100, 1000): VAR[(g, f'R{R}', n)] = (d * c[:, R - 1] / R).cpu().numpy()
    return d, {k: float(v.mean()) for k, v in LS.items()}
un = lambda a: F.normalize(t_(a), dim=-1); d_f, m1 = run('f', un(B['f'][..., :2 * C]), un(O['f']), {n: un(Q[n]['f'][:, :2 * C]) for n in names}, True)
bz = B['z'][..., 0]; mu, sd = bz[:, 0].mean(0), bz[:, 0].std(0) + 1e-6; d_z, m2 = run('z', t_((bz - mu) / sd), t_((O['z'] - mu) / sd), {n: t_((Q[n]['z'][..., 0] - mu) / sd) for n in names}, False)
UNITS = [k for k in m1 if k != 'none']; RES = {}; MOM = {}
def ev(S): a1 = [auc(S[idv], S[n]) for n in sel]; a2 = [auc(S[idf], S[n]) for n in nat]; return dict(val1=float(np.mean(a1)), val2=float(np.mean(a2)), ud=(auc(S[idf], S[vf]) if vf in S else None), fpr1=float(np.mean([fpr95(S[idv], S[n]) for n in sel])), fpr2=float(np.mean([fpr95(S[idf], S[n]) for n in nat])), v1=dict(zip(sel, a1)), v2=dict(zip(nat, a2)))
for gs in ('fz', 'f', 'z'):
    A = {n: sum(PART[(g, 'A', n)] for g in gs) for n in names}; RES[f'none|{gs}'] = ev(A)
    for u in UNITS:
        Tu = {n: sum(PART[(g, u, n)] for g in gs) for n in names}; RES[f'{u}|{gs}'] = ev({n: A[n] + Tu[n] for n in names})
        if gs == 'fz': MOM[u] = {n: [float(A[n].mean()), float(A[n].var()), float(Tu[n].mean()), float(Tu[n].var()), float(np.cov(A[n], Tu[n], bias=True)[0, 1])] for n in names}
        if u == 'e:transp': RES[f'exp21|{gs}'] = ev({n: 2 * A[n] + Tu[n] for n in names}); RES[f'exp12|{gs}'] = ev({n: A[n] + 2 * Tu[n] for n in names}); RES[f'unit only|{gs}'] = ev(Tu)
    for k in ('nod', 'R1', 'R10', 'R100', 'R1000'): RES[f'{k}|{gs}'] = ev({n: sum(VAR[(g, k, n)] for g in gs) for n in names})
    sh = [RES[f'shuf{j}|{gs}'] for j in range(NSH)]; RES[f'shuf|{gs}'] = {k: (float(np.mean([s[k] for s in sh])) if sh[0][k] is not None else None) for k in ('val1', 'val2', 'ud', 'fpr1', 'fpr2')}
    RES[f'shuf|{gs}'].update(v1={n: float(np.mean([s['v1'][n] for s in sh])) for n in sel}, v2={n: float(np.mean([s['v2'][n] for s in sh])) for n in nat})
json.dump(dict(tag=tag, N=N, d=dict(f=d_f, z=d_z), idv=idv, idf=idf, sel=sel, nat=nat, res=RES, mom=MOM, mean_log_unit=dict(f=m1, z=m2)), open(f'{OD}/dev_{tag}.json', 'w'))
log('SX_R_DEV_DONE', tag, f'N {N}  d_f {d_f:.2f} d_z {d_z:.2f}', ' '.join(f"{k} {RES[k + '|fz']['val1']:.2f}|{RES[k + '|fz']['val2']:.2f}" for k in ('none', 'D4', 'e:transp', 'e:hflip', 'shuf', 'nn10', 't:blur')), f'{time.time() - t0:.0f}s')
