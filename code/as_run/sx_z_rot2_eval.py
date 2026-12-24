# sx_z_rot2_eval.py -- PROTOCOL_SX.md, addendum Z2 (code/sx_z_rot_eval.py with the views of addendum Z2 added).  DEVELOPMENT: train images, val1 (devall-<ID> against the sel- sets)
#   and val2 (fresh- sets), noise seed 0; no test image is read.  Views: runs/sx/z/rot/<tag>.npz (bilinear, addendum Z) and runs/sx/z/rot2/<tag>.npz (Fourier, nearest, 8-bit bilinear).
#   Bank = the 5,000 bank images (runs/sx/q/gx/<tag>/bank.npz, upright entry), score of code/sx_m_col.py / sx_r_dev.py:
#       s(x) = sum_{g in f, z} d_g * sum_k w_k * ( log unit_g(i_k) - log r_g(x, i_k) ),   w_k = (1/k) / H_N,   d_g from the slope of the bank (R = 1, 2, 5, 10, 20)
#   Units of length: none; each of the seven symmetries of the square (stored bank views, exact: e:<name>); each view of code/sx_z_rot.py; geometric means over sets of views:
#       C4 (the three exact rotations), C8, C12, C24 (all rotations by multiples of 45, 30, 15 degrees), D4 (the seven), D12 (C12 and the twelve mirrors about axes at multiples of 15 degrees),
#       D4+C24 (D4 and the twenty rotations that are not multiples of 90 degrees), tr+C24 (transposition and C24), Q24 (the twenty round trips: control).
#   Per view, train images only: how well the transformed bank images are told from the upright ones at U ("discriminability" of the manuscript, with this bank: AUROC of -log r_R(f) to the
#   upright bank, the own image left out, maximum over R in 1, 2, 5, 10, 20, 50), the mean log unit (f, z) and its rank correlation with the transposed unit over the bank images.
#   Groups added: fC8 / fC12 / fC24 and nC24 (the exact rotations and the Fourier / nearest rotations by multiples of 45 / 30 / 15 degrees), fD12 (fC12 and the twelve mirrors, the eight
#   new ones by the Fourier route), tr+fC24, fQ24 and nQ24 (the round trips).
#   usage: python code/sx_z_rot2_eval.py <gpu> <tag>   -> runs/sx/z/rot2_<tag>.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata, spearmanr
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
QD = f'{ROOT}/runs/sx/q/gx/{tag}'; OD = f'{ROOT}/runs/sx/z'
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
B = np.load(f'{QD}/bank.npz'); O1 = np.load(f'{OD}/rot/{tag}.npz'); O2 = np.load(f'{OD}/rot2/{tag}.npz'); V1 = json.load(open(f'{OD}/rot/{tag}.json'))['views']; V2 = json.load(open(f'{OD}/rot2/{tag}.json'))['views']
VN = V1 + V2; assert len(set(VN)) == len(VN); O = dict(f=np.concatenate([O1['f'], O2['f']], 1), z=np.concatenate([O1['z'], O2['z']], 1)); del O1, O2; C = B['f'].shape[-1] // 5; N = len(B['f']); assert O['f'].shape[:2] == (N, len(VN))
names = sorted(f[:-4] for f in os.listdir(QD) if f.endswith('.npz') and f != 'bank.npz'); assert not any(n.startswith(('test', 'testc', 'testd')) for n in names)
Q = {n: np.load(f'{QD}/{n}.npz') for n in names}
idv = f'devall-{IDN[tag]}'; idf = f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]; vf = idf + '__vflip'
ORI = ['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']                     # bank views 1..7 (code/sx_q_gx.py)
NEW = [v for v in VN if not v.startswith('c')]                                                  # the check views c* reproduce stored ones and are not units
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); RS = [1, 2, 5, 10, 20]; lR = np.log(RS); RD = [1, 2, 5, 10, 20, 50]
wk = 1.0 / torch.arange(1, N + 1, device=dev).double(); wk = wk / wk.sum()
ROT = lambda step: ['e:rot90', 'e:rot180', 'e:rot270'] + [f'r{d}' for d in range(step, 360, step) if d % 90]
MIR12 = ['e:vflip', 'm15', 'm30', 'e:atransp', 'm60', 'm75', 'e:hflip', 'm105', 'm120', 'e:transp', 'm150', 'm165']    # mirrors about the axes at 0, 15, ..., 165 degrees
GROUPS = {'C4': ROT(90), 'C8': ROT(45), 'C12': ROT(30), 'C24': ROT(15), 'D4': ['e:' + k for k in ORI], 'D12': ROT(30) + MIR12,
          'D4+C24': ['e:' + k for k in ORI] + [f'r{d}' for d in range(15, 360, 15) if d % 90], 'tr+C24': ['e:transp'] + ROT(15), 'Q24': [f'q{d}' for d in range(15, 360, 15) if d % 90]}
FR = lambda step, p: ['e:rot90', 'e:rot180', 'e:rot270'] + [f'{p}{d}' for d in range(step, 360, step) if d % 90]
FMIR12 = ['e:vflip', 'fm15', 'fm30', 'e:atransp', 'fm60', 'fm75', 'e:hflip', 'fm105', 'fm120', 'e:transp', 'fm150', 'fm165']
GROUPS.update({'fC8': FR(45, 'f'), 'fC12': FR(30, 'f'), 'fC24': FR(15, 'f'), 'nC24': FR(15, 'n'), 'fD12': FR(30, 'f') + FMIR12, 'tr+fC24': ['e:transp'] + FR(15, 'f'),
               'fQ24': [f'fq{d}' for d in range(15, 360, 15) if d % 90], 'nQ24': [f'nq{d}' for d in range(15, 360, 15) if d % 90]})
def lneg(q, U, cos): d2 = 2 - 2 * q @ U.T if cos else (q * q).sum(1, keepdim=True) + (U * U).sum(1)[None] - 2 * q @ U.T; return -0.5 * torch.log(d2.clamp_min(1e-12)).double()
T = {}; INFO = {}
def run(g, Bk, Ok, Qs, cos):            # Bk [N, 8, D] the stored views (upright first), Ok [N, V, D] the views of sx_z_rot.py
    U = Bk[:, 0].contiguous(); lg = lambda W: torch.cat([0.5 * ((U[:, None] - W[:, j:j + 8]) ** 2).sum(-1).clamp_min(1e-12).double().log() for j in range(0, W.shape[1], 8)], 1)   # in chunks of 8 views (memory)
    l8 = lg(Bk[:, 1:]); lo = lg(Ok); LS = {'none': torch.zeros(N, device=dev).double()}; LS.update({'e:' + k: l8[:, j] for j, k in enumerate(ORI)}); LS.update({v: lo[:, VN.index(v)] for v in NEW})
    for k, ks in GROUPS.items(): LS[k] = torch.stack([LS[u] for u in ks], 1).mean(1)
    top = []; own = []
    for i in range(0, N, 500):
        s = lneg(U[i:i + 500], U, cos); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); top.append(s.topk(50, dim=1).values)
    top = torch.cat(top); d = float(-1 / np.polyfit(lR, top[:, [r - 1 for r in RS]].mean(0).cpu().numpy(), 1)[0])
    info = dict(d=d, mean_log_unit={u: float(v.mean()) for u, v in LS.items()}, rho_transp={u: float(spearmanr(v.cpu().numpy(), LS['e:transp'].cpu().numpy())[0]) for u, v in LS.items() if u != 'none'})
    if g == 'f':                         # discriminability of each view at U (train images only)
        up = top[:, [r - 1 for r in RD]].cpu().numpy(); disc = {}
        views = {('e:' + k): Bk[:, j + 1] for j, k in enumerate(ORI)}; views.update({v: Ok[:, VN.index(v)] for v in VN})
        for u, W in views.items():
            tv = []
            for i in range(0, N, 500):
                s = lneg(W[i:i + 500].contiguous(), U, cos); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); tv.append(s.topk(50, dim=1).values[:, [r - 1 for r in RD]])
            tv = torch.cat(tv).cpu().numpy(); a = [auc(up[:, j], tv[:, j]) for j in range(len(RD))]; disc[u] = dict(max=max(a), R=RD[int(np.argmax(a))], all=a)
        info['disc'] = disc
    for n in names:
        s, j = lneg(Qs[n], U, cos).sort(1, descending=True)
        for u, ls in LS.items(): T[(g, u, n)] = d * ((s + ls[j]) * wk[None]).sum(1).cpu().numpy()
    INFO[g] = info; return list(LS)
un = lambda a: F.normalize(t_(a), dim=-1)
UN = run('f', un(B['f'][..., :2 * C]), un(O['f']), {n: un(Q[n]['f'][:, :2 * C]) for n in names}, True)
bz = B['z'][..., 0]; mu, sd = bz[:, 0].mean(0), bz[:, 0].std(0) + 1e-6
run('z', t_((bz - mu) / sd), t_((O['z'] - mu) / sd), {n: t_((Q[n]['z'][..., 0] - mu) / sd) for n in names}, False); RES = {}
for u in UN:
    for gs in ('fz', 'f', 'z'):
        S = {n: sum(T[(g, u, n)] for g in gs) for n in names}; a1 = [auc(S[idv], S[n]) for n in sel]; a2 = [auc(S[idf], S[n]) for n in nat]
        RES[f'{u}|{gs}'] = dict(val1=float(np.mean(a1)), val2=float(np.mean(a2)), ud=auc(S[idf], S[vf]) if vf in S else None, fpr1=float(np.mean([fpr95(S[idv], S[n]) for n in sel])),
                                fpr2=float(np.mean([fpr95(S[idf], S[n]) for n in nat])), v1=dict(zip(sel, a1)), v2=dict(zip(nat, a2)))
json.dump(dict(tag=tag, N=N, idv=idv, idf=idf, sel=sel, nat=nat, groups=GROUPS, res=RES, info=INFO), open(f'{OD}/rot2_{tag}.json', 'w'))
for k in ('none', 'e:transp', 'r45', 'f45', 'n45', 'f60', 'f120', 'fq45', 'nq45', 'b8_45', 'fC24', 'fD12'): r = RES[k + '|fz']; log(tag, f"{k:9s} val1 {r['val1']:.2f} | val2 {r['val2']:.2f}  fpr2 {r['fpr2']:.1f}  disc {INFO['f']['disc'].get(k, {}).get('max', float('nan')):.1f}")
log('SX_Z_ROT2_EVAL_DONE', tag, f'{time.time() - t0:.0f}s')
