# sx_z_rot4_eval.py -- PROTOCOL_SX.md, addendum Z4 (code/sx_z_rot3_eval.py with the band-limited masked views; reference view LM).  DEVELOPMENT: train images, val1 (devall-<ID> against the sel- sets) and val2 (fresh- sets), noise seed 0; no test image is read.
#   Score as code/sx_z_rot_eval.py (distances r to the UNMASKED upright bank images, d_g of the unmasked bank); only the unit changes: for a masked view v of code/sx_z_rot3.py,
#   unit_g(i) = |g(M x_i) - g(v_i)| (both masked: the masked upright image is the reference).  Groups: MC4 (MR90, MR180, MR270), MfC8 / MfC12 / MfC24 (MC4 and the masked Fourier
#   rotations by multiples of 45 / 30 / 15 degrees), MD4- (MT, MC4, MH).  References: none and the unmasked units of the square (stored bank views).
#   Per masked view (train images only): discriminability against the MASKED upright bank (own image left out, max over R), mean log unit, rank correlation with the unmasked transposed unit.
#   usage: python code/sx_z_rot4_eval.py <gpu> <tag>   -> runs/sx/z/rot4_<tag>.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata, spearmanr
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
QD = f'{ROOT}/runs/sx/q/gx/{tag}'; OD = f'{ROOT}/runs/sx/z'
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
B = np.load(f'{QD}/bank.npz'); O = np.load(f'{OD}/rot4/{tag}.npz'); VN = json.load(open(f'{OD}/rot4/{tag}.json'))['views']; C = B['f'].shape[-1] // 5; N = len(B['f']); assert O['f'].shape[:2] == (N, len(VN)) and VN[0] == 'LM'
names = sorted(f[:-4] for f in os.listdir(QD) if f.endswith('.npz') and f != 'bank.npz'); assert not any(n.startswith('test') for n in names)
Q = {n: np.load(f'{QD}/{n}.npz') for n in names}
idv = f'devall-{IDN[tag]}'; idf = f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]; vf = idf + '__vflip'
ORI = ['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); RS = [1, 2, 5, 10, 20]; lR = np.log(RS); RD = [1, 2, 5, 10, 20, 50]
wk = 1.0 / torch.arange(1, N + 1, device=dev).double(); wk = wk / wk.sum()
MV = VN[1:]; MR = lambda step: ['LMR90', 'LMR180', 'LMR270'] + [f'LMf{d}' for d in range(step, 360, step) if d % 90]
GROUPS = {'LMC4': MR(90), 'LMfC8': MR(45), 'LMfC12': MR(30), 'LMfC24': MR(15), 'LMD4-': ['LMT', 'LMR90', 'LMR180', 'LMR270', 'LMH']}
def lneg(q, U, cos): d2 = 2 - 2 * q @ U.T if cos else (q * q).sum(1, keepdim=True) + (U * U).sum(1)[None] - 2 * q @ U.T; return -0.5 * torch.log(d2.clamp_min(1e-12)).double()
T = {}; INFO = {}
def run(g, Bk, Ok, Qs, cos):            # Bk [N, 8, D] stored unmasked views (upright first), Ok [N, V, D] masked views (M first)
    U = Bk[:, 0].contiguous(); MU = Ok[:, 0].contiguous()
    lgv = lambda R0, W: torch.cat([0.5 * ((R0[:, None] - W[:, j:j + 8]) ** 2).sum(-1).clamp_min(1e-12).double().log() for j in range(0, W.shape[1], 8)], 1)
    l8 = lgv(U, Bk[:, 1:]); lm = lgv(MU, Ok[:, 1:]); LS = {'none': torch.zeros(N, device=dev).double()}
    LS.update({'e:' + k: l8[:, j] for j, k in enumerate(ORI)}); LS.update({v: lm[:, j] for j, v in enumerate(MV)})
    for k, ks in GROUPS.items(): LS[k] = torch.stack([LS[u] for u in ks], 1).mean(1)
    top = []
    for i in range(0, N, 500):
        s = lneg(U[i:i + 500], U, cos); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); top.append(s.topk(20, dim=1).values)
    d = float(-1 / np.polyfit(lR, torch.cat(top)[:, [r - 1 for r in RS]].mean(0).cpu().numpy(), 1)[0])
    info = dict(d=d, mean_log_unit={u: float(v.mean()) for u, v in LS.items()}, rho_transp={u: float(spearmanr(v.cpu().numpy(), LS['e:transp'].cpu().numpy())[0]) for u, v in LS.items() if u != 'none'})
    if g == 'f':
        def ell(W):
            out = []
            for i in range(0, N, 500):
                s = lneg(W[i:i + 500].contiguous(), MU, cos); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); out.append(s.topk(50, dim=1).values[:, [r - 1 for r in RD]])
            return torch.cat(out).cpu().numpy()
        up = ell(MU); disc = {}
        for j, v in enumerate(MV):
            tv = ell(Ok[:, j + 1]); a = [auc(up[:, q], tv[:, q]) for q in range(len(RD))]; disc[v] = dict(max=max(a), R=RD[int(np.argmax(a))], all=a)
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
json.dump(dict(tag=tag, N=N, idv=idv, idf=idf, sel=sel, nat=nat, groups=GROUPS, res=RES, info=INFO), open(f'{OD}/rot4_{tag}.json', 'w'))
for k in ('none', 'e:transp', 'LMT', 'LMR90', 'LMH', 'LMf45', 'LMf60', 'LMf120', 'LMC4', 'LMfC24'): r = RES[k + '|fz']; log(tag, f"{k:9s} val1 {r['val1']:.2f} | val2 {r['val2']:.2f}  fpr2 {r['fpr2']:.1f}  disc {INFO['f'].get('disc', {}).get(k, {}).get('max', float('nan')):.1f}")
log('SX_Z_ROT4_EVAL_DONE', tag, f'{time.time() - t0:.0f}s')
