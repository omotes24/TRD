# sx_m_sig.py -- addendum M, DEVELOPMENT (train images and val1 / val2, noise seed 0; no test image): the noise level of the one pass, below and around sigma_1 = 0.01.
#   derived from sx_q_vw.py; views: s002 / s005 / s010 / s020 = x + sigma eps with the noise-level input sigma; c002 = the clean image with the noise-level input 0.002.
#   the descriptors of every view are also stored: runs/sx/m/feat/sig_<tag>_<view>.npz
#   views of the input (the bank and the test image are treated alike): std = x + sigma_1 eps (TRD);  blur = 2x2 block average (half resolution, enlarged back);  bil = bilinear down and up;
#   grey = channel mean;  hp = x - blur (detail only);  s05 / s20 = x + sigma eps with sigma = 0.05 / 0.2 (noise-level input = sigma);  c10 / c50 = the clean image with the noise-level input 0.1 / 0.5.
#   Per view: 5,000 bank images as given and transposed, the dev sets; one pass stopped at X (U, X as in TRD): f = [mean, std] of U, z = amplitude profile; TRD with the transposition.
#   usage: python code/sx_m_sig.py <gpu> <tag> [views]    -> runs/sx/m/sig_<tag>.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, SIGS, bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; spec, bankset, bs = SPEC[tag]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
fd = f'{ROOT}/runs/up/feat/s0/{tag}'; M = json.load(open(f'{fd}/meta.json')); BL = M['blocks']; MA = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{tag}/ap/meta.json')); bu, bx = MA['i_upright'], MA['i_exit']; nb = bx + 1
den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); store = {}
class Stop(Exception): pass
def mk(i):
    def f(m, inp, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mu = o.mean((2, 3)); store[i] = (o - mu[..., None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
        if i == bu: store['u'] = torch.cat([mu, o.std((2, 3), correction=0)], 1)
        if i == bx: raise Stop()
    return f
for i in range(nb): mods[BL[i]].register_forward_hook(mk(i))
blur = lambda x: F.interpolate(F.avg_pool2d(x, 2), scale_factor=2, mode='nearest'); bil = lambda x: F.interpolate(F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False, antialias=True), scale_factor=2, mode='bilinear', align_corners=False)
VIEWS = {'s002': (lambda x: x, 0.002, 0.002), 's005': (lambda x: x, 0.005, 0.005), 's010': (lambda x: x, 0.01, 0.01), 's020': (lambda x: x, 0.02, 0.02), 'c002': (lambda x: x, 0.0, 0.002),
         's0005': (lambda x: x, 0.0005, 0.0005), 's001': (lambda x: x, 0.001, 0.001), 's050': (lambda x: x, 0.05, 0.05), 's100': (lambda x: x, 0.1, 0.1), 's200': (lambda x: x, 0.2, 0.2)}
if len(sys.argv) > 3: VIEWS = {k: VIEWS[k] for k in sys.argv[3].split(',')}
@torch.no_grad()
def both(x, view):
    fn, sn, sc = VIEWS[view]; x = fn(x); eps = shared_noise(x.shape[1:], 0, 0, 0, dev); store.clear()
    try: den(x + sn * eps, sc)
    except Stop: pass
    return store['u'].cpu().numpy().astype(np.float32), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy().astype(np.float32)
full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); pos = np.load(f'{fd}/views__idx.npy')
rows = [r for r in json.load(open(f'{ROOT}/runs/ok/sets_{tag}.json')) if r[0].startswith(('devall-', 'sel-', 'fresh-')) and os.path.exists(f'{NPY}/{r[1]}.npy')]
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); RS = [1, 2, 5, 10, 20]; lR = np.log(RS); RES = {}
def lneg(q, U): d2 = (q * q).sum(1, keepdim=True) + (U * U).sum(1)[None] - 2 * q @ U.T; return -0.5 * torch.log(d2.clamp_min(1e-12)).double()
for view in VIEWS:
    Fo, Zo = [], []
    for i in range(0, len(pos), bs):
        x = to_t(np.stack([full[j] for j in bidx[pos[i:i + bs]]]), dev); r = [both(x, view), both(TF['transp'][0](x), view)]; Fo.append(np.stack([a for a, _ in r], 1)); Zo.append(np.stack([b for _, b in r], 1))
    BF, BZ = np.concatenate(Fo), np.concatenate(Zo); N = len(BF); Q = {}
    for name, data, idx, pre in rows:
        xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); idx = np.asarray(idx, np.int64); Fo, Zo = [], []
        for i in range(0, len(idx), bs):
            x = to_t(np.stack([xs[j] for j in idx[i:i + bs]]), dev); a, b = both(x if pre in ('none', 'id') else TF[pre][0](x), view); Fo.append(a); Zo.append(b)
        Q[name] = (np.concatenate(Fo), np.concatenate(Zo))
    os.makedirs(f'{ROOT}/runs/sx/m/feat', exist_ok=True); np.savez(f'{ROOT}/runs/sx/m/feat/sig_{tag}_{view}.npz', BF=BF, BZ=BZ, names=np.array(list(Q)), **{f'F{i}': Q[n][0] for i, n in enumerate(Q)}, **{f'Z{i}': Q[n][1] for i, n in enumerate(Q)})
    names = list(Q); idv = f'devall-{IDN[tag]}'; idf = f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]; vf = idf + '__vflip'
    wk = 1.0 / torch.arange(1, N + 1, device=dev).double(); wk = wk / wk.sum(); S = {n: 0.0 for n in names}; P = {}; mu, sd = BZ[:, 0].mean(0), BZ[:, 0].std(0) + 1e-6
    for g in 'fz':
        Bk = F.normalize(t_(BF), dim=-1) if g == 'f' else t_((BZ - mu) / sd); U = Bk[:, 0].contiguous(); ls = 0.5 * ((U - Bk[:, 1]) ** 2).sum(-1).clamp_min(1e-12).double().log(); top = []
        for i in range(0, N, 500):
            s = lneg(U[i:i + 500], U); s[torch.arange(len(s), device=dev), torch.arange(i, i + len(s), device=dev)] = -float('inf'); top.append(s.topk(20, dim=1).values[:, [r - 1 for r in RS]])
        d = float(-1 / np.polyfit(lR, torch.cat(top).mean(0).cpu().numpy(), 1)[0])
        for n in names:
            q = F.normalize(t_(Q[n][0]), dim=-1) if g == 'f' else t_((Q[n][1] - mu) / sd); s, j = lneg(q, U).sort(1, descending=True); v = d * ((s + ls[j]) * wk[None]).sum(1).cpu().numpy(); S[n] = S[n] + v; P[(g, n)] = v
    a1 = [auc(S[idv], S[n]) for n in sel]; a2 = [auc(S[idf], S[n]) for n in nat]
    RES[view] = dict(val1=float(np.mean(a1)), val2=float(np.mean(a2)), ud=auc(S[idf], S[vf]) if vf in S else None, fpr1=float(np.mean([fpr95(S[idv], S[n]) for n in sel])), fpr2=float(np.mean([fpr95(S[idf], S[n]) for n in nat])), v2=dict(zip(nat, a2)), v1=dict(zip(sel, a1)))
    log(tag, f'{view:5s} val1 {RES[view]["val1"]:.2f} | val2 {RES[view]["val2"]:.2f}  ud {RES[view]["ud"]:.1f}  fpr2 {RES[view]["fpr2"]:.1f}   ' + ' '.join(f'{k[6:][:9]} {v:.1f}' for k, v in RES[view]['v2'].items()), f'{time.time() - t0:.0f}s')
    json.dump(dict(res=RES), open(f'{ROOT}/runs/sx/m/sig_{tag}' + ('_' + sys.argv[3].replace(',', '+') if len(sys.argv) > 3 else '') + '.json', 'w'))
log('SX_M_SIG_DONE', tag, f'{time.time() - t0:.0f}s')
