# rv_dev_extract.py <gpu> <tag> -- runs/rv/PROTOCOL_RV.md, part D (DEVELOPMENT ONLY: the 5,000 development-bank images and the rows devall- / sel- / fresh- of runs/ok/sets_<tag>.json;
#   noise seed 0; no test image).  Full forward passes of the frozen denoiser:
#     per block b: channel means and standard deviations ('ms'), channel log amplitudes log max |h - mean| ('la'); the output D(y) ('o<sigma>') at sigma = 0.01, 0.1, 0.5.
#     bank views: id; transp / hflip = the copy plus the same noise image (features, as BURST: the noise is not transformed);
#                 outT / outH at each sigma = g^-1 D(g y), y = x + sigma eps (the noisy image is transformed, so that g^-1 D(g y) - D(y) is the equivariance defect).
#   output: runs/rv/dev/<tag>/{bank__<view>__{ms,la}.npy, bank__{o,oT,oH}<s>.npy, <set>__{ms,la}.npy, <set>__o<s>.npy, meta.json}
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prior_detectors'))   # dgcore.py, ct_extract_defs.py
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; spec, bankset, bs = SPEC[tag]; bs = min(bs, 250); t0 = time.time(); log = lambda *s: print(*s, flush=True)
OUT = f'{ROOT}/runs/rv/dev/{tag}'; os.makedirs(OUT, exist_ok=True); assert not os.path.exists(f'{OUT}/meta.json'), 'done already'
fd = f'{ROOT}/runs/up/feat/s0/{tag}'; BL = json.load(open(f'{fd}/meta.json'))['blocks']; MA = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{tag}/ap/meta.json')); bu, bx = MA['i_upright'], MA['i_exit']
assert len(BL) == MA['n_blocks'] and BL[bu] == MA['upright'] and BL[bx] == MA['exit']
den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); store = {}
def mk(i):
    def f(m, inp, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mu = o.mean((2, 3))
        store[i] = (mu, o.std((2, 3), correction=0), (o - mu[..., None, None]).abs().amax((2, 3)).clamp_min(1e-20).log())
    return f
for i in range(len(BL)): mods[BL[i]].register_forward_hook(mk(i))
SIG = {'010': 0.01, '100': 0.1, '500': 0.5}
@torch.no_grad()
def fwd(y, sig, feats):
    store.clear(); o = den(y, sig).float()
    if not feats: return o, None, None
    ms = torch.cat([torch.cat([store[i][0], store[i][1]], 1) for i in range(len(BL))], 1); la = torch.cat([store[i][2] for i in range(len(BL))], 1)
    return o, ms, la
def run(get, n, views):
    """views: list of (key, transform of the clean image or None, transform of the noisy image or None, inverse for the output or None, sigma key, feats)"""
    R = {}
    for i in range(0, n, bs):
        x = get(i, min(i + bs, n)); eps = shared_noise(x.shape[1:], 0, 0, 0, dev)
        for key, tc, tn, inv, sk, feats in views:
            sig = SIG[sk]; y = (tc(x) if tc else x) + sig * eps; y = tn(y) if tn else y; o, ms, la = fwd(y, sig, feats); o = inv(o) if inv else o
            if feats: R.setdefault(f'{key}__ms', []).append(ms.half().cpu().numpy()); R.setdefault(f'{key}__la', []).append(la.half().cpu().numpy())
            if key in ('id',) or inv: R.setdefault(f'{key}__o{sk}', []).append(o.half().cpu().numpy())
    return {k: np.concatenate(v) for k, v in R.items()}
T, H = TF['transp'], TF['hflip']
full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, _ = bank_indices(len(full)); pos = np.load(f'{fd}/views__idx.npy'); bi = bidx[pos]
getb = lambda a, b: to_t(np.stack([full[j] for j in bi[a:b]]), dev)
VB = [('id', None, None, None, '010', True), ('transp', T[0], None, None, '010', True), ('hflip', H[0], None, None, '010', True)]
for sk in SIG:
    if sk != '010': VB.append(('id', None, None, None, sk, False))
    VB += [('oT', None, T[0], T[1], sk, False), ('oH', None, H[0], H[1], sk, False)]
# ---- code path: f at U and z up to X of the first 64 bank images against the stored development descriptors
Z = np.load(f'{ROOT}/runs/sx/m/feat/sig_{tag}_s010.npz'); chk = run(getb, 64, VB[:2]); Cs = [mods[BL[i]] for i in range(len(BL))]
dims = None
def split(ms, la):
    global dims
    if dims is None:
        x = getb(0, 2); fwd(x + 0.01 * shared_noise(x.shape[1:], 0, 0, 0, dev), 0.01, True); dims = [int(store[i][0].shape[1]) for i in range(len(BL))]
    o = np.concatenate([[0], np.cumsum(dims)]); f = ms[:, 2 * o[bu]:2 * o[bu + 1]].astype(np.float32); z = np.stack([la[:, o[i]:o[i + 1]].astype(np.float32).mean(1) for i in range(bx + 1)], 1); return f, z
un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True); ck = {}
for v, key in enumerate(('id', 'transp')):
    f, z = split(chk[f'{key}__ms'], chk[f'{key}__la']); ck[key] = dict(f_unit_max_abs=float(np.abs(un(f) - un(Z['BF'][:64, v])).max()), z_max_abs=float(np.abs(z - Z['BZ'][:64, v]).max()))
log(tag, 'check against the stored development descriptors (64 bank images):', ck)
assert all(c['f_unit_max_abs'] < 5e-3 and c['z_max_abs'] < 2e-2 for c in ck.values()), ck      # la is stored in fp16: the profile agrees to about 1e-2
R = run(getb, len(bi), VB)
for k, v in R.items(): np.save(f'{OUT}/bank__{k}.npy', v)
log(tag, 'bank', {k: v.shape for k, v in R.items()}, f'{time.time() - t0:.0f}s')
rows = [r for r in json.load(open(f'{ROOT}/runs/ok/sets_{tag}.json')) if r[0].startswith(('devall-', 'sel-', 'fresh-')) and os.path.exists(f'{NPY}/{r[1]}.npy')]
for name, data, idx, pre in rows:
    xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); idx = np.asarray(idx, np.int64); tf = (lambda x: x) if pre in ('none', 'id') else TF[pre][0]
    get = lambda a, b: tf(to_t(np.stack([xs[j] for j in idx[a:b]]), dev)); R = run(get, len(idx), [('id', None, None, None, sk, sk == '010') for sk in SIG])
    for k, v in R.items(): np.save(f'{OUT}/{name}__{k[4:]}.npy', v)
json.dump(dict(tag=tag, blocks=BL, dims=dims, i_upright=bu, i_exit=bx, sigmas=SIG, bank=len(bi), sets=[[r[0], r[1], len(r[2]), r[3]] for r in rows], check=ck, seconds=time.time() - t0), open(f'{OUT}/meta.json', 'w'), indent=1)
log('RV_DEV_EXTRACT_DONE', tag, len(rows), 'sets', f'{time.time() - t0:.0f}s')
