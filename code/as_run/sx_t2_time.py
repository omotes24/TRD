# sx_t2_time.py -- PROTOCOL_SX.md, addendum T2: seconds per image of TRD and of CFS under the same conditions, CFS also with its pass stopped
#   after the last block it reads (nothing after that block enters its score).  ONE RTX 2080 Ti with nothing else on it; cudnn.benchmark off (the
#   default) for every row; three rounds of all rows, the median of the three per row.
#   <tag> (the five ID models of Table 1): fp32 network (DG_FP16=0) for every row, the batch of CFS's evaluation (ct_extract_defs.SPEC), the train
#     images of addendum T1 (the first ones of the bank array; one untimed warm-up batch; a whole number of batches, at least 64 timed images):
#       full      the full pass (no hook) on TRD's input (sigma 0.01, the shared noise of seed 0)
#       bpass     TRD's pass stopped at X, its two descriptors computed inside the pass (as code/sx_e_bench.py)
#       trd     bpass, then the score of code/sx_m_trd_score.py on the GPU with the bank of the main text (runs/sx/nt/feat/s0/<tag>: the N
#                 upright descriptors and log tau from the transposed ones; d_f and d_z of build_bank, not timed)
#       cfs_*     CFS as timed in addendum T1 (capture hooks of runs/sx/cfs_l7/s0/<tag>/meta.json, lambda 7, fresh noise of the CFS generator,
#                 heads diag and kNN with the bank descriptors of seed 0)
#       cfs_stop_* the same with the pass stopped after the last hooked block to fire; its scores are checked against cfs_* (same images, noise)
#       cpass     CFS's stopped pass with the pooling of its descriptors (no head)
#   u256 (Table S5): fp16 network (DG_FP16=1, as TRD, MSMA*, DiffPath and GEPC were evaluated and timed in addendum 3 of PROTOCOL_U.md), batch 8,
#     the 64 train images of that addendum (hooks and bank of runs/sx/u/cfs/s0/adm256c):  full, cpass, cfs_*, cfs_stop_*.
#   No test image is read; nothing is evaluated.   output: runs/sx/t2time/<tag>.json;  merge -> runs/sx/t2time.json
#   usage: DG_FP16=0 python code/sx_t2_time.py <gpu> <tag>  |  DG_FP16=1 python code/sx_t2_time.py <gpu> u256  |  python code/sx_t2_time.py <gpu> merge
import os, sys, json, time, math, platform
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
gpu, MODE = sys.argv[1], sys.argv[2]
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; NR = 3; SIGB = 0.01
import dgcore
from dgcore import ROOT, NPY, to_t, shared_noise
OD = f'{ROOT}/runs/sx/t2time'; os.makedirs(OD, exist_ok=True); log = lambda *s: print(*s, flush=True)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False

if MODE == 'merge':
    R = {t: json.load(open(f'{OD}/{t}.json')) for t in TAGS + ['u256']}
    sec = {t: {k: v['sec_per_image'] for k, v in R[t]['rows'].items()} for t in TAGS}; fr = {t: R[t]['fraction'] for t in TAGS}
    out = dict(sec=sec, mean={k: float(np.mean([sec[t][k] for t in TAGS])) for k in sec[TAGS[0]]},
               fraction=fr, fraction_mean={k: float(np.mean([fr[t][k] for t in TAGS])) for k in fr[TAGS[0]]},
               u256=dict(sec={k: v['sec_per_image'] for k, v in R['u256']['rows'].items()}, fraction=R['u256']['fraction']),
               check={t: R[t]['check'] for t in TAGS + ['u256']}, runs=R)
    json.dump(out, open(f'{ROOT}/runs/sx/t2time.json', 'w'), indent=1)
    log('SX_T2_TIME_MERGED', json.dumps({k: round(v, 5) for k, v in out['mean'].items()}), json.dumps({k: round(v, 3) for k, v in out['fraction_mean'].items()}),
        json.dumps({k: round(v, 4) for k, v in out['u256']['sec'].items()}), json.dumps(out['u256']['fraction'])); sys.exit(0)

dev = torch.device(f'cuda:{int(gpu)}')
class Stop(Exception): pass
def env():
    return dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, cudnn=torch.backends.cudnn.version(), host=platform.node(), loadavg=os.getloadavg(),
                fp16=os.environ.get('DG_FP16'), cudnn_benchmark=bool(torch.backends.cudnn.benchmark))

if MODE == 'u256':
    assert os.environ.get('DG_FP16') == '1', 'DG_FP16=1 (fp16, as evaluated and timed in addendum 3 of PROTOCOL_U.md)'
    import admwrap
    bs = 8; NT = 64
    P10 = {l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train10_paths.txt') if l.strip()}
    P100 = [l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train100_paths.txt') if l.strip()]
    A = np.load(f'{ROOT}/data/npy/j256_imagenet_train100.npy', mmap_mode='r'); assert len(A) == len(P100)
    pos = [i for i, p in enumerate(P100) if p not in P10][:NT + bs]; Xa = np.ascontiguousarray(A[np.asarray(pos)]); assert Xa.shape[1:] == (256, 256, 3) and Xa.dtype == np.uint8
    X, Xw = Xa[:NT], Xa[NT:]; den, net = admwrap.load_adm(dev, fp16=True); CD = f'{ROOT}/runs/sx/u/cfs/s0/adm256c'; IMG = dict(positions=pos[:NT], file='data/npy/j256_imagenet_train100.npy')
else:
    tag = MODE; assert tag in TAGS and os.environ.get('DG_FP16') == '0', 'DG_FP16=0 (fp32, as every prior method of Table 1)'
    from dgcore import load_model
    from ct_extract_defs import SPEC
    from sx_m_trd_score import build_bank, term
    spec, bankset, bs = SPEC[tag]; NT = max(1, math.ceil(64 / bs)) * bs
    A = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); Xa = np.ascontiguousarray(A[:NT + bs]); X, Xw = Xa[:NT], Xa[NT:]
    den, net = load_model(spec, dev); CD = f'{ROOT}/runs/sx/cfs_l7/s0/{tag}'; IMG = dict(file=f'{bankset}.npy', range=[0, NT + bs], warmup='the last batch')
mods = dict(net.named_modules()); eps0 = shared_noise(to_t(np.ascontiguousarray(Xw[:1]), dev).shape[1:], 0, 0, 0, dev)

# ---- CFS (code/cfs_extract_x.py and code/cfs_score.py, as in addendum T1 / addendum 3) ----
meta = json.load(open(f'{CD}/meta.json')); SEL = meta['hooks']; SIGC = float(np.exp(-meta['lam'] / 2)); EPS = 1e-6
Bk = torch.from_numpy(np.load(f'{CD}/bank__z.npy')).double().to(dev); D1 = 2 * meta['shapes'][SEL[0]][1]; slots = [(0, D1), (D1, Bk.shape[1])]
stat = [(Bk[:, s:e].mean(0), torch.clamp(Bk[:, s:e].var(0, unbiased=False), min=EPS)) for s, e in slots]
muc, sdc = Bk.mean(0), torch.clamp(Bk.std(0, unbiased=False), min=EPS); Bs = ((Bk - muc) / sdc).float()
order = []; hs = [mods[n].register_forward_hook(lambda m, i, o, n=n: order.append(n)) for n in SEL]
with torch.no_grad(): den(to_t(np.ascontiguousarray(Xw[:2]), dev), SIGC)                    # untimed probe: the order in which the hooked blocks fire
for h in hs: h.remove()
assert sorted(order) == sorted(SEL), order
LAST = order[-1]; cst = {}; gen = torch.Generator(device=dev)
def grab(n, stop):
    def f(m, i, o):
        if isinstance(o, (tuple, list)): o = o[0]
        if torch.is_tensor(o) and o.ndim == 4: cst[n] = o
        if stop and n == LAST: raise Stop()
    return f
def pool(o): o = o.float(); return torch.cat([o.mean((2, 3)), torch.sqrt(torch.clamp(o.var((2, 3), unbiased=False), min=EPS))], 1)
@torch.no_grad()
def cdesc(xb, stop):
    x = to_t(np.ascontiguousarray(xb), dev); hs = [mods[n].register_forward_hook(grab(n, stop)) for n in SEL]; cst.clear()
    try: den(x + SIGC * torch.randn(x.shape, generator=gen, device=dev), SIGC)
    except Stop: pass
    finally:
        for h in hs: h.remove()
    return torch.cat([pool(cst[n]) for n in SEL], 1)
@torch.no_grad()
def chead(xb, which, stop):
    Z = cdesc(xb, stop).double()
    if which == 'diag': return (-torch.stack([((Z[:, s:e] - m) ** 2 / v).mean(1) for (s, e), (m, v) in zip(slots, stat)], 1).mean(1)).cpu().numpy()
    Zs = ((Z - muc) / sdc).float(); return torch.cat([(-torch.cdist(Zs[i:i + 1000], Bs).topk(10, dim=1, largest=False).values.mean(1)) for i in range(0, len(Zs), 1000)]).double().cpu().numpy()
@torch.no_grad()
def full(xb): x = to_t(np.ascontiguousarray(xb), dev); den(x + SIGB * eps0, SIGB)
items = [('full', full), ('cpass', lambda xb: cdesc(xb, True)), ('cfs_diag', lambda xb: chead(xb, 'diag', False)), ('cfs_knn', lambda xb: chead(xb, 'knn', False)),
         ('cfs_stop_diag', lambda xb: chead(xb, 'diag', True)), ('cfs_stop_knn', lambda xb: chead(xb, 'knn', True))]
CHK = dict(cfs_hooks=SEL, cfs_last_block=LAST)

# ---- TRD (the five ID models; at 256x256 the stored values of addendum 3 are used, same precision and settings) ----
if MODE != 'u256':
    FD = f'{ROOT}/runs/sx/nt/feat/s0/{tag}'; MA = json.load(open(f'{FD}/ap/meta.json')); BLK = json.load(open(f'{ROOT}/runs/up/feat/s0/{tag}/meta.json'))['blocks']
    iu, ix = MA['i_upright'], MA['i_exit']; assert BLK[iu] == MA['upright'] and BLK[ix] == MA['exit']; it = MA['ori'].index('transp')
    Gf = np.ascontiguousarray(np.load(f'{FD}/union.npy', mmap_mode='r')[:, [0, it]]).astype(np.float32)
    Gz = np.ascontiguousarray(np.load(f'{FD}/ap/bank.npy', mmap_mode='r')[:, [0, it]]).astype(np.float32); mu, sd = Gz[:, 0].mean(0), Gz[:, 0].std(0) + 1e-6
    bf = build_bank(F.normalize(torch.from_numpy(Gf).to(dev), dim=-1), unit=True); bz = build_bank(torch.from_numpy((Gz - mu) / sd).to(dev))
    mut, sdt = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev); bst = {}
    def mk(i):
        def hook(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float()
            bst[i] = (o - o.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if i == iu: bst['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == ix: raise Stop()
        return hook
    @torch.no_grad()
    def bdesc(xb):
        x = to_t(np.ascontiguousarray(xb), dev); hs = [mods[BLK[i]].register_forward_hook(mk(i)) for i in range(ix + 1)]; bst.clear()
        try: den(x + SIGB * eps0, SIGB)
        except Stop: pass
        finally:
            for h in hs: h.remove()
        assert len(bst) == ix + 2
        return F.normalize(bst['f'], dim=-1), (torch.stack([bst[i] for i in range(ix + 1)], 1) - mut) / sdt
    @torch.no_grad()
    def trd(xb): qf, qz = bdesc(xb); return (bf[2] * term(qf, bf[0], bf[1], True) + bz[2] * term(qz, bz[0], bz[1], False)).cpu().numpy()
    items += [('bpass', bdesc), ('trd', trd)]
    CHK.update(U=BLK[iu], X=BLK[ix], N=len(Gf), d_f=bf[2], d_z=bz[2], cfs_last_block_index=[i for i, b in enumerate(BLK) if LAST == b or LAST.startswith(b + '.')], i_X=ix)

def timed(fn):
    gen.manual_seed(17)                                                                     # the CFS generator: the same noise in every row and round
    for i in range(0, len(Xw), bs): fn(Xw[i:i + bs])
    torch.cuda.synchronize(dev); t1 = time.perf_counter()
    out = [fn(X[i:i + bs]) for i in range(0, len(X), bs)]
    torch.cuda.synchronize(dev); return (time.perf_counter() - t1) / len(X), out

T = {k: [] for k, _ in items}; O = {}
for r in range(NR):
    for k, fn in items:
        s, o = timed(fn); T[k].append(s)
        if r == 0 and isinstance(o[0], np.ndarray): O[k] = np.concatenate(o)
    log('round', r, json.dumps({k: round(v[-1] * 1000, 3) for k, v in T.items()}))
rows = {k: dict(sec_per_image=float(np.median(v)), rounds=v, batch=bs, n_images=len(X)) for k, v in T.items()}
md = lambda k: rows[k]['sec_per_image']
fraction = dict(cpass_over_full=md('cpass') / md('full'), cfs_stop_over_cfs=md('cfs_stop_diag') / md('cfs_diag'))
if MODE != 'u256': fraction.update(bpass_over_full=md('bpass') / md('full'), trd_over_full=md('trd') / md('full'))
for w in ('diag', 'knn'):
    a, b = O[f'cfs_{w}'], O[f'cfs_stop_{w}']; CHK[f'stop_vs_full_{w}_maxabs'] = float(np.abs(a - b).max()); CHK[f'stop_vs_full_{w}_scale'] = float(np.abs(a).max())
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a, b, rtol=1e-4, atol=1e-6), (w, CHK)
if 'trd' in O: assert np.isfinite(O['trd']).all(); CHK['trd_finite'] = True
R = dict(mode=MODE, rows=rows, fraction=fraction, check=CHK, images=IMG, env=env(), date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
fo = f'{OD}/{MODE}.json'; json.dump(R, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
log('SX_T2_TIME_DONE', MODE, json.dumps({k: round(v['sec_per_image'] * 1000, 3) for k, v in rows.items()}), json.dumps(fraction), json.dumps({k: v for k, v in CHK.items() if 'maxabs' in k}))
