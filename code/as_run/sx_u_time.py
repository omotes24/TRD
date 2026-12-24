# sx_u_time.py -- PROTOCOL_U.md, addendum 3: seconds per image of the seven scores of addendum 2 (runs/sx/u/bl.json) on ONE RTX 2080 Ti with
#   nothing else on it.  Every method runs as it was run (network precision, batch, cudnn setting and code path of E1 / CFS / addendum 2),
#   timed from the preprocessed 256x256 uint8 images held in host memory to the scores on the host, the head included:
#     trd   the stopped pass of code/sx_u_extract.py (fp16, batch 8, sigma_1 0.01, shared noise of seed 0, hooks up to X = output_blocks.7,
#             f at U = output_blocks.2) and code/sx_m_trd_score.py on the GPU with the 10,000-image bank of seed 0 (as code/sx_u_eval.py);
#             'no unit' = the same sums with log tau = 0; also the stopped pass alone and the full pass (hooks removed, same batch), for the
#             fraction of one pass of the main text.
#     cfs     the capture of code/cfs_extract_x.py (hooks of runs/sx/u/cfs/s0/adm256c/meta.json, lambda 7, fresh noise, batch 8,
#             cudnn.benchmark) and each head of code/cfs_score.py (diag, kNN head) with the bank descriptors of seed 0; fp32 network (as evaluated).
#     cfs16   the same with the fp16 network (reference only; CFS was evaluated in fp32).
#     dp, ms  run_stat() of code/sx_u_bl.py (fp16, batch 8) and the GMM of addendum 2 (StandardScaler + GaussianMixture with the parameters
#             selected there, read from runs/sx/u/bl.json, refitted on bl-cal; score_samples).
#     gepc    score_loader() of the official GEPC code with runs/sx/u/bl/gepc/fit.pt (batches of one image, as evaluated).
#   Images: 64 ImageNet train images outside the 10,000-image bank (the first ones of data/npy/j256_imagenet_train100.npy whose path is not
#   in j256_imagenet_train10), after an untimed warm-up on the next ones.  No test image is read and nothing is evaluated.
#   NFE = images passed through the U-Net per input image (forward pre-hook on the U-Net).
#   output: runs/sx/u/time/<mode>.json;  merge -> runs/sx/u/time.json
#   usage: python code/sx_u_time.py <gpu> trd|cfs16|dp|ms|gepc|merge     DG_FP16=0 python code/sx_u_time.py <gpu> cfs
import os, sys, json, time, platform
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
gpu, mode = sys.argv[1], sys.argv[2]
assert (os.environ.get('DG_FP16') == '0') == (mode == 'cfs'), 'DG_FP16=0 for cfs only'
import dgcore
from dgcore import ROOT, to_t
U = f'{ROOT}/runs/sx/u'; OD = f'{U}/time'; os.makedirs(OD, exist_ok=True); NT = 64
dev = torch.device(f'cuda:{int(gpu)}'); log = lambda *s: print(*s, flush=True)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def images(nwarm):
    P10 = {l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train10_paths.txt') if l.strip()}
    P100 = [l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train100_paths.txt') if l.strip()]
    A = np.load(f'{ROOT}/data/npy/j256_imagenet_train100.npy', mmap_mode='r'); assert len(A) == len(P100)
    pos = [i for i, p in enumerate(P100) if p not in P10][:NT + nwarm]; X = np.ascontiguousarray(A[np.asarray(pos)])
    assert X.shape[1:] == (256, 256, 3) and X.dtype == np.uint8
    return X[:NT], X[NT:], pos


class Count:
    """images passed through the U-Net"""
    def __init__(self, net):
        self.n = 0
        try: net.register_forward_pre_hook(self.hook, with_kwargs=True)
        except TypeError: net.register_forward_pre_hook(lambda m, a: self.hook(m, a, {}))
    def hook(self, m, args, kwargs): x = args[0] if args else next(iter(kwargs.values())); self.n += int(x.shape[0])


def timed(fn, X, Xw, bs):
    """warm-up on Xw (untimed), then fn on X in batches of bs; seconds per image, U-Net images per image, outputs"""
    for i in range(0, len(Xw), bs): fn(Xw[i:i + bs])
    torch.cuda.synchronize(dev); cnt.n = 0; t1 = time.perf_counter()
    out = [fn(X[i:i + bs]) for i in range(0, len(X), bs)]
    torch.cuda.synchronize(dev); dt = time.perf_counter() - t1
    return dict(sec_per_image=dt / len(X), nfe_per_image=cnt.n / len(X), n_images=len(X), batch=bs), out


def env():
    return dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                python=platform.python_version(), host=platform.node(), cudnn_benchmark=bool(torch.backends.cudnn.benchmark), loadavg=os.getloadavg())


def save(R):
    R.update(mode=mode, env=env(), date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    fo = f'{OD}/{mode}.json'; json.dump(R, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo); log('SX_U_TIME_DONE', mode, json.dumps(R))


if mode == 'trd':
    import admwrap, torch.nn.functional as F
    from sx_m_trd_score import build_bank, term
    from dgcore import shared_noise
    tag, seed, sig, bs = 'adm256c', 0, 0.01, 8
    G = f'{ROOT}/runs/sx/g/feat/s{seed}/{tag}'; MG = json.load(open(f'{G}/meta.json'))
    BLK = json.load(open(f'{ROOT}/runs/tc3/feat/s0/{tag}/meta.json'))['blocks']; bu, bx = MG['i_upright'], MG['i_exit']; nb = bx + 1
    assert (bu, bx) == (21, 26) and BLK[bu] == MG['upright'] and BLK[bx] == MG['exit']
    X, Xw, pos = images(bs); den, net = admwrap.load_adm(dev, fp16=True); cnt = Count(net); mods = dict(net.named_modules()); store = {}
    class Stop(Exception): pass
    def mk(i):
        def f(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float()
            store[i] = (o - o.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return f
    hooks = [mods[BLK[i]].register_forward_hook(mk(i)) for i in range(nb)]
    Fb = np.concatenate([np.load(f'{G}/bank_f_p{i}of4.npy') for i in range(4)])[:, [0, 6]]; Zb = np.concatenate([np.load(f'{G}/bank_z_p{i}of4.npy') for i in range(4)])[:, [0, 6]].astype(np.float32)
    assert len(Fb) == len(Zb) == 10000; mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6           # the bank (not timed), as banks() of code/sx_u_eval.py
    bf = build_bank(F.normalize(torch.from_numpy(Fb).to(dev).float(), dim=-1), unit=True); bz = build_bank(torch.from_numpy((Zb - mu) / sd).to(dev))
    mu_t, sd_t = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev); z0f, z0z = torch.zeros_like(bf[1]), torch.zeros_like(bz[1])
    @torch.no_grad()
    def desc(xb):                                  # one() of code/sx_u_extract.py (f kept in fp16 as stored), then the normalisation of score_all()
        x = to_t(np.ascontiguousarray(xb), dev); e = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
        try: den(x + sig * e, sig)
        except Stop: pass
        assert len(store) == nb + 1
        return F.normalize(store['f'].half().float(), dim=-1), (torch.stack([store[i] for i in range(nb)], 1) - mu_t) / sd_t
    @torch.no_grad()
    def score(xb, unit=True):
        qf, qz = desc(xb)
        return (bf[2] * term(qf, bf[0], bf[1] if unit else z0f, True) + bz[2] * term(qz, bz[0], bz[1] if unit else z0z, False)).cpu().numpy()
    R = {}
    R['trd'], o = timed(score, X, Xw, bs); s_b = np.concatenate(o)
    R['no unit'], o = timed(lambda xb: score(xb, False), X, Xw, bs)
    R['stopped pass'], _ = timed(lambda xb: [t.cpu() for t in desc(xb)], X, Xw, bs)
    for h in hooks: h.remove()
    @torch.no_grad()
    def full(xb):
        x = to_t(np.ascontiguousarray(xb), dev); e = shared_noise(x.shape[1:], seed, 0, 0, dev); return den(x + sig * e, sig).float().mean().item()
    R['full pass'], _ = timed(full, X, Xw, bs)
    R['fraction'] = dict(stopped_over_full=R['stopped pass']['sec_per_image'] / R['full pass']['sec_per_image'], trd_over_full=R['trd']['sec_per_image'] / R['full pass']['sec_per_image'])
    R['check'] = dict(finite=bool(np.isfinite(s_b).all()), d_f=bf[2], d_z=bz[2], n_bank=len(Fb), U=BLK[bu], X=BLK[bx]); R['images'] = pos[:NT]; save(R)

elif mode in ('cfs', 'cfs16'):
    import admwrap
    torch.backends.cudnn.benchmark = True; bs = 8; EPS = 1e-6
    CD = f'{U}/cfs/s0/adm256c'; meta = json.load(open(f'{CD}/meta.json')); SEL = meta['hooks']; SIG = float(np.exp(-meta['lam'] / 2)); assert abs(SIG - meta['sigma']) < 1e-12
    X, Xw, pos = images(bs); den, net = admwrap.load_adm(dev, fp16=(mode == 'cfs16')); cnt = Count(net); mods = dict(net.named_modules()); store = {}
    def grab(n):
        def f(m, i, o):
            if isinstance(o, (tuple, list)): o = o[0]
            if torch.is_tensor(o) and o.ndim == 4: store[n] = o
        return f
    def pool(o): o = o.float(); return torch.cat([o.mean((2, 3)), torch.sqrt(torch.clamp(o.var((2, 3), unbiased=False), min=EPS))], 1)
    B = torch.from_numpy(np.load(f'{CD}/bank__z.npy')).double().to(dev); D1 = 2 * meta['shapes'][SEL[0]][1]; slots = [(0, D1), (D1, B.shape[1])]   # heads of code/cfs_score.py (bank: not timed)
    stat = [(B[:, s:e].mean(0), torch.clamp(B[:, s:e].var(0, unbiased=False), min=EPS)) for s, e in slots]
    mu, sd = B.mean(0), torch.clamp(B.std(0, unbiased=False), min=EPS); Bs = ((B - mu) / sd).float()
    gen = torch.Generator(device=dev); gen.manual_seed(1000003 * 0 + 17)
    @torch.no_grad()
    def desc(xb):                                  # forward_capture() of code/cfs_extract_x.py
        x = to_t(np.ascontiguousarray(xb), dev); hs = [mods[n].register_forward_hook(grab(n)) for n in SEL]; store.clear()
        try: eps = torch.randn(x.shape, generator=gen, device=dev); den(x + SIG * eps, SIG)
        finally:
            for h in hs: h.remove()
        return torch.cat([pool(store[n]) for n in SEL], 1)
    @torch.no_grad()
    def head(xb, which):
        Z = desc(xb).double()
        if which == 'diag': return (-torch.stack([((Z[:, s:e] - m) ** 2 / v).mean(1) for (s, e), (m, v) in zip(slots, stat)], 1).mean(1)).cpu().numpy()
        Zs = ((Z - mu) / sd).float(); return (-torch.cdist(Zs, Bs).topk(10, dim=1, largest=False).values.mean(1)).double().cpu().numpy()
    R = {}
    for w in ('diag', 'knn'): R[w], o = timed(lambda xb: head(xb, w), X, Xw, bs); assert np.isfinite(np.concatenate(o)).all()
    R['precision'] = 'fp32' if mode == 'cfs' else 'fp16'; R['hooks'] = SEL; R['images'] = pos[:NT]; save(R)

elif mode in ('dp', 'ms', 'gepc'):
    sys.argv = [sys.argv[0], gpu, mode]; import sx_u_bl as XB        # reads <gpu> <mode> at import
    import admwrap
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    nw = 1 if mode == 'gepc' else 8; X, Xw, pos = images(nw); den, net = admwrap.load_adm(dev, fp16=True); cnt = Count(net); R = {}
    if mode in ('dp', 'ms'):
        BJ = json.load(open(f'{U}/bl.json')); gp = BJ['cost']['DiffPath' if mode == 'dp' else 'MSMA*']['gmm']
        Z = [np.load(f'{U}/bl/{mode}/bl-cal_p{i}of2.npz') for i in range(2)]; cal = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k not in ('sec_per_image', 't_ms', 'sig_ms', 't_dp', 'idx')}
        feat = (lambda d: np.column_stack([d['e1'].sum(1), d['e2'].sum(1), d['e3'].sum(1), d['d1'].sum(1), d['d2'].sum(1), d['d3'].sum(1)])) if mode == 'dp' else (lambda d: d['msn'])
        est = Pipeline([('scaler', StandardScaler()), ('GMM', GaussianMixture(random_state=0, n_components=gp['GMM__n_components'], covariance_type=gp['GMM__covariance_type'], max_iter=gp['GMM__max_iter']))]).fit(feat(cal))
        R[mode], o = timed(lambda xb: est.score_samples(feat(XB.run_stat(mode, den, xb, np.arange(len(xb))))), X, Xw, 8); R['gmm'] = gp
        assert np.isfinite(np.concatenate(o)).all()
    else:
        Fit = torch.load(f'{U}/bl/gepc/fit.pt', weights_only=False); m = XB.gepc_obj(Fit['state']); A = XB.ADMAdapter(net, dev)
        def g(xb): m._gen = None; return np.asarray(m.score_loader(A, XB.batches(xb, np.arange(len(xb)), 1)))
        R['gepc'], o = timed(g, X, Xw, len(X)); R['gepc']['batch'] = 1; R['kept_t'] = sorted(Fit['state']['_t_kept']); assert np.isfinite(np.concatenate(o)).all()
    R['images'] = pos[:NT]; save(R)

elif mode == 'merge':
    T = {m: json.load(open(f'{OD}/{m}.json')) for m in ('trd', 'cfs', 'cfs16', 'dp', 'ms', 'gepc')}
    rows = {'TRD': T['trd']['trd'], 'no unit': T['trd']['no unit'], 'CFS (diag)': T['cfs']['diag'], 'CFS (kNN head)': T['cfs']['knn'],
            'GEPC': T['gepc']['gepc'], 'MSMA*': T['ms']['ms'], 'DiffPath': T['dp']['dp']}
    out = dict(rows=rows, trd_fraction=T['trd']['fraction'], trd_stopped_pass=T['trd']['stopped pass'], full_pass_fp16=T['trd']['full pass'],
               cfs_fp16=dict(diag=T['cfs16']['diag'], knn=T['cfs16']['knn']), env={m: T[m]['env'] for m in T}, dates={m: T[m]['date'] for m in T})
    assert len({json.dumps(T[m]['images']) for m in T}) == 1
    json.dump(out, open(f'{U}/time.json', 'w'), indent=1); log('SX_U_TIME_MERGED', json.dumps({k: round(v['sec_per_image'], 4) for k, v in rows.items()}), T['trd']['fraction'])
