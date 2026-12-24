# sx_t1_time.py -- PROTOCOL_SX.md, addendum T1: seconds per image of the methods of Table 1 of the manuscript (the five ID models of the main text) on ONE
#   RTX 2080 Ti with nothing else on it.  Every method runs with the precision and batch of its evaluation (CFS: fp32 and the batch of ct_extract_defs.SPEC;
#   the methods of the test split: fp32 and the batches of code/e11_mk_bl_jobs.py) and with the number of network evaluations that Table 1 gives:
#     cfs   the capture of code/cfs_extract_x.py (hooks of runs/sx/cfs_l7/s0/<tag>/meta.json, lambda 7, fresh noise, cudnn.benchmark) and each head of
#           code/cfs_score.py with the bank descriptors of seed 0 (diag; kNN head)                                                        1 pass
#     dp    diffpath() of code/baselines.py and its GMM head (StandardScaler + GaussianMixture, 50 components, diagonal)                10 passes
#     ms    the clean input denoised at 20 noise levels, geometric from 0.004 to 10 (--K 20 --smin 0.004 --smax 10 of the evaluation), the
#           norms ||x - D(x, sigma)|| / sigma and a GMM head (50 components, tied)                                                      20 passes
#     gepc  gepc() of code/baselines.py at two of its noise levels (the official keep_k = 2; the time does not depend on which) and a KDE head   14 passes
#     eig   eigen() of code/baselines.py with the evaluated settings (5 levels, 2 repetitions, 3 iterations, K = 3) and the sum of the eigenvalues  180 passes
#     nll   the probability-flow ODE of the likelihood (NLL; IC and TT use the same integral): 64 Heun steps on a log grid from the evaluated smin
#           to the largest noise level, Hutchinson divergence with one Rademacher probe: 128 forward passes and 128 vector-Jacobian products   128 + 128
#     ic    the compressed length of each image (PNG and JPEG 2000, lossless, PIL) on the CPU                                            (added to nll for IC)
#   The code of the likelihood (eu/experiments/nll.py) was removed in the storage clean-up of 2026-11-25: 'nll' repeats its computation (the same passes and
#   products, batch and precision).  TRD: the stored measurement of the main text (runs/sx/p/bench.json, batch 128, the model's own precision).
#   Images: ID train images (the first ones of the bank array of the model); one untimed warm-up batch; torch.cuda.synchronize() around the timed region;
#   a whole number of batches and at least 64 timed images.  Passes counted on the denoiser (images per call).  No test image; nothing is evaluated.
#   output: runs/sx/t1time/<tag>_<method>.json;  merge -> runs/sx/t1time.json
#   usage: DG_FP16=0 python code/sx_t1_time.py <gpu> <tag> cfs|dp|ms|gepc|eig|nll|ic   |   python code/sx_t1_time.py <gpu> merge
import os, sys, json, time, math, io, platform
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
gpu = sys.argv[1]; MODE = sys.argv[2]
import dgcore
from dgcore import ROOT, NPY, load_model, to_t
OD = f'{ROOT}/runs/sx/t1time'; os.makedirs(OD, exist_ok=True); log = lambda *s: print(*s, flush=True)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
BS = {'dp': 125, 'ms': 125, 'gepc': 16, 'eig': 16}; BS64 = {'dp': 16, 'ms': 32, 'gepc': 4, 'eig': 4}                  # code/e11_mk_bl_jobs.py
NLL = {'edmc10': (0.002, 12), 'l6svhn': (0.01, 25), 'dpceleba': (0.01, 16), 'in64': (0.002, 4), 'fmnist': (0.002, 25)}   # (smin, batch) of the evaluation


def env(dev):
    return dict(gpu=torch.cuda.get_device_name(dev) if dev is not None else None, torch=torch.__version__, host=platform.node(), loadavg=os.getloadavg(),
                fp16=os.environ.get('DG_FP16', '1'), cudnn_benchmark=bool(torch.backends.cudnn.benchmark))


if MODE == 'merge':
    B = json.load(open(f'{ROOT}/runs/sx/p/bench.json'))
    R = {t: {m: json.load(open(f'{OD}/{t}_{m}.json')) for m in ('cfs', 'dp', 'ms', 'gepc', 'eig', 'nll', 'ic')} for t in TAGS}
    sec = {t: {'TRD': B[t]['ours_X'] / 1000.0, 'CFS': R[t]['cfs']['diag']['sec_per_image'], 'CFS-kNN': R[t]['cfs']['knn']['sec_per_image'],
               'NLL': R[t]['nll']['nll']['sec_per_image'], 'TT': R[t]['nll']['nll']['sec_per_image'],
               'IC-png': R[t]['nll']['nll']['sec_per_image'] + R[t]['ic']['png']['sec_per_image'], 'IC-j2k': R[t]['nll']['nll']['sec_per_image'] + R[t]['ic']['j2k']['sec_per_image'],
               'MSMA*': R[t]['ms']['ms']['sec_per_image'], 'DiffPath': R[t]['dp']['dp']['sec_per_image'], 'GEPC': R[t]['gepc']['gepc']['sec_per_image'],
               'EigenScore': R[t]['eig']['eig']['sec_per_image']} for t in TAGS}
    nfe = {t: {k: R[t][m][k]['nfe_per_image'] for m, k in (('cfs', 'diag'), ('dp', 'dp'), ('ms', 'ms'), ('gepc', 'gepc'), ('eig', 'eig'), ('nll', 'nll'))} for t in TAGS}
    vjp = {t: R[t]['nll']['nll']['vjp_per_image'] for t in TAGS}
    out = dict(sec=sec, mean={k: float(np.mean([sec[t][k] for t in TAGS])) for k in sec[TAGS[0]]}, nfe=nfe, vjp=vjp, trd_bench=B, runs=R)
    json.dump(out, open(f'{ROOT}/runs/sx/t1time.json', 'w'), indent=1); log('SX_T1_TIME_MERGED', json.dumps({k: round(v, 5) for k, v in out['mean'].items()})); sys.exit(0)

tag, method = MODE, sys.argv[3]
assert tag in TAGS and method in ('cfs', 'dp', 'ms', 'gepc', 'eig', 'nll', 'ic') and os.environ.get('DG_FP16') == '0', 'DG_FP16=0 (fp32, as evaluated)'
from ct_extract_defs import SPEC
spec, bankset, cfs_bs = SPEC[tag]
bs = {'cfs': cfs_bs, 'nll': NLL[tag][1], 'ic': 16}.get(method) or (BS64 if tag == 'in64' else BS)[method]
k = max(1, math.ceil(64 / bs)); NT = k * bs
A = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); X = np.ascontiguousarray(A[:NT + bs]); Xt, Xw = X[:NT], X[NT:]
R = dict(tag=tag, method=method, batch=bs, n_images=NT, images=f'{bankset}[0:{NT + bs}] (the first {bs} for the warm-up)')

if method == 'ic':
    from PIL import Image
    def comp(a, fmt):
        a = a[..., 0] if a.ndim == 3 and a.shape[2] == 1 else a; b = io.BytesIO(); Image.fromarray(a).save(b, format=fmt); return len(b.getvalue())
    for fmt, nm in (('PNG', 'png'), ('JPEG2000', 'j2k')):
        for a in Xw: comp(a, fmt)
        t1 = time.perf_counter(); L = [comp(a, fmt) for a in Xt]; dt = time.perf_counter() - t1
        R[nm] = dict(sec_per_image=dt / NT, n_images=NT, mean_bytes=float(np.mean(L)))
    R['env'] = env(None)
else:
    dev = torch.device(f'cuda:{int(gpu)}')
    if method == 'cfs': torch.backends.cudnn.benchmark = True
    den, net = load_model(spec, dev)
    cnt = dict(n=0, v=0); _fn = den.fn
    def counted(x, s): cnt['n'] += int(x.shape[0]); return _fn(x, s)
    den.fn = counted
    def timed(fn):
        for i in range(0, len(Xw), bs): fn(Xw[i:i + bs])
        torch.cuda.synchronize(dev); cnt['n'] = cnt['v'] = 0; t1 = time.perf_counter()
        out = [fn(Xt[i:i + bs]) for i in range(0, NT, bs)]
        torch.cuda.synchronize(dev); dt = time.perf_counter() - t1
        return dict(sec_per_image=dt / NT, nfe_per_image=cnt['n'] / NT, vjp_per_image=cnt['v'] / NT, n_images=NT, batch=bs), out
    import baselines as BL
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    rs = np.random.RandomState(0)
    gmm = lambda d, cov: Pipeline([('s', StandardScaler()), ('g', GaussianMixture(50, covariance_type=cov, random_state=0, max_iter=200))]).fit(rs.randn(2000, d))   # head: fitted beforehand (not timed)
    if method == 'cfs':
        meta = json.load(open(f'{ROOT}/runs/sx/cfs_l7/s0/{tag}/meta.json')); SEL = meta['hooks']; SIG = float(np.exp(-meta['lam'] / 2)); EPS = 1e-6
        mods = dict(net.named_modules()); store = {}
        def grab(n):
            def f(m, i, o):
                if isinstance(o, (tuple, list)): o = o[0]
                if torch.is_tensor(o) and o.ndim == 4: store[n] = o
            return f
        def pool(o): o = o.float(); return torch.cat([o.mean((2, 3)), torch.sqrt(torch.clamp(o.var((2, 3), unbiased=False), min=EPS))], 1)
        Bk = torch.from_numpy(np.load(f'{ROOT}/runs/sx/cfs_l7/s0/{tag}/bank__z.npy')).double().to(dev); D1 = 2 * meta['shapes'][SEL[0]][1]; slots = [(0, D1), (D1, Bk.shape[1])]
        stat = [(Bk[:, s:e].mean(0), torch.clamp(Bk[:, s:e].var(0, unbiased=False), min=EPS)) for s, e in slots]
        mu, sd = Bk.mean(0), torch.clamp(Bk.std(0, unbiased=False), min=EPS); Bs = ((Bk - mu) / sd).float()
        gen = torch.Generator(device=dev); gen.manual_seed(17)
        @torch.no_grad()
        def head(xb, which):
            x = to_t(np.ascontiguousarray(xb), dev); hs = [mods[n].register_forward_hook(grab(n)) for n in SEL]; store.clear()
            try: den(x + SIG * torch.randn(x.shape, generator=gen, device=dev), SIG)
            finally:
                for h in hs: h.remove()
            Z = torch.cat([pool(store[n]) for n in SEL], 1).double()
            if which == 'diag': return (-torch.stack([((Z[:, s:e] - m) ** 2 / v).mean(1) for (s, e), (m, v) in zip(slots, stat)], 1).mean(1)).cpu().numpy()
            Zs = ((Z - mu) / sd).float(); return torch.cat([(-torch.cdist(Zs[i:i + 1000], Bs).topk(10, dim=1, largest=False).values.mean(1)) for i in range(0, len(Zs), 1000)]).double().cpu().numpy()
        for w in ('diag', 'knn'): R[w], o = timed(lambda xb: head(xb, w)); assert np.isfinite(np.concatenate(o)).all()
        R['hooks'] = SEL; R['n_bank'] = len(Bk)
    elif method == 'dp':
        est = gmm(6, 'diag')
        def f(xb):
            d = BL.diffpath(den, to_t(np.ascontiguousarray(xb), dev))
            return est.score_samples(torch.stack([d['e1'].sum(1), d['e2'].sum(1), d['e3'].sum(1), d['d1'].sum(1), d['d2'].sum(1), d['d3'].sum(1)], 1).numpy())
        R['dp'], o = timed(f)
    elif method == 'ms':
        SM = np.geomspace(0.004, 10, 20); est = gmm(20, 'tied')
        @torch.no_grad()
        def f(xb):
            x = to_t(np.ascontiguousarray(xb), dev)
            return est.score_samples(torch.stack([(x - den(x, float(s))).flatten(1).norm(dim=1) / float(s) for s in SM], 1).double().cpu().numpy())
        R['ms'], o = timed(f); R['sigmas'] = SM.tolist()
    elif method == 'gepc':
        BL.GEPC_SIG = BL.GEPC_SIG[:2]; gen = torch.Generator(); gen.manual_seed(1337); ref = None
        def f(xb):
            global ref
            o = BL.gepc(den, to_t(np.ascontiguousarray(xb), dev), gen); F_ = torch.cat([o['num'].flatten(1), o['den'].flatten(1)], 1)
            if ref is None: ref = torch.randn(128, F_.shape[1], dtype=torch.float64)
            return torch.logsumexp(-torch.cdist(F_, ref) ** 2 / 2, 1).numpy()                                   # KDE head against 128 fitted points
        R['gepc'], o = timed(f); R['levels'] = len(BL.GEPC_SIG)
    elif method == 'eig':
        gen = torch.Generator(); gen.manual_seed(0)
        def f(xb): return BL.eigen(den, to_t(np.ascontiguousarray(xb), dev), gen, 2, 3, 3)['lam'].sum((1, 2, 3)).numpy()
        R['eig'], o = timed(f)
    elif method == 'nll':
        smin = NLL[tag][0]; smax = min(80.0, float(getattr(den, 'sigma_max', 80.0))); SG = np.exp(np.linspace(np.log(smin), np.log(smax), 65)); gen = torch.Generator(device=dev); gen.manual_seed(0)
        def fdiv(x, s, v):
            with torch.enable_grad():
                x = x.detach().requires_grad_(True); d = den(x, float(s)); f_ = (x - d) / float(s)
                g = torch.autograd.grad((f_ * v).sum(), x)[0]
            cnt['v'] += int(x.shape[0]); return f_.detach(), (g * v).flatten(1).sum(1).detach()
        def f(xb):
            x = to_t(np.ascontiguousarray(xb), dev); v = torch.randint(0, 2, x.shape, generator=gen, device=dev).float() * 2 - 1; ld = torch.zeros(len(x), device=dev)
            for i in range(64):
                s0, s1 = SG[i], SG[i + 1]; f0, d0 = fdiv(x, s0, v); xp = x + (s1 - s0) * f0; f1, d1 = fdiv(xp, s1, v)
                x = x + (s1 - s0) * 0.5 * (f0 + f1); ld = ld + (s1 - s0) * 0.5 * (d0 + d1)
            D_ = x[0].numel(); lp = -0.5 * (x.flatten(1) ** 2).sum(1) / smax ** 2 - D_ * math.log(smax * math.sqrt(2 * math.pi)) + ld
            return (-lp / (D_ * math.log(2)) + 8).cpu().numpy()                                              # bits per dimension (images in [-1, 1] at 8 bits)
        R['nll'], o = timed(f); R['grid'] = [float(SG[0]), float(SG[-1]), 64]
        assert np.isfinite(np.concatenate(o)).all()
    R['env'] = env(dev)
R['date'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
fo = f'{OD}/{tag}_{method}.json'; json.dump(R, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
log('SX_T1_TIME_DONE', tag, method, json.dumps({k: v for k, v in R.items() if isinstance(v, dict) and 'sec_per_image' in v}))
