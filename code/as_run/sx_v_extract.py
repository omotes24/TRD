# sx_v_extract.py -- PROTOCOL_V.md: DiT-XL/2 features for TRD on the E1 rows of PROTOCOL_U and the 10,000-image bank of addendum G.
#   stage lat  : latents = 0.18215 x VAE posterior mean (fp32; pixels in [-1, 1]; the view applied to the pixels BEFORE encoding), seed-free
#                -> runs/sx/v/lat/<row>_p<i>of<n>.npy  float32 [m, 4, 32, 32]
#   stage feat : latents + sigma_1 * eps (shared noise image of the seed, 4x32x32, never transformed); DiT-XL/2, null class 1000, t = 0,
#                fp16 autocast; the 28 block outputs (tokens -> [C, 16, 16]): amplitude per block; f = [channel mean, channel std] of
#                block U (index 13); the pass stops after the last block (the final layer is not run)
#                -> runs/sx/v/feat/s<seed>/<row>_{f,z}_p<i>of<n>.npy  (f float16 [m, 2304], z float32 [m, 28])
#   stage check: the first 16 bank images (upright, transposed) encoded and passed twice must agree (seed 0) -> runs/sx/v/check.json
#   rows: bank-id, bank-transp, then the eight e1 rows of runs/sx/u/sets_u.json
#   usage: python code/sx_v_extract.py <gpu> <stage> <seed> <i>/<n>
import os, sys, json, time, math
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); HF = f'{ROOT}/data/raw/hf'; V = f'{ROOT}/runs/sx/v'; REPO = 'facebook/DiT-XL-2-256'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); stage = sys.argv[2]; seed = int(sys.argv[3]); i0, n0 = [int(v) for v in sys.argv[4].split('/')]
SIG = 0.01; U_IDX = 13; NB = 28; GRID = 16; log = lambda *s: print(*s, flush=True); t0 = time.time()


def rows():
    arr = 'data/npy/j256_imagenet_train10.npy'; n = len(np.load(f'{ROOT}/{arr}', mmap_mode='r')); bidx, small = bank_indices(n); ids = bidx[small]
    assert len(ids) == 10000
    return [['bank-id', arr, ids.tolist(), 'none'], ['bank-transp', arr, ids.tolist(), 'transp']] + json.load(open(f'{ROOT}/runs/sx/u/sets_u.json'))['stages']['e1']


def load_vae():
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(REPO, subfolder='vae', cache_dir=HF).to(dev).eval().requires_grad_(False)
    return vae, float(vae.config.scaling_factor)


@torch.no_grad()
def encode(vae, sf, xs, idx, view, bs=16):
    out = np.empty((len(idx), 4, 32, 32), np.float32)
    for i in range(0, len(idx), bs):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev)
        if view not in ('none', 'id'): x = TF[view][0](x)
        h = vae.encode(x).latent_dist.mean.float() * sf
        assert torch.isfinite(h).all(), 'non-finite latent'
        out[i:i + len(x)] = h.cpu().numpy()
        if i % (bs * 500) == 0 and len(idx) > 4000: log('    enc', i, len(idx), f'{time.time() - t0:.0f}s')
    return out


class Stop(Exception): pass


def load_dit():
    from diffusers import DiTTransformer2DModel, DDPMScheduler
    net = DiTTransformer2DModel.from_pretrained(REPO, subfolder='transformer', cache_dir=HF).to(dev).eval().requires_grad_(False)
    sch = DDPMScheduler.from_pretrained(REPO, subfolder='scheduler', cache_dir=HF)
    abar = np.asarray(sch.alphas_cumprod.double().numpy(), np.float64); sig_t = np.sqrt((1 - abar) / abar)
    t = int(np.argmin(np.abs(np.log(sig_t) - math.log(SIG)))); s = float(sig_t[t]); store = {}
    assert len(net.transformer_blocks) == NB and int(net.config.sample_size) // int(net.config.patch_size) == GRID

    def mk(b):
        def f(m, inp, o):
            h = (o[0] if isinstance(o, (tuple, list)) else o).float(); B, N, C = h.shape; h = h.transpose(1, 2).reshape(B, C, GRID, GRID)
            store[b] = (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if b == U_IDX: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == NB - 1: raise Stop()
        return f
    for b in range(NB): net.transformer_blocks[b].register_forward_hook(mk(b))
    return net, t, s, store


@torch.no_grad()
def feats(net, t, s, store, lat, bs=32):
    eps = shared_noise((4, 32, 32), seed, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + s * s)
    Fo = Zo = None
    for i in range(0, len(lat), bs):
        z = torch.from_numpy(np.ascontiguousarray(lat[i:i + bs])).to(dev); m = len(z); store.clear()
        tt = torch.full((m,), t, device=dev, dtype=torch.long); lab = torch.full((m,), 1000, device=dev, dtype=torch.long)
        try:
            with torch.autocast('cuda', dtype=torch.float16):
                net(a * (z + SIG * eps), timestep=tt, class_labels=lab)
        except Stop: pass
        assert len(store) == NB + 1, len(store)
        f = store['f']; zz = torch.stack([store[b] for b in range(NB)], 1); assert torch.isfinite(f).all() and torch.isfinite(zz).all()
        if Fo is None: Fo = np.empty((len(lat), f.shape[1]), np.float16); Zo = np.empty((len(lat), NB), np.float32)
        Fo[i:i + m] = f.half().cpu().numpy(); Zo[i:i + m] = zz.cpu().numpy()
        if i % (bs * 250) == 0 and len(lat) > 4000: log('    feat', i, len(lat), f'{time.time() - t0:.0f}s')
    return Fo, Zo


def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


if stage == 'check':
    R = rows(); xs = np.load(f'{ROOT}/{R[0][1]}', mmap_mode='r'); ids = np.asarray(R[0][2], np.int64)[:16]
    vae, sf = load_vae(); L = {v: [encode(vae, sf, xs, ids, v) for _ in range(2)] for v in ('none', 'transp')}; del vae; torch.cuda.empty_cache()
    net, t, s, store = load_dit(); out = dict(t=t, sigma_t=s)
    for v in ('none', 'transp'):
        (F1, Z1), (F2, Z2) = feats(net, t, s, store, L[v][0]), feats(net, t, s, store, L[v][1])
        out[v] = dict(lat=float(np.abs(L[v][0] - L[v][1]).max()), f=float(np.abs(F1.astype(np.float32) - F2.astype(np.float32)).max()),
                      z=float(np.abs(Z1 - Z2).max()), z_mean=[float(x) for x in Z1.mean(0)])
    out['transp_vs_id_f'] = float(np.abs(feats(net, t, s, store, L['none'][0])[0].astype(np.float32) - feats(net, t, s, store, L['transp'][0])[0].astype(np.float32)).max())
    ok = t == 0 and all(out[v]['f'] < 0.05 and out[v]['z'] < 0.01 for v in ('none', 'transp'))
    os.makedirs(V, exist_ok=True); json.dump(dict(out, ok=ok, seed=seed), open(f'{V}/check.json', 'w'), indent=1)
    log('SX_V_CHECK', json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != 'z_mean'}) for k, v in out.items()}), 'OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)

if stage == 'lat':
    LD = f'{V}/lat'; os.makedirs(LD, exist_ok=True); vae, sf = load_vae()
    for name, data, idx, view in rows():
        fo = f'{LD}/{name}_p{i0}of{n0}.npy'
        if os.path.exists(fo): log('  exists', name); continue
        xs = np.load(f'{ROOT}/{data}', mmap_mode='r'); idx = np.arange(len(xs)) if idx == 'all' else np.asarray(idx, np.int64); part = np.array_split(idx, n0)[i0]
        save(fo, encode(vae, sf, xs, part, view)); log('  lat', name, len(part), f'{time.time() - t0:.0f}s')
    log('SX_V_LAT_DONE', sys.argv[4], f'{time.time() - t0:.0f}s')

if stage == 'feat':
    OD = f'{V}/feat/s{seed}'; os.makedirs(OD, exist_ok=True); net, t, s, store = load_dit(); assert t == 0
    for name, *_ in rows():
        fo, zo = f'{OD}/{name}_f_p{i0}of{n0}.npy', f'{OD}/{name}_z_p{i0}of{n0}.npy'
        if os.path.exists(fo) and os.path.exists(zo): log('  exists', name); continue
        lat = np.load(f'{V}/lat/{name}_p{i0}of{n0}.npy', mmap_mode='r'); Fo, Zo = feats(net, t, s, store, lat)
        save(fo, Fo); save(zo, Zo); log('  feat', name, len(lat), f'{time.time() - t0:.0f}s')
    json.dump(dict(seed=seed, part=sys.argv[4], sigma_1=SIG, t=t, sigma_t=s, U=U_IDX, n_blocks=NB, rows=[r[0] for r in rows()]),
              open(f'{OD}/meta_p{i0}of{n0}.json', 'w'), indent=1)
    log('SX_V_FEAT_DONE', seed, sys.argv[4], f'{time.time() - t0:.0f}s')
