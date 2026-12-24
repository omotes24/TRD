# sx_y6_time.py -- PROTOCOL_Y.md Y6: seconds per image of TRD with the two transformers (and, as a declared extra, the latent U-Net of Y3), under the
#   conditions of addendum T2: ONE RTX 2080 Ti with nothing else on it, cudnn.benchmark off, three rounds of all rows, the median of the three per row;
#   timed from the preprocessed uint8 images in host memory to the scores (or descriptors) on the host; torch.cuda.synchronize() around the timed region;
#   an untimed warm-up batch.  No test image is read; nothing is evaluated.
#   uvit : fp32 (as evaluated), batch 500, CIFAR-10 train images 0-499 (timed) and 500-999 (warm-up).  Rows: full (the whole network, final layer included),
#          v2pass (stopped at U, descriptors), v1pass (stopped after block 13, descriptors), trd_v1 / trd_v2 (the pass and the score with the 50,000-image
#          bank of addendum W, seed 0, on the GPU).
#   dit  : VAE of addendum V in fp32 (batch 16) + DiT-XL/2 in fp16 autocast (batch 32), 64 ImageNet train images outside the 10,000-image bank (as addendum 3
#          of PROTOCOL_U) and 32 for the warm-up.  Rows: vae (encoding alone), full (VAE + the whole network, final layer included), v2pass (VAE + blocks 1..14),
#          v1pass (VAE + blocks 1..28), trd_v1 / trd_v2 (with the 10,000-image bank of addendum V, seed 0).
#   e512 : VAE of Y3 in fp32 (batch 2) + EDM2-XS in fp16 (batch 32); the first 96 bank images of Y3 (64 timed, 32 warm-up), centre-cropped to 512 before
#          timing.  Rows: vae, full, xpass (VAE + the pass stopped at X), trd (with Y3's bank, seed 0).
#   usage: python code/sx_y6_time.py <gpu> uvit|dit|e512|merge      -> runs/sx/y/y6/<mode>.json, y6.json
import os, sys, json, time, math, platform, subprocess, re
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, shared_noise
from sx_m_trd_score import build_bank, term
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); OD = f'{ROOT}/runs/sx/y/y6'; os.makedirs(OD, exist_ok=True); NR = 3; SIG = 0.01
gpu, MODE = sys.argv[1], sys.argv[2]; log = lambda *s: print(*s, flush=True)
if MODE == 'merge':
    R = {m: json.load(open(f'{OD}/{m}.json')) for m in ('uvit', 'dit', 'e512') if os.path.exists(f'{OD}/{m}.json')}
    T2 = json.load(open(f'{ROOT}/runs/sx/t2time.json')); out = dict(sec={m: {k: v['sec_per_image'] for k, v in r['rows'].items()} for m, r in R.items()},
                                                                       fraction={m: r['fraction'] for m, r in R.items()}, t2_reference=dict(edmc10=T2['sec']['edmc10'], u256=T2['u256']), runs=R)
    json.dump(out, open(f'{OD}/y6.json', 'w'), indent=1); log('SX_Y6_MERGED', json.dumps(out['sec']), json.dumps(out['fraction'])); sys.exit(0)
smi = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout   # before any CUDA call
phys = os.environ.get('CUDA_VISIBLE_DEVICES', gpu).split(',')[int(gpu)].strip(); mine = [l for l in smi.splitlines() if l.split(',')[0].strip() == phys]
assert mine and int(mine[0].split(',')[1]) < 100 and int(mine[0].split(',')[2]) < 5, f'GPU {phys} is not idle: {smi}'
dev = torch.device(f'cuda:{int(gpu)}')


class Stop(Exception): pass


def amp(h): return (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)


def env(): return dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, cudnn=torch.backends.cudnn.version(), host=platform.node(), loadavg=os.getloadavg(), nvidia_smi_before=smi)


def bank_score(Fb, Zb, nz):
    Fb = np.asarray(Fb, np.float32); Zb = np.asarray(Zb, np.float32)[..., :nz]; mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
    bf = build_bank(F.normalize(torch.from_numpy(Fb).to(dev), dim=-1), unit=True); bz = build_bank(torch.from_numpy((Zb - mu) / sd).to(dev)); mut, sdt = torch.from_numpy(mu).to(dev), torch.from_numpy(sd).to(dev)
    def score(f, z): return (bf[2] * term(F.normalize(f, dim=-1), bf[0], bf[1], True) + bz[2] * term((z[:, :nz] - mut) / sdt, bz[0], bz[1], False)).cpu().numpy()
    return score


def timed(fn, X, Xw, bs):
    for i in range(0, len(Xw), bs): fn(Xw[i:i + bs])
    torch.cuda.synchronize(dev); t1 = time.perf_counter(); out = [fn(X[i:i + bs]) for i in range(0, len(X), bs)]; torch.cuda.synchronize(dev)
    return (time.perf_counter() - t1) / len(X), out


if MODE == 'uvit':
    from sx_w_uvit_net import UViT
    U = json.load(open(f'{ROOT}/runs/sx/w/rule.json'))['U']; B0, B1 = 0.1, 20.0; T1 = (-B0 + math.sqrt(B0 * B0 + 2 * (B1 - B0) * math.log1p(SIG * SIG))) / (B1 - B0)
    net = UViT(img_size=32, patch_size=2, embed_dim=512, depth=12, num_heads=8, mlp_ratio=4, qkv_bias=False, mlp_time_embed=False, num_classes=-1)
    net.load_state_dict(torch.load(f'{ROOT}/runs/sx/w/ckpt/cifar10_uvit_small.pth', map_location='cpu', weights_only=True), strict=True); net = net.to(dev).eval().requires_grad_(False)
    BLK = list(net.in_blocks) + [net.mid_block] + list(net.out_blocks); store = {}; STOP = {'at': None}
    def mk(b):
        def f(m, inp, o):
            if STOP['at'] is None: return
            h = o[:, net.extras:, :].float(); B, N, C = h.shape; g = int(round(math.sqrt(N))); h = h.transpose(1, 2).reshape(B, C, g, g); store[b] = amp(h)
            if b == U: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == STOP['at']: raise Stop()
        return f
    for b in range(13): BLK[b].register_forward_hook(mk(b))
    A = np.load(f'{ROOT}/data/npy/cifar10_train.npy', mmap_mode='r'); X, Xw = np.ascontiguousarray(A[:500]), np.ascontiguousarray(A[500:1000]); bs = 500
    eps = shared_noise((3, 32, 32), 0, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + SIG * SIG)
    ldw = lambda n, g: np.load(f'{ROOT}/runs/sx/w/feat/s0/{n}_{g}.npy'); Fb = np.stack([ldw('bank-id', 'f'), ldw('bank-transp', 'f')], 1); Zb = np.stack([ldw('bank-id', 'z'), ldw('bank-transp', 'z')], 1)
    S1, S2 = bank_score(Fb, Zb, 13), bank_score(Fb, Zb, U + 1)
    @torch.no_grad()
    def go(xb, at):
        x = to_t(np.ascontiguousarray(xb), dev); STOP['at'] = at; store.clear()
        try: out = net(a * (x + SIG * eps), torch.full((len(x),), T1 * 999, device=dev, dtype=torch.float32))
        except Stop: out = None
        STOP['at'] = None; return out
    def desc(xb, at): go(xb, at); return store['f'], torch.stack([store[b] for b in range(at + 1)], 1)
    items = [('full', lambda xb: go(xb, None)), ('v2pass', lambda xb: desc(xb, U)), ('v1pass', lambda xb: desc(xb, 12)),
             ('trd_v2', lambda xb: S2(*desc(xb, U))), ('trd_v1', lambda xb: S1(*desc(xb, 12)))]
    IMG = dict(file='cifar10_train.npy', timed=[0, 500], warmup=[500, 1000])

if MODE == 'dit':
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from diffusers import AutoencoderKL, DiTTransformer2DModel, DDPMScheduler
    REPO = 'facebook/DiT-XL-2-256'; HF = f'{ROOT}/data/raw/hf'
    vae = AutoencoderKL.from_pretrained(REPO, subfolder='vae', cache_dir=HF).to(dev).eval().requires_grad_(False); sf = float(vae.config.scaling_factor)
    net = DiTTransformer2DModel.from_pretrained(REPO, subfolder='transformer', cache_dir=HF).to(dev).eval().requires_grad_(False)
    sch = DDPMScheduler.from_pretrained(REPO, subfolder='scheduler', cache_dir=HF); abar = np.asarray(sch.alphas_cumprod.double().numpy(), np.float64); sig_t = np.sqrt((1 - abar) / abar)
    t = int(np.argmin(np.abs(np.log(sig_t) - math.log(SIG)))); s = float(sig_t[t]); assert t == 0; store = {}; STOP = {'at': None}
    def mk(b):
        def f(m, inp, o):
            if STOP['at'] is None: return
            h = (o[0] if isinstance(o, (tuple, list)) else o).float(); B, N, C = h.shape; h = h.transpose(1, 2).reshape(B, C, 16, 16); store[b] = amp(h)
            if b == 13: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == STOP['at']: raise Stop()
        return f
    for b in range(28): net.transformer_blocks[b].register_forward_hook(mk(b))
    P10 = {l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train10_paths.txt') if l.strip()}; P100 = [l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train100_paths.txt') if l.strip()]
    A = np.load(f'{ROOT}/data/npy/j256_imagenet_train100.npy', mmap_mode='r'); pos = [i for i, p in enumerate(P100) if p not in P10][:96]; Xa = np.ascontiguousarray(A[np.asarray(pos)]); X, Xw = Xa[:64], Xa[64:]; bs = 32
    eps = shared_noise((4, 32, 32), 0, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + s * s)
    cat = lambda n, g: np.concatenate([np.load(f'{ROOT}/runs/sx/v/feat/s0/{n}_{g}_p{i}of2.npy') for i in range(2)])
    Fb = np.stack([cat('bank-id', 'f'), cat('bank-transp', 'f')], 1); Zb = np.stack([cat('bank-id', 'z'), cat('bank-transp', 'z')], 1); S1, S2 = bank_score(Fb, Zb, 28), bank_score(Fb, Zb, 14)
    @torch.no_grad()
    def enc(xb):
        x = to_t(np.ascontiguousarray(xb), dev); return torch.cat([vae.encode(x[i:i + 16]).latent_dist.mean.float() * sf for i in range(0, len(x), 16)])
    @torch.no_grad()
    def go(xb, at):
        z = enc(xb); m = len(z); STOP['at'] = at; store.clear(); out = None
        try:
            with torch.autocast('cuda', dtype=torch.float16):
                out = net(a * (z + SIG * eps), timestep=torch.full((m,), t, device=dev, dtype=torch.long), class_labels=torch.full((m,), 1000, device=dev, dtype=torch.long)).sample
        except Stop: pass
        STOP['at'] = None; return out
    def desc(xb, at): go(xb, at); return store['f'], torch.stack([store[b] for b in range(at + 1)], 1)
    items = [('vae', lambda xb: enc(xb)), ('full', lambda xb: go(xb, None)), ('v2pass', lambda xb: desc(xb, 13)), ('v1pass', lambda xb: desc(xb, 27)),
             ('trd_v2', lambda xb: S2(*desc(xb, 13))), ('trd_v1', lambda xb: S1(*desc(xb, 27)))]
    IMG = dict(file='j256_imagenet_train100.npy', positions=pos[:64], warmup=pos[64:])

if MODE == 'e512':
    import re as _re, dgcore, hr_data as HD
    from PIL import Image
    from diffusers import AutoencoderKL
    from ct_extract_defs import PATS
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); Y3 = f'{ROOT}/runs/sx/y/y3'; RJ = json.load(open(f'{Y3}/rule.json')); bu, bx = RJ['U'], RJ['X']
    vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse', cache_dir=f'{ROOT}/data/raw/hf').to(dev).eval().requires_grad_(False)
    RM, RSD = [5.81, 3.25, 0.12, -2.15], [4.17, 4.62, 3.71, 3.28]
    scale = torch.tensor([0.5 / v for v in RSD], device=dev).view(1, 4, 1, 1); bias = torch.tensor([-m * 0.5 / v for m, v in zip(RM, RSD)], device=dev).view(1, 4, 1, 1)
    den, net = dgcore.load_edm2_pkl(f'{ROOT}/ckpt/edm2-img512-xs-uncond-2147483-0.045.pkl', dev); mods = dict(net.named_modules()); order = RJ['blocks']; store = {}; STOP = {'on': False}
    def rd(i):
        def h(m, inp, o):
            if not STOP['on']: return
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(bx + 1): mods[order[i]].register_forward_hook(rd(i))
    paths = [l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_train10_paths.txt') if l.strip()][:96]
    def l512(p):
        with Image.open(p) as im: return HD.center_crop_arr(im.convert('RGB'), 512)
    Xa = np.stack([l512(p) for p in paths]); X, Xw = Xa[:64], Xa[64:]; bs = 32; eps = shared_noise((4, 64, 64), 0, 0, 0, dev)
    nf = 2; cat = lambda n, g: np.concatenate([np.load(f'{Y3}/feat/s0/{n}_{g}_p{i}of{nf}.npy') for i in range(nf)])
    S = bank_score(np.stack([cat('bank-id', 'f'), cat('bank-transp', 'f')], 1), np.stack([cat('bank-id', 'z'), cat('bank-transp', 'z')], 1), bx + 1)
    @torch.no_grad()
    def enc(xb):
        x = (to_t(np.ascontiguousarray(xb), dev) + 1) / 2; return torch.cat([vae.encode(x[i:i + 2]).latent_dist.mean.float() for i in range(0, len(x), 2)]) * scale + bias
    @torch.no_grad()
    def go(xb, stop):
        z = enc(xb); STOP['on'] = stop; store.clear(); out = None
        try: out = den(z + SIG * eps, SIG)
        except Stop: pass
        STOP['on'] = False; return out
    def desc(xb): go(xb, True); return store['f'], torch.stack([store[b] for b in range(bx + 1)], 1)
    items = [('vae', lambda xb: enc(xb)), ('full', lambda xb: go(xb, False)), ('xpass', desc), ('trd', lambda xb: S(*desc(xb)))]
    IMG = dict(file='j256_imagenet_train10_paths.txt (first 96, at 512)')

T = {k: [] for k, _ in items}
for r in range(NR):
    for k, fn in items: T[k].append(timed(fn, X, Xw, bs)[0])
    log('round', r, json.dumps({k: round(v[-1] * 1000, 3) for k, v in T.items()}))
rows = {k: dict(sec_per_image=float(np.median(v)), rounds=v, batch=bs, n_images=len(X)) for k, v in T.items()}; md = lambda k: rows[k]['sec_per_image']
fraction = {f'{k}_over_full': md(k) / md('full') for k in rows if k != 'full'}
R = dict(mode=MODE, rows=rows, fraction=fraction, images=IMG, env=env(), date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
fo = f'{OD}/{MODE}.json'; json.dump(R, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
log('SX_Y6_TIME_DONE', MODE, json.dumps({k: round(v['sec_per_image'] * 1000, 3) for k, v in rows.items()}), json.dumps({k: round(v, 3) for k, v in fraction.items()}))
