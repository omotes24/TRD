# sx_y5.py -- PROTOCOL_Y.md Y5: covariate shift.  The frozen TRD of PROTOCOL_U (ADM), addendum V (DiT V1, V2) and Y2 (DiT, exit of rule D) on images of the
#   ID classes under a shift: ImageNet-C (OpenOOD list, 10,000), its clean control (the same val files through ImageNet-C's own preprocessing without the
#   corruption: torchvision Resize(256), CenterCrop(224), JPEG quality 85), ImageNet-R and ImageNet-V2 (first 5,000 of RandomState(3) of the OpenOOD lists);
#   all through center_crop_arr(256).  CIFAR-10-C (if downloaded): EDM CIFAR-10 of the paper and U-ViT V1 / V2.
#   stages:  data                 the 256x256 arrays (CPU) -> runs/sx/y/y5/data/c256_<set>.npy, _paths.txt, _meta.json
#            adm <seed> <i>/<n>   the ADM pass of code/sx_u_extract.py (fp16, batch 8, U = output_blocks.2, X = output_blocks.7) on the shifted rows
#            dit_lat <i>/<n>      DiT latents (VAE of addendum V, fp32); dit <seed> <i>/<n>: f at block 14 and z of the 28 blocks
#            c10c_data            2,000 CIFAR-10-C images (15 standard corruptions x 5 severities x 10,000 images; first 2,000 of RandomState(3))
#            c10c <seed>          EDM CIFAR-10 (descriptor pass of code/sx_t_extract.py, U and X of the paper) and U-ViT (f at U, z of 13 blocks)
#            eval                 ONCE -> runs/sx/y/y5/y5.json
#   usage: python code/sx_y5.py <gpu> <stage> [<args>]
import os, sys, re, json, time, math, io
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import bank_indices
from sx_y_lib import auc, fpr95, banks, score_all, reading
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); NPY = f'{ROOT}/data/npy'; Y = f'{ROOT}/runs/sx/y/y5'; os.makedirs(Y, exist_ok=True); DS = os.path.expanduser('~/datasets')
dev = torch.device(f'cuda:{int(sys.argv[1])}'); stage = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time(); SEEDS = [0, 1, 2]
CS = ['in_c', 'in_c_clean', 'in_r', 'in_v2']; E1 = ['ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; NEAR, FAR = E1[:2], E1[2:]
C15 = ['brightness', 'contrast', 'defocus_blur', 'elastic_transform', 'fog', 'frost', 'gaussian_noise', 'glass_blur', 'impulse_noise', 'jpeg_compression',
       'motion_blur', 'pixelate', 'shot_noise', 'snow', 'zoom_blur']


class Stop(Exception): pass


def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


def amp(h): return (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)


def clean_224(p):
    """ImageNet-C's preprocessing of the clean val image (make_imagenet_c.py: Resize(256), CenterCrop(224); saved as JPEG quality 85) -> center_crop_arr(256)"""
    from PIL import Image
    import torchvision.transforms as trn, hr_data as HD
    with Image.open(p) as im: a = trn.CenterCrop(224)(trn.Resize(256)(im.convert('RGB')))
    b = io.BytesIO(); a.save(b, format='JPEG', quality=85, optimize=True); b.seek(0)
    with Image.open(b) as im: return HD.center_crop_arr(im.convert('RGB'), 256)


def load256(p):
    import hr_data as HD
    from PIL import Image
    with Image.open(p) as im: return HD.center_crop_arr(im.convert('RGB'), 256), min(im.size)


if stage == 'data':
    from multiprocessing import Pool
    IL = f'{DS}/openood_official/images_largescale'; LST = f'{DS}/dg_data/openood/benchmark_imglist/imagenet'; OD = f'{Y}/data'; os.makedirs(OD, exist_ok=True)
    lines = lambda n: [l.split()[0] for l in open(f'{LST}/{n}.txt') if l.strip()]
    C = lines('test_imagenet_c'); R = lines('test_imagenet_r'); V2 = lines('test_imagenet_v2')
    sr = np.sort(np.random.RandomState(3).permutation(len(R))[:5000]); sv = np.sort(np.random.RandomState(3).permutation(len(V2))[:5000])
    P = {'in_c': [f'{IL}/{l}' for l in C], 'in_r': [f'{DS}/extra_ood/imagenet-r/{R[i][len("imagenet_r/"):]}' for i in sr],
         'in_v2': [f'{DS}/extra_ood/imagenetv2-matched-frequency-format-val/{V2[i][len("imagenet_v2/"):]}' for i in sv]}
    P['in_c_clean'] = [f'{IL}/imagenet_1k/val/{os.path.basename(l)}' for l in C]
    META = {'in_c': dict(corruption=[l.split('/')[1] for l in C], severity=[int(l.split('/')[2]) for l in C])}
    for k in CS:
        if os.path.exists(f'{OD}/c256_{k}.npy'): continue
        with Pool(8) as pool:
            if k == 'in_c_clean': A = np.stack(list(pool.imap(clean_224, P[k], chunksize=16))); sh = [224] * len(A)
            else: out = list(pool.imap(load256, P[k], chunksize=16)); A = np.stack([a for a, _ in out]); sh = [s for _, s in out]
        save(f'{OD}/c256_{k}.npy', A); open(f'{OD}/c256_{k}_paths.txt', 'w').write('\n'.join(P[k]) + '\n')
        json.dump(dict(META.get(k, {}), shorter=sh), open(f'{OD}/c256_{k}_meta.json', 'w')); log('  data', k, A.shape, f'{time.time() - t0:.0f}s')
    log('SX_Y5_DATA_DONE', {k: len(v) for k, v in P.items()})

PARTS = lambda arr, i0, n0: np.array_split(np.arange(len(arr)), n0)[i0]

if stage == 'adm':
    import admwrap
    seed = int(sys.argv[3]); i0, n0 = [int(v) for v in sys.argv[4].split('/')]; OD = f'{Y}/adm/s{seed}'; os.makedirs(OD, exist_ok=True)
    G = f'{ROOT}/runs/sx/g/feat/s{seed}/adm256c'; MG = json.load(open(f'{G}/meta.json')); BL = json.load(open(f'{ROOT}/runs/tc3/feat/s0/adm256c/meta.json'))['blocks']
    bu, bx = MG['i_upright'], MG['i_exit']; assert (bu, bx) == (21, 26); C = MG['C']
    admwrap.CKPT = f'{ROOT}/ckpt/256x256_diffusion_uncond.pt'; den, net = admwrap.load_adm(dev, fp16=True); mods = dict(net.named_modules()); store = {}
    def mk(i):
        def f(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return f
    for i in range(bx + 1): mods[BL[i]].register_forward_hook(mk(i))
    for k in CS:
        fo, zo = f'{OD}/{k}_f_p{i0}of{n0}.npy', f'{OD}/{k}_z_p{i0}of{n0}.npy'
        if os.path.exists(fo) and os.path.exists(zo): continue
        xs = np.load(f'{Y}/data/c256_{k}.npy', mmap_mode='r'); part = PARTS(xs, i0, n0); Fo = np.empty((len(part), 2 * C), np.float16); Zo = np.empty((len(part), bx + 1), np.float32)
        for i in range(0, len(part), 8):
            x = to_t(np.ascontiguousarray(xs[part[i:i + 8]]), dev); eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
            try:
                with torch.no_grad(): den(x + 0.01 * eps, 0.01)
            except Stop: pass
            assert len(store) == bx + 2; Fo[i:i + len(x)] = store['f'].half().cpu().numpy(); Zo[i:i + len(x)] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
        save(fo, Fo); save(zo, Zo); log('  adm', k, len(part), f'{time.time() - t0:.0f}s')
    log('SX_Y5_ADM_DONE', seed, sys.argv[4], f'{time.time() - t0:.0f}s')

REPO = 'facebook/DiT-XL-2-256'; HF = f'{ROOT}/data/raw/hf'; os.environ.setdefault('HF_HUB_OFFLINE', '1')

if stage == 'dit_lat':
    from diffusers import AutoencoderKL
    i0, n0 = [int(v) for v in sys.argv[3].split('/')]; OD = f'{Y}/dit/lat'; os.makedirs(OD, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(REPO, subfolder='vae', cache_dir=HF).to(dev).eval().requires_grad_(False); sf = float(vae.config.scaling_factor)
    for k in CS:
        fo = f'{OD}/{k}_p{i0}of{n0}.npy'
        if os.path.exists(fo): continue
        xs = np.load(f'{Y}/data/c256_{k}.npy', mmap_mode='r'); part = PARTS(xs, i0, n0); out = np.empty((len(part), 4, 32, 32), np.float32)
        with torch.no_grad():
            for i in range(0, len(part), 16):
                h = vae.encode(to_t(np.ascontiguousarray(xs[part[i:i + 16]]), dev)).latent_dist.mean.float() * sf; assert torch.isfinite(h).all(); out[i:i + len(h)] = h.cpu().numpy()
        save(fo, out); log('  lat', k, len(part), f'{time.time() - t0:.0f}s')
    log('SX_Y5_DIT_LAT_DONE', sys.argv[3], f'{time.time() - t0:.0f}s')

if stage == 'dit':
    from diffusers import DiTTransformer2DModel, DDPMScheduler
    seed = int(sys.argv[3]); i0, n0 = [int(v) for v in sys.argv[4].split('/')]; OD = f'{Y}/dit/feat/s{seed}'; os.makedirs(OD, exist_ok=True)
    net = DiTTransformer2DModel.from_pretrained(REPO, subfolder='transformer', cache_dir=HF).to(dev).eval().requires_grad_(False)
    sch = DDPMScheduler.from_pretrained(REPO, subfolder='scheduler', cache_dir=HF); abar = np.asarray(sch.alphas_cumprod.double().numpy(), np.float64); sig_t = np.sqrt((1 - abar) / abar)
    t = int(np.argmin(np.abs(np.log(sig_t) - math.log(0.01)))); s = float(sig_t[t]); assert t == 0; store = {}; NB = 28
    def mk(b):
        def f(m, inp, o):
            h = (o[0] if isinstance(o, (tuple, list)) else o).float(); B, N, C = h.shape; h = h.transpose(1, 2).reshape(B, C, 16, 16); store[b] = amp(h)
            if b == 13: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == NB - 1: raise Stop()
        return f
    for b in range(NB): net.transformer_blocks[b].register_forward_hook(mk(b))
    eps = shared_noise((4, 32, 32), seed, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + s * s)
    for k in CS:
        fo, zo = f'{OD}/{k}_f_p{i0}of{n0}.npy', f'{OD}/{k}_z_p{i0}of{n0}.npy'
        if os.path.exists(fo) and os.path.exists(zo): continue
        L = np.load(f'{Y}/dit/lat/{k}_p{i0}of{n0}.npy'); Fo = np.empty((len(L), 2304), np.float16); Zo = np.empty((len(L), NB), np.float32)
        for i in range(0, len(L), 32):
            z = torch.from_numpy(np.ascontiguousarray(L[i:i + 32])).to(dev); m = len(z); store.clear()
            try:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                    net(a * (z + 0.01 * eps), timestep=torch.full((m,), t, device=dev, dtype=torch.long), class_labels=torch.full((m,), 1000, device=dev, dtype=torch.long))
            except Stop: pass
            assert len(store) == NB + 1; Fo[i:i + m] = store['f'].half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[b] for b in range(NB)], 1).cpu().numpy()
        save(fo, Fo); save(zo, Zo); log('  dit', k, len(L), f'{time.time() - t0:.0f}s')
    log('SX_Y5_DIT_DONE', seed, sys.argv[4], f'{time.time() - t0:.0f}s')

if stage == 'c10c_data':
    D = f'{ROOT}/runs/sx/y/dl/CIFAR-10-C'; trip = [(c, sv, i) for c in C15 for sv in range(1, 6) for i in range(10000)]
    sel = np.sort(np.random.RandomState(3).permutation(len(trip))[:2000]); A = np.empty((2000, 32, 32, 3), np.uint8); arr = {}
    for j, q in enumerate(sel):
        c, sv, i = trip[q]
        if c not in arr: arr[c] = np.load(f'{D}/{c}.npy', mmap_mode='r'); assert arr[c].shape == (50000, 32, 32, 3)
        A[j] = arr[c][(sv - 1) * 10000 + i]
    os.makedirs(f'{Y}/data', exist_ok=True); save(f'{Y}/data/c32_c10c.npy', A)
    json.dump(dict(corruption=[trip[q][0] for q in sel], severity=[trip[q][1] for q in sel], index=[trip[q][2] for q in sel]), open(f'{Y}/data/c32_c10c_meta.json', 'w'))
    log('SX_Y5_C10C_DATA_DONE', A.shape)

if stage == 'c10c':
    import dgcore
    seed = int(sys.argv[3]); xs = np.load(f'{Y}/data/c32_c10c.npy')
    from ct_extract_defs import SPEC, PATS
    den, net = dgcore.load_model(SPEC['edmc10'][0], dev); mods = dict(net.named_modules()); MC = json.load(open(f'{ROOT}/runs/sx/nt/feat/s{seed}/edmc10/ap/meta.json'))
    order = []; hs = []
    def disc(name):
        def h(m, i, o):
            o = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(o) and o.ndim == 4 and name not in order: order.append(name)
        return h
    for n in mods:
        if any(re.search(p, n) for p in PATS): hs.append(mods[n].register_forward_hook(disc(n)))
    with torch.no_grad(): den(to_t(np.ascontiguousarray(xs[:2]), dev), 0.2)
    for h in hs: h.remove()
    bu, bx = MC['i_upright'], MC['i_exit']; assert order[bu] == MC['upright'] and order[bx] == MC['exit']; store = {}
    def rd(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(bx + 1): mods[order[i]].register_forward_hook(rd(i))
    OD = f'{Y}/edmc10/s{seed}'; os.makedirs(OD, exist_ok=True); Fo = np.empty((len(xs), 2 * json.load(open(f'{ROOT}/runs/sx/q/gx/edmc10/meta.json'))['C']), np.float16); Zo = np.empty((len(xs), bx + 1), np.float32)
    for i in range(0, len(xs), 250):
        x = to_t(np.ascontiguousarray(xs[i:i + 250]), dev); eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
        try:
            with torch.no_grad(): den(x + 0.01 * eps, 0.01)
        except Stop: pass
        Fo[i:i + len(x)] = store['f'].half().cpu().numpy(); Zo[i:i + len(x)] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
    save(f'{OD}/c10c_f.npy', Fo); save(f'{OD}/c10c_z.npy', Zo); del den, net; torch.cuda.empty_cache()
    from sx_w_uvit_net import UViT
    U = json.load(open(f'{ROOT}/runs/sx/w/rule.json'))['U']; SIG = 0.01; B0, B1 = 0.1, 20.0
    T1 = (-B0 + math.sqrt(B0 * B0 + 2 * (B1 - B0) * math.log1p(SIG * SIG))) / (B1 - B0)
    uv = UViT(img_size=32, patch_size=2, embed_dim=512, depth=12, num_heads=8, mlp_ratio=4, qkv_bias=False, mlp_time_embed=False, num_classes=-1)
    uv.load_state_dict(torch.load(f'{ROOT}/runs/sx/w/ckpt/cifar10_uvit_small.pth', map_location='cpu', weights_only=True), strict=True); uv = uv.to(dev).eval().requires_grad_(False)
    BLK = list(uv.in_blocks) + [uv.mid_block] + list(uv.out_blocks); store = {}
    def mku(b):
        def f(m, inp, o):
            h = o[:, uv.extras:, :].float(); B, N, C = h.shape; g = int(round(math.sqrt(N))); h = h.transpose(1, 2).reshape(B, C, g, g); store[b] = amp(h)
            if b == U: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == len(BLK) - 1: raise Stop()
        return f
    for b in range(len(BLK)): BLK[b].register_forward_hook(mku(b))
    OD = f'{Y}/uvit/s{seed}'; os.makedirs(OD, exist_ok=True); Fo = np.empty((len(xs), 1024), np.float16); Zo = np.empty((len(xs), 13), np.float32); a = 1.0 / math.sqrt(1.0 + SIG * SIG)
    for i in range(0, len(xs), 250):
        x = to_t(np.ascontiguousarray(xs[i:i + 250]), dev); eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
        try:
            with torch.no_grad(): uv(a * (x + SIG * eps), torch.full((len(x),), T1 * 999, device=dev, dtype=torch.float32))
        except Stop: pass
        Fo[i:i + len(x)] = store['f'].half().cpu().numpy(); Zo[i:i + len(x)] = torch.stack([store[b] for b in range(13)], 1).cpu().numpy()
    save(f'{OD}/c10c_f.npy', Fo); save(f'{OD}/c10c_z.npy', Zo); log('SX_Y5_C10C_DONE', seed, f'{time.time() - t0:.0f}s')

if stage in ('eval', 'eval_c10'):
    FOUT = f'{Y}/y5.json' if stage == 'eval' else f'{Y}/y5_c10.json'; assert not os.path.exists(FOUT), 'this evaluation of Y5 ran already'
    open(FOUT.replace('.json', '.started'), 'x').write(time.strftime('%FT%TZ', time.gmtime()))
    from sx_y_lib import delong_paired
    cat = lambda D, n, g, k: np.concatenate([np.load(f'{D}/{n}_{g}_p{i}of{k}.npy') for i in range(k)])
    MI = {k: json.load(open(f'{Y}/data/c256_{k}_meta.json')) for k in CS}; sev = np.asarray(MI['in_c']['severity']); cor = np.asarray(MI['in_c']['corruption'])
    def measures(SC, idk, ood, cs, near_far):
        """SC[seed][set][var]; AUROC of the ID set against each shifted set (TRD, no unit, DeLong of the gain), the clean control, severities,
        corruptions and the full-spectrum rows (ID together with the shifted sets against the OOD sets)"""
        O = {}
        for k in cs:
            r = {}
            for v_ in ('trd', 'nounit'): r[v_] = float(np.mean([auc(SC[s][idk][v_], SC[s][k][v_]) for s in SEEDS]))
            r['gain'], r['ci'] = delong_paired({s: (SC[s][idk]['trd'], SC[s][k]['trd'], SC[s][idk]['nounit'], SC[s][k]['nounit']) for s in SEEDS}); r['reading'] = reading(r['ci']); O[k] = r
        if 'in_c' in cs and 'in_c_clean' in cs:
            r = {v_: float(np.mean([auc(SC[s]['in_c_clean'][v_], SC[s]['in_c'][v_]) for s in SEEDS])) for v_ in ('trd', 'nounit')}
            r['gain'], r['ci'] = delong_paired({s: (SC[s]['in_c_clean']['trd'], SC[s]['in_c']['trd'], SC[s]['in_c_clean']['nounit'], SC[s]['in_c']['nounit']) for s in SEEDS})
            O['in_c vs clean'] = r
            O['in_c by severity'] = {int(q): {v_: [float(np.mean([auc(SC[s][idk][v_], SC[s]['in_c'][v_][sev == q]) for s in SEEDS])),
                                                   float(np.mean([auc(SC[s]['in_c_clean'][v_][sev == q], SC[s]['in_c'][v_][sev == q]) for s in SEEDS]))] for v_ in ('trd', 'nounit')} for q in range(1, 6)}
            O['in_c by corruption'] = {c: {v_: float(np.mean([auc(SC[s][idk][v_], SC[s]['in_c'][v_][cor == c]) for s in SEEDS])) for v_ in ('trd', 'nounit')} for c in C15}
        if 'c10c' in cs:
            sv = np.asarray(json.load(open(f'{Y}/data/c32_c10c_meta.json'))['severity'])
            O['c10c by severity'] = {int(q): {v_: float(np.mean([auc(SC[s][idk][v_], SC[s]['c10c'][v_][sv == q]) for s in SEEDS])) for v_ in ('trd', 'nounit')} for q in range(1, 6)}
        sh = [k for k in cs if k != 'in_c_clean']; FS = {}
        for v_ in ('trd', 'nounit'):
            per = {o: float(np.mean([auc(np.concatenate([SC[s][idk][v_]] + [SC[s][k][v_] for k in sh]), SC[s][o][v_]) for s in SEEDS])) for o in ood}
            std = {o: float(np.mean([auc(SC[s][idk][v_], SC[s][o][v_]) for s in SEEDS])) for o in ood}
            FS[v_] = dict(fsood=per, std=std, **{f'fsood_{nm}': float(np.mean([per[o] for o in L])) for nm, L in near_far.items()}, **{f'std_{nm}': float(np.mean([std[o] for o in L])) for nm, L in near_far.items()})
        O['full_spectrum'] = FS; return O
    RES = {}
if stage == 'eval':
    # ---- ImageNet 256: ADM (stored E1 scores for ID and OOD; the shifted rows scored with the same bank; checked on 512 ID images)
    SC = {}
    for s in SEEDS:
        Gd = f'{ROOT}/runs/sx/g/feat/s{s}/adm256c'; Fb = np.concatenate([np.load(f'{Gd}/bank_f_p{i}of4.npy') for i in range(4)])[:, [0, 6]]
        Zb = np.concatenate([np.load(f'{Gd}/bank_z_p{i}of4.npy') for i in range(4)])[:, [0, 6]]; bf, bz, mu, sd = banks(Fb, Zb, dev); E = np.load(f'{ROOT}/runs/sx/u/scores_e1_s{s}.npz')
        SC[s] = {k: {v_: E[f'{k}|{v_}'] for v_ in ('trd', 'nounit')} for k in ['imagenet'] + E1}
        q = score_all(np.load(f'{ROOT}/runs/sx/u/feat/s{s}/u-id_f_p0of4.npy')[:512], np.load(f'{ROOT}/runs/sx/u/feat/s{s}/u-id_z_p0of4.npy')[:512], bf, bz, mu, sd, dev)
        assert np.abs(q['trd'] - SC[s]['imagenet']['trd'][:512]).max() < 1e-3 * max(1, np.abs(q['trd']).max()), 'stored ADM scores differ'
        for k in CS: SC[s][k] = score_all(cat(f'{Y}/adm/s{s}', k, 'f', 2), cat(f'{Y}/adm/s{s}', k, 'z', 2), bf, bz, mu, sd, dev)
        del bf, bz; torch.cuda.empty_cache()
    RES['ADM'] = measures(SC, 'imagenet', E1, CS, {'near': NEAR, 'far': FAR}); log('ADM done', f'{time.time() - t0:.0f}s')
    # ---- DiT: V1, V2 and the exit of rule D (Y2), all rows scored from the stored descriptors
    EX = {'V1': 28, 'V2': 14}
    if os.path.exists(f'{ROOT}/runs/sx/y/y2/rule_dit.json'): EX['D'] = json.load(open(f'{ROOT}/runs/sx/y/y2/rule_dit.json'))['X_D'] + 1
    V = f'{ROOT}/runs/sx/v/feat'; ROWV = {'imagenet': 'u-id', **{k: f'u-ood-{k}' for k in E1}}
    for vn, nz in EX.items():
        SC = {}
        for s in SEEDS:
            Fb = np.stack([cat(f'{V}/s{s}', 'bank-id', 'f', 2), cat(f'{V}/s{s}', 'bank-transp', 'f', 2)], 1); Zb = np.stack([cat(f'{V}/s{s}', 'bank-id', 'z', 2), cat(f'{V}/s{s}', 'bank-transp', 'z', 2)], 1)[..., :nz]
            bf, bz, mu, sd = banks(Fb, Zb, dev); SC[s] = {}
            for k, rn in ROWV.items(): q = score_all(cat(f'{V}/s{s}', rn, 'f', 2), cat(f'{V}/s{s}', rn, 'z', 2)[:, :nz], bf, bz, mu, sd, dev, check=(k == 'imagenet')); SC[s][k] = {v_: q[v_] for v_ in ('trd', 'nounit')}
            for k in CS: q = score_all(cat(f'{Y}/dit/feat/s{s}', k, 'f', 2), cat(f'{Y}/dit/feat/s{s}', k, 'z', 2)[:, :nz], bf, bz, mu, sd, dev); SC[s][k] = {v_: q[v_] for v_ in ('trd', 'nounit')}
            del bf, bz; torch.cuda.empty_cache()
        if vn != 'D':
            ref = np.load(f'{ROOT}/runs/sx/v/scores_e1_{vn}_s0.npz'); assert np.abs(ref['imagenet|trd'] - SC[0]['imagenet']['trd']).max() < 1e-3 * max(1, np.abs(ref['imagenet|trd']).max())
        RES[f'DiT-{vn}'] = measures(SC, 'imagenet', E1, CS, {'near': NEAR, 'far': FAR}); RES[f'DiT-{vn}']['n_blocks_z'] = nz; log('DiT', vn, 'done', f'{time.time() - t0:.0f}s')
if stage == 'eval_c10':
    # ---- CIFAR-10-C (if downloaded)
    if all(os.path.exists(f'{Y}/edmc10/s{s}/c10c_f.npy') and os.path.exists(f'{Y}/uvit/s{s}/c10c_f.npy') for s in SEEDS):
        R = f'{ROOT}/runs'; NAT = ['cifar100_test', 'svhn_test', 'celeba_test', 'textures', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val']; SC = {}
        for s in SEEDS:
            CA = f'{R}/sx/nt/feat/s{s}/edmc10'; Fb = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32); Zb = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]]
            bf, bz, mu, sd = banks(Fb, Zb, dev); FD = f'{R}/sx/t/feat/s{s}/edmc10'
            SC[s] = {n: score_all(np.load(f'{FD}/tv/testd-{n}.npy')[:, 0], np.load(f'{FD}/ap/testd-{n}.npy'), bf, bz, mu, sd, dev) for n in ['cifar10_test'] + NAT}
            SC[s]['c10c'] = score_all(np.load(f'{Y}/edmc10/s{s}/c10c_f.npy'), np.load(f'{Y}/edmc10/s{s}/c10c_z.npy'), bf, bz, mu, sd, dev); del bf, bz; torch.cuda.empty_cache()
        RES['EDM-CIFAR10'] = measures(SC, 'cifar10_test', NAT, ['c10c'], {'natural': NAT})
        W = f'{R}/sx/w/feat'; UW = json.load(open(f'{R}/sx/w/rule.json'))['U']; ldw = lambda s, n, g: np.load(f'{W}/s{s}/{n}_{g}.npy')
        for vn, nz in (('V1', 13), ('V2', UW + 1)):
            SC = {}
            for s in SEEDS:
                bf, bz, mu, sd = banks(np.stack([ldw(s, 'bank-id', 'f'), ldw(s, 'bank-transp', 'f')], 1), np.stack([ldw(s, 'bank-id', 'z'), ldw(s, 'bank-transp', 'z')], 1)[..., :nz], dev)
                SC[s] = {n: score_all(ldw(s, f'testd-{n}', 'f'), ldw(s, f'testd-{n}', 'z')[:, :nz], bf, bz, mu, sd, dev) for n in ['cifar10_test'] + NAT}
                SC[s]['c10c'] = score_all(np.load(f'{Y}/uvit/s{s}/c10c_f.npy'), np.load(f'{Y}/uvit/s{s}/c10c_z.npy')[:, :nz], bf, bz, mu, sd, dev); del bf, bz; torch.cuda.empty_cache()
            RES[f'UViT-{vn}'] = measures(SC, 'cifar10_test', NAT, ['c10c'], {'natural': NAT})
    else: RES['CIFAR-10-C'] = 'not run (no download or no descriptors)'
if stage in ('eval', 'eval_c10'):
    json.dump(RES, open(FOUT, 'w'), indent=1)
    for mdl, O in RES.items():
        if not isinstance(O, dict): log(mdl, O); continue
        log(f'== {mdl}'); log('  ' + ' | '.join(f'{k}: TRD {O[k]["trd"]:.2f} no unit {O[k]["nounit"]:.2f} gain {O[k]["gain"]:+.2f} [{O[k]["ci"][0]:+.2f}, {O[k]["ci"][1]:+.2f}]' for k in O if isinstance(O[k], dict) and 'gain' in O[k]))
        log('  full spectrum', {v_: {kk: round(vv, 2) for kk, vv in O['full_spectrum'][v_].items() if not isinstance(vv, dict)} for v_ in ('trd', 'nounit')})
    log('SX_Y5_EVAL_DONE', f'{time.time() - t0:.0f}s')
