# sx_y2.py -- PROTOCOL_Y.md Y2: an exit rule for transformers from train images only (rule D), its validation on U-Nets, and the check on unused images.
#   rule D: for every candidate exit X >= U, D_X = max_R mean over the 7 non-identity symmetries of AUROC(-log distance of the held-out upright view to its
#           R-th nearest upright bank image, the same for the transformed view) in the space of the amplitude profile z = blocks 1..X standardised with the
#           upright bank (Euclidean); nested 10k bank, the 5,000 held-out images of code/tc3_feat.py, own entry excluded, seed 0;  X = argmax D_X.
#   stages:  rulez <tag>        z of EVERY block: nested 10k bank (upright) and the 5,000 held-out images in the 8 orientations, seed 0
#                               tags: edmc10 l6svhn dpceleba in64 fmnist (the paper's five U-Nets), uvit (U-ViT-S/2), dit (DiT-XL/2; bank z of addendum V)
#            rule <tag>         rule D -> runs/sx/y/y2/rule_<tag>.json  (tag e512: the z of Y3's rulefeat)
#            data               the unused images (CPU): 256x256 for DiT (center_crop_arr), 32x32 for U-ViT (resize_cc of code/prep_data.py)
#            dit_lat            latents of the unused 256 rows (VAE of addendum V, fp32)
#            dit_feat <seed>    f at U (block 14) and z of the 28 blocks of the unused rows (bank: the stored features of addendum V)
#            uvit_feat <seed>   f at U and z of the 13 blocks of the unused 32 rows (bank: the stored features of addendum W)
#            eval <dit|uvit>    ONCE per model: TRD and no unit with the exit of rule D, V1 and V2 -> runs/sx/y/y2/fresh_<model>.json
#   usage: python code/sx_y2.py <gpu> <stage> [<arg>]
import os, sys, re, json, time, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import SPEC, PATS, bank_indices
from sx_y_lib import ORI, RS, auc, fpr95, view_positions, own_rows, rule_D, pick, banks, score_all, tau_median, boot_mean_diff, reading
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); NPY = f'{ROOT}/data/npy'; Y = f'{ROOT}/runs/sx/y/y2'; os.makedirs(Y, exist_ok=True); DS = os.path.expanduser('~/datasets')
dev = torch.device(f'cuda:{int(sys.argv[1])}'); stage = sys.argv[2]; arg = sys.argv[3] if len(sys.argv) > 3 else None; log = lambda *s: print(*s, flush=True); t0 = time.time()
SIG = 0.01; TIERS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; SEEDS = [0, 1, 2]


class Stop(Exception): pass


def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


def amp(h):                                     # the paper's amplitude of a block output [B, C, H, W]
    return (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)


# ---------------------------------------------------------------- U-ViT-S/2 (as code/sx_w_extract.py)
B0, B1 = 0.1, 20.0; cum = lambda t: B0 * t + 0.5 * (B1 - B0) * t * t
T1 = (-B0 + math.sqrt(B0 * B0 + 2 * (B1 - B0) * math.log1p(SIG * SIG))) / (B1 - B0)


def uvit(u_idx):
    from sx_w_uvit_net import UViT
    net = UViT(img_size=32, patch_size=2, embed_dim=512, depth=12, num_heads=8, mlp_ratio=4, qkv_bias=False, mlp_time_embed=False, num_classes=-1)
    net.load_state_dict(torch.load(f'{ROOT}/runs/sx/w/ckpt/cifar10_uvit_small.pth', map_location='cpu', weights_only=True), strict=True); net = net.to(dev).eval().requires_grad_(False)
    BLK = list(net.in_blocks) + [net.mid_block] + list(net.out_blocks); store = {}
    def mk(b):
        def f(m, inp, o):
            h = o[:, net.extras:, :].float(); B, N, C = h.shape; g = int(round(math.sqrt(N))); h = h.transpose(1, 2).reshape(B, C, g, g); store[b] = amp(h)
            if b == u_idx: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == len(BLK) - 1: raise Stop()
        return f
    for b in range(len(BLK)): BLK[b].register_forward_hook(mk(b))
    @torch.no_grad()
    def run(x, seed):
        eps = shared_noise(x.shape[1:], seed, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + SIG * SIG); store.clear()
        try: net(a * (x + SIG * eps), torch.full((len(x),), T1 * 999, device=dev, dtype=torch.float32))
        except Stop: pass
        return (store['f'] if 'f' in store else None), torch.stack([store[b] for b in range(len(BLK))], 1)
    return run, len(BLK)


# ---------------------------------------------------------------- DiT-XL/2 (as code/sx_v_extract.py)
REPO = 'facebook/DiT-XL-2-256'; HF = f'{ROOT}/data/raw/hf'; os.environ.setdefault('HF_HUB_OFFLINE', '1')


def dit_vae():
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(REPO, subfolder='vae', cache_dir=HF).to(dev).eval().requires_grad_(False); sf = float(vae.config.scaling_factor)
    @torch.no_grad()
    def encode(xs, idx, view, bs=16):
        out = np.empty((len(idx), 4, 32, 32), np.float32)
        for i in range(0, len(idx), bs):
            x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev)
            if view not in ('none', 'id'): x = TF[view][0](x)
            h = vae.encode(x).latent_dist.mean.float() * sf; assert torch.isfinite(h).all(); out[i:i + len(x)] = h.cpu().numpy()
        return out
    return encode


def dit(u_idx=13):
    from diffusers import DiTTransformer2DModel, DDPMScheduler
    net = DiTTransformer2DModel.from_pretrained(REPO, subfolder='transformer', cache_dir=HF).to(dev).eval().requires_grad_(False)
    sch = DDPMScheduler.from_pretrained(REPO, subfolder='scheduler', cache_dir=HF); abar = np.asarray(sch.alphas_cumprod.double().numpy(), np.float64); sig_t = np.sqrt((1 - abar) / abar)
    t = int(np.argmin(np.abs(np.log(sig_t) - math.log(SIG)))); s = float(sig_t[t]); assert t == 0; NB = len(net.transformer_blocks); store = {}
    def mk(b):
        def f(m, inp, o):
            h = (o[0] if isinstance(o, (tuple, list)) else o).float(); B, N, C = h.shape; h = h.transpose(1, 2).reshape(B, C, 16, 16); store[b] = amp(h)
            if b == u_idx: store['f'] = torch.cat([h.mean((2, 3)), h.std((2, 3), correction=0)], 1)
            if b == NB - 1: raise Stop()
        return f
    for b in range(NB): net.transformer_blocks[b].register_forward_hook(mk(b))
    @torch.no_grad()
    def run(z, seed):
        eps = shared_noise((4, 32, 32), seed, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + s * s); store.clear(); m = len(z)
        try:
            with torch.autocast('cuda', dtype=torch.float16):
                net(a * (z + SIG * eps), timestep=torch.full((m,), t, device=dev, dtype=torch.long), class_labels=torch.full((m,), 1000, device=dev, dtype=torch.long))
        except Stop: pass
        return store.get('f'), torch.stack([store[b] for b in range(NB)], 1)
    return run, NB


# ---------------------------------------------------------------- the paper's U-Nets: every block of ct_extract_defs.PATS
def unet(tag):
    import dgcore
    spec, bankset, bs = SPEC[tag]; den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); order, hs = [], []
    def disc(name):
        def h(m, i, o):
            o = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(o) and o.ndim == 4 and name not in order: order.append(name)
        return h
    for n in mods:
        if any(re.search(p, n) for p in PATS): hs.append(mods[n].register_forward_hook(disc(n)))
    full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r')
    with torch.no_grad(): den(to_t(np.ascontiguousarray(full[:2]), dev), 0.2)
    for h in hs: h.remove()
    store = {}
    def mk(i):
        def f(m, inp, o): store[i] = amp((o[0] if isinstance(o, (tuple, list)) else o).float())
        return f
    for i, n in enumerate(order): mods[n].register_forward_hook(mk(i))
    @torch.no_grad()
    def run(x, seed):
        eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear(); den(x + SIG * eps, SIG); return None, torch.stack([store[i] for i in range(len(order))], 1)
    return run, order, bankset, (64 if tag == 'in64' else min(bs, 125))


def zs(run, xs, idx, view, bs, seed=0):
    out = None
    for i in range(0, len(idx), bs):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev); _, z = run(x if view in ('none', 'id') else TF[view][0](x), seed)
        if out is None: out = np.empty((len(idx), z.shape[1]), np.float32)
        out[i:i + len(x)] = z.cpu().numpy()
    return out


if stage == 'rulez':
    tag = arg; OD = f'{Y}/rulez/{tag}'; os.makedirs(OD, exist_ok=True)
    if tag in TIERS:
        run, order, bankset, bs = unet(tag); MP = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{tag}/ap/meta.json')); assert len(order) == MP['n_blocks'] and order[MP['i_upright']] == MP['upright'] and order[MP['i_exit']] == MP['exit']
        meta = dict(tag=tag, blocks=order, U=MP['i_upright'], X_paper=MP['i_exit'])
    elif tag == 'uvit':
        U = json.load(open(f'{ROOT}/runs/sx/w/rule.json'))['U']; run, NB = uvit(-1); bankset, bs = 'cifar10_train', 100; meta = dict(tag=tag, blocks=[f'blk{b}' for b in range(NB)], U=U, X_paper=None)
    full = None if tag == 'dit' else np.load(f'{NPY}/{bankset}.npy', mmap_mode='r')
    if tag == 'dit':
        full = np.load(f'{NPY}/j256_imagenet_train10.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); pos = view_positions(len(bidx)); assert len(full) == 10000
        Zb = np.concatenate([np.load(f'{ROOT}/runs/sx/v/feat/s0/bank-id_z_p{i}of2.npy') for i in range(2)]); assert Zb.shape == (10000, 28); save(f'{OD}/bank.npy', Zb)
        encode = dit_vae(); run, NB = dit(-1); VW = np.empty((5000, 8, NB), np.float32)
        for v, o in enumerate(ORI):
            L = encode(full, bidx[pos], o)
            for i in range(0, len(L), 32): VW[i:i + 32, v] = run(torch.from_numpy(np.ascontiguousarray(L[i:i + 32])).to(dev), 0)[1].cpu().numpy()
            log('  dit view', o, f'{time.time() - t0:.0f}s')
        save(f'{OD}/views.npy', VW); meta = dict(tag=tag, blocks=[f'transformer_blocks.{b}' for b in range(NB)], U=13, X_paper=None, bank_from='runs/sx/v/feat/s0/bank-id_z')
    else:
        bidx, small = bank_indices(len(full)); pos = view_positions(len(bidx))
        if not os.path.exists(f'{OD}/bank.npy'): save(f'{OD}/bank.npy', zs(run, full, bidx[small], 'none', bs))
        VW = np.stack([zs(run, full, bidx[pos], o, bs) for o in ORI], 1); save(f'{OD}/views.npy', VW)
    json.dump(meta, open(f'{OD}/meta.json', 'w'), indent=1); log('SX_Y2_RULEZ_DONE', tag, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    tag = arg
    if tag == 'e512':
        D3 = f'{ROOT}/runs/sx/y/y3'; R3 = json.load(open(f'{D3}/rule.json')); BK = np.load(f'{D3}/rule/bank_z.npy'); VW = np.load(f'{D3}/rule/views_z.npy')
        meta = dict(tag=tag, blocks=R3['blocks'], U=R3['U'], X_paper=R3['X']); nfull = 10000
    else:
        RD = f'{Y}/rulez/{tag}'; meta = json.load(open(f'{RD}/meta.json')); BK = np.load(f'{RD}/bank.npy'); VW = np.load(f'{RD}/views.npy')
        nfull = {'uvit': 50000, 'dit': 10000}.get(tag) or len(np.load(f'{NPY}/{SPEC[tag][1]}.npy', mmap_mode='r'))
    bidx, small = bank_indices(nfull); pos = view_positions(len(bidx)); own = own_rows(bidx, small, pos, dev); U = meta['U']
    DX = rule_D(BK, VW, own, U, dev); D = {X: float(v.mean(1).max()) for X, v in DX.items()}; XD = pick(D); NB = BK.shape[1]
    out = dict(tag=tag, U=U, U_name=meta['blocks'][U], X_D=XD, X_D_name=meta['blocks'][XD], n_blocks=NB, D={str(k): v for k, v in D.items()},
               D_R={str(X): RS[int(v.mean(1).argmax())] for X, v in DX.items()}, D_by_g={str(X): v[int(v.mean(1).argmax())].tolist() for X, v in DX.items()},
               X_paper=meta['X_paper'], X_paper_name=(meta['blocks'][meta['X_paper']] if meta['X_paper'] is not None else None),
               D_at_paper=(D[meta['X_paper']] if meta['X_paper'] is not None else None), rank_of_paper=(sorted(D, key=D.get, reverse=True).index(meta['X_paper']) + 1 if meta['X_paper'] is not None else None),
               same_as_paper=(XD == meta['X_paper']) if meta['X_paper'] is not None else None, V1=NB - 1, V2=U, own_in_bank=int((own >= 0).sum()))
    json.dump(out, open(f'{Y}/rule_{tag}.json', 'w'), indent=1)
    log('SX_Y2_RULE_DONE', tag, 'U', U, meta['blocks'][U], '| X_D', XD, meta['blocks'][XD], round(D[XD], 2), '| paper X', out['X_paper_name'], out['D_at_paper'], 'rank', out['rank_of_paper'],
        '| D', [round(D[k], 1) for k in sorted(D)])

if stage == 'data':
    from multiprocessing import Pool
    from PIL import Image
    import hr_data as HD
    OD = f'{Y}/data'; os.makedirs(OD, exist_ok=True); used = {}
    for f in os.listdir(NPY):
        if f.startswith(('i256_', 'j256_')) and f.endswith('_paths.txt'): used[f] = {os.path.basename(l.strip()) for l in open(f'{NPY}/{f}') if l.strip()}
    U256 = set().union(*used.values()); IL = f'{DS}/openood_official/images_largescale'; LST = f'{DS}/dg_data/openood/benchmark_imglist/imagenet'
    lines = lambda n: [l.split()[0] for l in open(f'{LST}/{n}.txt') if l.strip()]
    def resize_cc(img, size=32):                 # code/prep_data.py, verbatim
        img = img.convert('RGB'); w, h = img.size; s = size / min(w, h); nw, nh = max(size, round(w * s)), max(size, round(h * s))
        if (nw, nh) != (w, h): img = img.resize((nw, nh), Image.BILINEAR)
        l, t = (nw - size) // 2, (nh - size) // 2
        return np.asarray(img.crop((l, t, l + size, t + size)))
    def load32(p):
        with Image.open(p) as im: return resize_cc(im)
    P = {}
    P['f256_id'] = [f'{IL}/{l}' for l in lines('val_imagenet') if os.path.basename(l) not in U256]
    P['f256_oo'] = [f'{IL}/openimage_o/extracted/{l[len("openimage_o/"):]}' for l in lines('val_openimage_o') if os.path.basename(l) not in U256]
    pl = sorted(f for f in os.listdir(f'{DS}/places365_val256/val_256') if f.endswith('.jpg') and f not in U256); sel = np.sort(np.random.RandomState(3).permutation(len(pl))[:5000])
    P['f256_pl'] = [f'{DS}/places365_val256/val_256/{pl[i]}' for i in sel]
    inat = [p for p in HD.ood_paths('inaturalist', 'test_inaturalist') if os.path.basename(p) not in U256]; sel = np.sort(np.random.RandomState(3).permutation(len(inat))[:2000])
    P['f32_inat'] = [inat[i] for i in sel]; P['f32_oo'] = list(P['f256_oo'])
    for k, ps in P.items():
        if os.path.exists(f'{OD}/{k}.npy'): continue
        with Pool(8) as pool: A = np.stack(list(pool.imap(HD.load if k.startswith('f256') else load32, ps, chunksize=16)))
        save(f'{OD}/{k}.npy', A); open(f'{OD}/{k}_paths.txt', 'w').write('\n'.join(ps) + '\n'); log('  data', k, A.shape, f'{time.time() - t0:.0f}s')
    c101 = f'{ROOT}/runs/sx/y/dl/cifar10.1_v6_data.npy'
    if os.path.exists(c101) and not os.path.exists(f'{OD}/f32_id.npy'):
        A = np.load(c101); assert A.shape == (2000, 32, 32, 3) and A.dtype == np.uint8; save(f'{OD}/f32_id.npy', A); log('  data f32_id (CIFAR-10.1 v6)', A.shape)
    json.dump({k: len(v) for k, v in P.items()}, open(f'{OD}/counts.json', 'w')); log('SX_Y2_DATA_DONE', {k: len(v) for k, v in P.items()}, 'CIFAR-10.1:', os.path.exists(f'{OD}/f32_id.npy'))

ROWS = {'dit': ['f256_id', 'f256_oo', 'f256_pl'], 'uvit': ['f32_id', 'f32_oo', 'f32_inat']}

if stage == 'dit_lat':
    OD = f'{Y}/dit/lat'; os.makedirs(OD, exist_ok=True); encode = dit_vae()
    for k in ROWS['dit']:
        if os.path.exists(f'{OD}/{k}.npy'): continue
        xs = np.load(f'{Y}/data/{k}.npy', mmap_mode='r'); save(f'{OD}/{k}.npy', encode(xs, np.arange(len(xs)), 'none')); log('  lat', k, len(xs), f'{time.time() - t0:.0f}s')
    log('SX_Y2_DIT_LAT_DONE', f'{time.time() - t0:.0f}s')

if stage == 'dit_feat':
    seed = int(arg); OD = f'{Y}/dit/feat/s{seed}'; os.makedirs(OD, exist_ok=True); run, NB = dit(13)
    for k in ROWS['dit']:
        L = np.load(f'{Y}/dit/lat/{k}.npy'); Fo = np.empty((len(L), 2304), np.float16); Zo = np.empty((len(L), NB), np.float32)
        for i in range(0, len(L), 32):
            f, z = run(torch.from_numpy(np.ascontiguousarray(L[i:i + 32])).to(dev), seed); Fo[i:i + len(f)] = f.half().cpu().numpy(); Zo[i:i + len(f)] = z.cpu().numpy()
        save(f'{OD}/{k}_f.npy', Fo); save(f'{OD}/{k}_z.npy', Zo); log('  feat', k, len(L), f'{time.time() - t0:.0f}s')
    log('SX_Y2_DIT_FEAT_DONE', seed, f'{time.time() - t0:.0f}s')

if stage == 'uvit_feat':
    seed = int(arg); OD = f'{Y}/uvit/feat/s{seed}'; os.makedirs(OD, exist_ok=True); U = json.load(open(f'{ROOT}/runs/sx/w/rule.json'))['U']; run, NB = uvit(U)
    for k in ROWS['uvit']:
        xs = np.load(f'{Y}/data/{k}.npy', mmap_mode='r'); Fo = np.empty((len(xs), 1024), np.float16); Zo = np.empty((len(xs), NB), np.float32)
        for i in range(0, len(xs), 250):
            f, z = run(to_t(np.ascontiguousarray(xs[i:i + 250]), dev), seed); Fo[i:i + len(f)] = f.half().cpu().numpy(); Zo[i:i + len(f)] = z.cpu().numpy()
        save(f'{OD}/{k}_f.npy', Fo); save(f'{OD}/{k}_z.npy', Zo); log('  feat', k, len(xs), f'{time.time() - t0:.0f}s')
    log('SX_Y2_UVIT_FEAT_DONE', seed, f'{time.time() - t0:.0f}s')

if stage == 'eval':
    model = arg; FOUT = f'{Y}/fresh_{model}.json'; assert not os.path.exists(FOUT), 'this evaluation ran already'; open(f'{Y}/fresh_{model}.started', 'x').write(time.strftime('%FT%TZ'))
    RJ = json.load(open(f'{Y}/rule_{model}.json')); NB = RJ['n_blocks']; EX = {'D': RJ['X_D'] + 1, 'V1': NB, 'V2': RJ['U'] + 1}; idn, ood = ROWS[model][0], ROWS[model][1:]
    if model == 'dit':
        cat = lambda s, n, g: np.concatenate([np.load(f'{ROOT}/runs/sx/v/feat/s{s}/{n}_{g}_p{i}of2.npy') for i in range(2)])
        bank = lambda s: (np.stack([cat(s, 'bank-id', 'f'), cat(s, 'bank-transp', 'f')], 1), np.stack([cat(s, 'bank-id', 'z'), cat(s, 'bank-transp', 'z')], 1))
    else:
        ldw = lambda s, n, g: np.load(f'{ROOT}/runs/sx/w/feat/s{s}/{n}_{g}.npy')
        bank = lambda s: (np.stack([ldw(s, 'bank-id', 'f'), ldw(s, 'bank-transp', 'f')], 1), np.stack([ldw(s, 'bank-id', 'z'), ldw(s, 'bank-transp', 'z')], 1))
    ld = lambda s, n: (np.load(f'{Y}/{model}/feat/s{s}/{n}_f.npy'), np.load(f'{Y}/{model}/feat/s{s}/{n}_z.npy'))
    RES = dict(model=model, exits=EX, rule=RJ, rows={k: int(len(ld(0, k)[0])) for k in ROWS[model]})
    for vn, nz in EX.items():
        SC = {}
        for s in SEEDS:
            Fb, Zb = bank(s); bf, bz, mu, sd = banks(Fb, Zb[..., :nz], dev); SC[s] = {k: score_all(ld(s, k)[0], ld(s, k)[1][:, :nz], bf, bz, mu, sd, dev, check=(k == idn)) for k in ROWS[model]}
            del bf, bz; torch.cuda.empty_cache()
        R = {}
        for r in ('trd', 'nounit'):
            P = {k: float(np.mean([auc(SC[s][idn][r], SC[s][k][r]) for s in SEEDS])) for k in ood}; FP = {k: float(np.mean([fpr95(SC[s][idn][r], SC[s][k][r]) for s in SEEDS])) for k in ood}
            R[r] = dict(pairs=P, fpr95=FP, mean=float(np.mean(list(P.values()))))
        ci, _ = boot_mean_diff(SC, SEEDS, idn, ood); RES[vn] = dict(R=R, n_blocks_z=nz, diff=R['trd']['mean'] - R['nounit']['mean'], ci=ci, reading=reading(ci))
        log(f'{model} {vn} (z blocks 1..{nz}): TRD {R["trd"]["mean"]:.2f} no unit {R["nounit"]["mean"]:.2f} diff {RES[vn]["diff"]:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] -> {RES[vn]["reading"]} |',
            ' '.join(f'{k} {R["trd"]["pairs"][k]:.1f}/{R["nounit"]["pairs"][k]:.1f}' for k in ood), f'{time.time() - t0:.0f}s')
    RES['V1_minus_V2_trd'] = RES['V1']['R']['trd']['mean'] - RES['V2']['R']['trd']['mean']; RES['confirmed'] = RES['D']['reading'] == 'helps'
    json.dump(RES, open(FOUT, 'w'), indent=1); log('SX_Y2_EVAL_DONE', model, 'rule exit confirmed on unused images:', RES['confirmed'], f'{time.time() - t0:.0f}s')
