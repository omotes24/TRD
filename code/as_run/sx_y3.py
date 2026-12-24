# sx_y3.py -- PROTOCOL_Y.md Y3: TRD with a U-Net on latents, EDM2-XS on ImageNet-512 (ckpt/edm2-img512-xs-uncond-2147483-0.045.pkl).
#   Latents as EDM2's encoder (ext/edm2/training/encoders.py, StabilityVAEEncoder): stabilityai/sd-vae-ft-mse, pixels / 255, posterior MEAN (no
#   sampling), x * scale + bias with scale = 0.5 / raw_std, bias = -raw_mean * scale; fp32; the view applied to the PIXELS before encoding.
#   Pixels: center_crop_arr(512) (guided-diffusion; EDM2's 'center-crop-dhariwal') of the source files.  Network: dgcore.load_edm2_pkl (fp16 as the
#   ImageNet-64 tier), sigma_1 = 0.01 in latent units, shared noise image of the seed (4 x 64 x 64), never transformed.
#   stages:  vae_dl            the download: config.json and the safetensors weights of stabilityai/sd-vae-ft-mse -> data/raw/hf
#            data              row list (source paths, subsets, source sizes) -> runs/sx/y/y3/rows.json
#            lat <i>/<n>       latents of part i of every row -> runs/sx/y/y3/lat/<row>_p<i>of<n>.npy (float32 [m, 4, 64, 64])
#            rulefeat          seed 0: f and z of EVERY block for the bank (upright) and the 5,000 held-out bank images in the 8 orientations
#            rule              U = argmax A_b (code/tc3_depth.py), X = the last decoder block at twice U's resolution -> runs/sx/y/y3/rule.json
#            feat <seed> <i>/<n>  f at U and z of blocks 1..X of the bank (upright, transposed) and the test rows
#            eval              ONCE: as code/sx_v_eval.py e1 -> runs/sx/y/y3/e1.json, scores_s<seed>.npz
#   usage: python code/sx_y3.py <gpu> <stage> [<args>]
import os, sys, re, json, time, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import PATS, part, bank_indices
from sx_y_lib import ORI, RS, auc, fpr95, view_positions, own_rows, rule_A_block, banks, score_all, tau_median, reading
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); NPY = f'{ROOT}/data/npy'; Y = f'{ROOT}/runs/sx/y/y3'; HF = f'{ROOT}/data/raw/hf'; os.makedirs(Y, exist_ok=True)
dev = torch.device(f'cuda:{int(sys.argv[1])}'); stage = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time()
SIG = 0.01; RES = 512; LAT = (4, 64, 64); CKPT = 'edm2-img512-xs-uncond-2147483-0.045.pkl'; VAE = 'stabilityai/sd-vae-ft-mse'
RAW_MEAN = [5.81, 3.25, 0.12, -2.15]; RAW_STD = [4.17, 4.62, 3.71, 3.28]; FINAL_STD = 0.5
SETS = ['imagenet', 'ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; OOD = SETS[1:]; NEAR, FAR = ['ssb_hard', 'ninco'], ['inaturalist', 'textures', 'openimage_o']
VAR = ['trd', 'nounit', 'unit', 'fonly', 'zonly']; NSUB = 2000; NFLIP = 1000


class Stop(Exception): pass


def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


def amp(h): return (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)


if stage == 'vae_dl':
    os.environ.pop('HF_HUB_OFFLINE', None)
    from huggingface_hub import snapshot_download
    p = snapshot_download(VAE, cache_dir=HF, allow_patterns=['config.json', 'diffusion_pytorch_model.safetensors'])
    sizes = {f: os.path.getsize(os.path.join(p, f)) for f in os.listdir(p)}; json.dump(dict(repo=VAE, path=p, sizes=sizes), open(f'{Y}/vae_download.json', 'w'), indent=1)
    log('SX_Y3_VAE_DL_DONE', p, sizes); sys.exit(0)

os.environ.setdefault('HF_HUB_OFFLINE', '1')

if stage == 'data':
    from PIL import Image
    bank = [l.strip() for l in open(f'{NPY}/j256_imagenet_train10_paths.txt') if l.strip()]; assert len(bank) == 10000
    bidx, small = bank_indices(len(bank)); pos = view_positions(len(bidx)); assert np.array_equal(bidx, np.arange(10000)) and np.array_equal(small, np.arange(10000))
    P = {k: [l.strip() for l in open(f'{ROOT}/runs/sx/u/data/u256_{k}_paths.txt') if l.strip()] for k in SETS}
    sub = {k: np.sort(np.random.RandomState(3).permutation(len(P[k]))[:NSUB]) for k in SETS}
    def short(p):
        with Image.open(p) as im: return min(im.size)
    rows = [dict(name='bank', paths=bank, views=['id', 'transp'], pos=list(range(10000))),
            dict(name='view', paths=[bank[i] for i in pos], views=['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'atransp'], pos=pos.tolist()),
            dict(name='id', paths=[P['imagenet'][i] for i in sub['imagenet']], views=['id'], pos=sub['imagenet'].tolist()),
            dict(name='idflip', paths=[P['imagenet'][i] for i in sub['imagenet'][:NFLIP]], views=['vflip', 'hflip'], pos=sub['imagenet'][:NFLIP].tolist())]
    rows += [dict(name=f'ood-{k}', paths=[P[k][i] for i in sub[k]], views=['id'], pos=sub[k].tolist()) for k in OOD]
    shorter = {r['name']: [short(p) for p in r['paths']] for r in rows if r['name'] not in ('bank', 'view')}
    json.dump(dict(rows=rows, shorter=shorter, held_out_pos=pos.tolist()), open(f'{Y}/rows.json', 'w'))
    log('SX_Y3_DATA_DONE', {r['name']: (len(r['paths']), r['views']) for r in rows}, {k: int(np.sum(np.asarray(v) >= RES)) for k, v in shorter.items()})

ROWS = lambda: json.load(open(f'{Y}/rows.json'))
OUTNAME = lambda r, v: {'bank': f'bank-{v}', 'view': f'view-{v}', 'id': 'id', 'idflip': f'id__{v}'}.get(r, f'{r}')

if stage == 'lat':
    from multiprocessing import Pool
    import hr_data as HD
    from diffusers import AutoencoderKL
    i0, n0 = [int(v) for v in sys.argv[3].split('/')]; OD = f'{Y}/lat'; os.makedirs(OD, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(VAE, cache_dir=HF).to(dev).eval().requires_grad_(False)
    scale = torch.tensor([FINAL_STD / s for s in RAW_STD], device=dev).view(1, 4, 1, 1); bias = torch.tensor([-m * FINAL_STD / s for m, s in zip(RAW_MEAN, RAW_STD)], device=dev).view(1, 4, 1, 1)
    @torch.no_grad()
    def enc(u8, view):                                                           # uint8 [B, 512, 512, 3] -> final latents [B, 4, 64, 64]
        x = to_t(np.ascontiguousarray(u8), dev)
        if view not in ('none', 'id'): x = TF[view][0](x)
        h = vae.encode((x + 1) / 2).latent_dist.mean.float(); assert torch.isfinite(h).all(), 'non-finite latent'
        return (h * scale + bias).cpu().numpy()
    def load512(p):
        from PIL import Image
        with Image.open(p) as im: return HD.center_crop_arr(im.convert('RGB'), RES)
    BSV = 2
    with Pool(10) as pool:
        for r in ROWS()['rows']:
            outs = {v: f'{OD}/{OUTNAME(r["name"], v)}_p{i0}of{n0}.npy' for v in r['views']}
            if all(os.path.exists(o) for o in outs.values()): log('  exists', r['name']); continue
            ps = np.array_split(np.arange(len(r['paths'])), n0)[i0]; L = {v: np.empty((len(ps),) + LAT, np.float32) for v in r['views']}; buf, k = [], 0; t1 = time.time()
            for a in pool.imap(load512, [r['paths'][j] for j in ps], chunksize=4):
                buf.append(a)
                if len(buf) == BSV:
                    for v in r['views']: L[v][k:k + BSV] = enc(np.stack(buf), v)
                    k += BSV; buf = []
                    if k % 1000 == 0: log('    ', r['name'], k, len(ps), f'{(time.time() - t1) / k * 1000:.0f} ms/img/view-set')
            if buf:
                for v in r['views']: L[v][k:k + len(buf)] = enc(np.stack(buf), v)
                k += len(buf)
            assert k == len(ps)
            for v, o in outs.items(): save(o, L[v])
            log('  lat', r['name'], len(ps), r['views'], f'{time.time() - t0:.0f}s')
    log('SX_Y3_LAT_DONE', sys.argv[3], f'{time.time() - t0:.0f}s')

NPART = 2
def lat(name): return np.concatenate([np.load(f'{Y}/lat/{name}_p{i}of{NPART}.npy', mmap_mode='r') for i in range(NPART)])


def model():
    import dgcore
    den, net = dgcore.load_edm2_pkl(f'{ROOT}/ckpt/{CKPT}', dev); mods = dict(net.named_modules()); order, shape, hs = [], {}, []
    def disc(name):
        def h(m, i, o):
            o = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(o) and o.ndim == 4 and name not in shape: order.append(name); shape[name] = tuple(o.shape[1:])
        return h
    for n in mods:
        if any(re.search(p, n) for p in PATS): hs.append(mods[n].register_forward_hook(disc(n)))
    with torch.no_grad(): den(torch.zeros((2,) + LAT, device=dev), 0.2)
    for h in hs: h.remove()
    return den, mods, order, shape


def passes(den, L, seed, store, nkeys, bs=32):
    """the pass on the latents L (+ sigma_1 eps of the seed); returns the per-batch stores"""
    eps = shared_noise(LAT, seed, 0, 0, dev)
    for i in range(0, len(L), bs):
        z = torch.from_numpy(np.ascontiguousarray(L[i:i + bs])).to(dev); store.clear()
        try:
            with torch.no_grad(): den(z + SIG * eps, SIG)
        except Stop: pass
        assert len(store) == nkeys, (len(store), nkeys)
        yield i, len(z)


if stage == 'rulefeat':
    den, mods, order, shape = model(); NB = len(order); C = [shape[n][0] for n in order]; off = np.cumsum([0] + [2 * c for c in C]); D = int(off[-1]); store = {}
    def grab(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[('f', i)] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1); store[('z', i)] = amp(o)
        return h
    for i, n in enumerate(order): mods[n].register_forward_hook(grab(i))
    def allfz(L):
        Fo = np.empty((len(L), D), np.float16); Zo = np.empty((len(L), NB), np.float32)
        for i, m in passes(den, L, 0, store, 2 * NB):
            Fo[i:i + m] = torch.cat([store[('f', b)] for b in range(NB)], 1).half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[('z', b)] for b in range(NB)], 1).cpu().numpy()
        return Fo, Zo
    OD = f'{Y}/rule'; os.makedirs(OD, exist_ok=True); pos = np.asarray(ROWS()['held_out_pos'])
    Bid = lat('bank-id'); Btr = lat('bank-transp'); bf, bzz = allfz(Bid); save(f'{OD}/bank_f.npy', bf); save(f'{OD}/bank_z.npy', bzz); log('  rule bank', bf.shape, f'{time.time() - t0:.0f}s')
    VF = np.empty((5000, 8, D), np.float16); VZ = np.empty((5000, 8, NB), np.float32)
    for v, o in enumerate(ORI):
        L = Bid[pos] if o == 'id' else (Btr[pos] if o == 'transp' else lat(f'view-{o}')); VF[:, v], VZ[:, v] = allfz(L); log('  rule view', o, f'{time.time() - t0:.0f}s')
    save(f'{OD}/views_f.npy', VF); save(f'{OD}/views_z.npy', VZ)
    json.dump(dict(blocks=order, C=C, res=[shape[n][-1] for n in order], part=[part(n) for n in order], off=[int(v) for v in off], D=D), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_Y3_RULEFEAT_DONE', NB, 'blocks D', D, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    OD = f'{Y}/rule'; M = json.load(open(f'{OD}/meta.json')); BK = np.load(f'{OD}/bank_f.npy', mmap_mode='r'); VW = np.load(f'{OD}/views_f.npy', mmap_mode='r')
    bidx, small = bank_indices(10000); pos = view_positions(len(bidx)); own = own_rows(bidx, small, pos, dev); nB = len(M['blocks']); off = M['off']; ABRG = np.zeros((nB, len(RS), 7))
    for b in range(nB):
        sl = slice(off[b], off[b + 1]); ABRG[b] = rule_A_block(np.asarray(BK[:, sl]), np.asarray(VW[:, :, sl]), own, dev); log('  block', b, M['blocks'][b], round(float(ABRG[b].mean(1).max()), 2))
    om = ABRG.mean(2); A = om.max(1); jo = om.argmax(1); U = int(A.argmax()); res, prt = M['res'], M['part']
    cand = [b for b in range(nB) if prt[b] == 'dec' and res[b] == 2 * res[U]]; X = cand[-1] if cand else nB - 1; it = ORI[1:].index('transp')
    out = dict(U=U, U_name=M['blocks'][U], X=X, X_name=M['blocks'][X], X_rule='last decoder block at twice U' if cand else 'fallback: last block', A=A.tolist(), A_R=[RS[j] for j in jo],
               A_by_g=[ABRG[b, jo[b]].tolist() for b in range(nB)], transp_at_U=float(ABRG[U, jo[U], it]), blocks=M['blocks'], res=res, part=prt, own_in_bank=int((own >= 0).sum()))
    json.dump(out, open(f'{Y}/rule.json', 'w'), indent=1); log('SX_Y3_RULE_DONE U', U, M['blocks'][U], 'A', round(float(A[U]), 2), '| X', X, M['blocks'][X], '| A', [round(float(a), 1) for a in A])

TEST = lambda: ['id', 'id__vflip', 'id__hflip'] + [f'ood-{k}' for k in OOD]

if stage == 'feat':
    seed = int(sys.argv[3]); i0, n0 = [int(v) for v in sys.argv[4].split('/')]; RJ = json.load(open(f'{Y}/rule.json')); OD = f'{Y}/feat/s{seed}'; os.makedirs(OD, exist_ok=True)
    den, mods, order, shape = model(); assert order == RJ['blocks']; bu, bx = RJ['U'], RJ['X']; store = {}
    def rd(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(bx + 1): mods[order[i]].register_forward_hook(rd(i))
    for name in ['bank-id', 'bank-transp'] + TEST():
        fo, zo = f'{OD}/{name}_f_p{i0}of{n0}.npy', f'{OD}/{name}_z_p{i0}of{n0}.npy'
        if os.path.exists(fo) and os.path.exists(zo): continue
        Lr = lat(name); part_ = np.array_split(np.arange(len(Lr)), n0)[i0]; L = Lr[part_]; Fo = np.empty((len(L), 2 * shape[order[bu]][0]), np.float16); Zo = np.empty((len(L), bx + 1), np.float32)
        for i, m in passes(den, L, seed, store, bx + 2):
            Fo[i:i + m] = store['f'].half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
        save(fo, Fo); save(zo, Zo); log('  feat', name, len(L), f'{time.time() - t0:.0f}s')
    log('SX_Y3_FEAT_DONE', seed, sys.argv[4], f'{time.time() - t0:.0f}s')

if stage == 'eval':
    FOUT = f'{Y}/e1.json'; assert not os.path.exists(FOUT), 'the evaluation of Y3 ran already'; open(f'{Y}/e1.started', 'x').write(time.strftime('%FT%TZ', time.gmtime()))
    RJ = json.load(open(f'{Y}/rule.json')); RW = ROWS(); SEEDS = [0, 1, 2]; nf = 2
    ld = lambda s, n: (np.concatenate([np.load(f'{Y}/feat/s{s}/{n}_f_p{i}of{nf}.npy') for i in range(nf)]), np.concatenate([np.load(f'{Y}/feat/s{s}/{n}_z_p{i}of{nf}.npy') for i in range(nf)]))
    key = lambda n: 'imagenet' if n == 'id' else n[len('ood-'):]
    SC, DG, TAU = {}, {}, {}
    for s in SEEDS:
        (Fi, Zi), (Ft, Zt) = ld(s, 'bank-id'), ld(s, 'bank-transp'); Fb, Zb = np.stack([Fi, Ft], 1), np.stack([Zi, Zt], 1); bf, bz, mu, sd = banks(Fb, Zb, dev)
        DG[s] = [bf[2], bz[2]]; TAU[s] = tau_median(Fb, Zb); SC[s] = {}
        for n in TEST(): SC[s][key(n) if not n.startswith('id__') else n] = score_all(*ld(s, n), bf, bz, mu, sd, dev, check=(n == 'id'))
        np.savez(f'{Y}/scores_s{s}.npz', **{f'{k}|{v}': SC[s][k][v] for k in SC[s] for v in VAR}, d_f=bf[2], d_z=bz[2]); del bf, bz; torch.cuda.empty_cache()
        log('seed', s, 'd_f', round(DG[s][0], 2), 'd_z', round(DG[s][1], 2), 'tau', TAU[s], f'{time.time() - t0:.0f}s')
    SH = {('imagenet' if k == 'id' else k[len('ood-'):]): np.asarray(v) for k, v in RW['shorter'].items() if not k.startswith('idflip')}
    MASK = {'std': {k: np.ones(len(SH[k]), bool) for k in SETS}, 'native512': {k: SH[k] >= 512 for k in SETS}}
    def summarize(var, M, flips):
        out = dict(pairs={}, fpr95={}, n={k: int(M[k].sum()) for k in SETS}); mi = M['imagenet']
        for k in OOD:
            if M[k].sum() < 500 or mi.sum() < 500: out['pairs'][k] = out['fpr95'][k] = None; continue
            out['pairs'][k] = float(np.mean([auc(SC[s]['imagenet'][var][mi], SC[s][k][var][M[k]]) for s in SEEDS])); out['fpr95'][k] = float(np.mean([fpr95(SC[s]['imagenet'][var][mi], SC[s][k][var][M[k]]) for s in SEEDS]))
        mm = lambda D, L: float(np.mean([D[k] for k in L])) if all(D[k] is not None for k in L) else None
        out['near'], out['far'], out['near_fpr95'], out['far_fpr95'] = mm(out['pairs'], NEAR), mm(out['pairs'], FAR), mm(out['fpr95'], NEAR), mm(out['fpr95'], FAR)
        if flips:
            for fl in ('vflip', 'hflip'): out[fl] = float(np.mean([auc(SC[s]['imagenet'][var][:NFLIP], SC[s][f'id__{fl}'][var]) for s in SEEDS]))
        return out
    R = {f'{rk} {v}': summarize(v, M, rk == 'std') for rk, M in MASK.items() for v in VAR}
    rng = np.random.RandomState(0); B = {}
    for b in range(2000):
        I = rng.randint(0, NSUB, NSUB); J = {k: rng.randint(0, NSUB, NSUB) for k in OOD}
        A = {r: {k: float(np.mean([auc(SC[s]['imagenet'][r][I], SC[s][k][r][J[k]]) for s in SEEDS])) for k in OOD} for r in ('trd', 'nounit')}
        for nm, L in (('near', NEAR), ('far', FAR)): B.setdefault(nm, []).append(np.mean([A['trd'][k] - A['nounit'][k] for k in L]))
    ci = {f'trd - nounit {nm}': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for nm, v in B.items()}
    lo = {nm: ci[f'trd - nounit {nm}'] for nm in ('near', 'far')}; rd = 'helps' if any(v[0] > 0 for v in lo.values()) else ('hurts' if any(v[1] < 0 for v in lo.values()) else 'no effect')
    SUB = {k: np.asarray(RW['rows'][[r['name'] for r in RW['rows']].index('id' if k == 'imagenet' else f'ood-{k}')]['pos']) for k in SETS}; ADM = {}
    for s in SEEDS:
        E = np.load(f'{ROOT}/runs/sx/u/scores_e1_s{s}.npz'); ADM[s] = {k: {v: E[f'{k}|{v}'][SUB[k]] for v in ('trd', 'nounit')} for k in SETS}
    adm = {v: {k: float(np.mean([auc(ADM[s]['imagenet'][v], ADM[s][k][v]) for s in SEEDS])) for k in OOD} for v in ('trd', 'nounit')}
    adm = {v: dict(pairs=p, near=float(np.mean([p[k] for k in NEAR])), far=float(np.mean([p[k] for k in FAR]))) for v, p in adm.items()}
    OUT = dict(rule=RJ, seeds=SEEDS, R=R, ci=ci, reading=rd, d_g=DG, tau_median=TAU, adm_same_images=adm, n_sub=NSUB)
    json.dump(OUT, open(FOUT, 'w'), indent=1)
    for rk in MASK:
        for v in ('trd', 'nounit'):
            q = R[f'{rk} {v}']; log(f'{rk:9s} {v:7s} near {q["near"]} far {q["far"]} |', ' '.join(f'{k} {q["pairs"][k]}' for k in OOD), '| n', q['n'], '| flips', q.get('vflip'), q.get('hflip'))
    log('TRD - no unit 95%:', ci, '->', rd, '| ADM 256, same images:', {v: (round(adm[v]['near'], 2), round(adm[v]['far'], 2)) for v in adm})
    log('SX_Y3_EVAL_DONE', f'{time.time() - t0:.0f}s')
