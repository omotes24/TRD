# sx_aa_cfs.py -- PROTOCOL_SX.md, Addendum AA: CFS (Rouzoumka et al. 2026; both ID-only heads) on the two latent models of the manuscript
#   (DiT-XL/2 on ImageNet-1K 256, addendum V; EDM2-XS on ImageNet-512, addendum Y3), on the stored latents of those addenda (no image is read,
#   no VAE pass), so that TRD, the distance-only neighbour score and CFS are compared on the same images.
#   CFS as code/cfs_extract_x.py / code/cfs_score.py (lambda = 7 as every CFS row of the manuscript: sigma = exp(-3.5); a FRESH noise per image;
#   fp32; descriptor per hook = [channel mean, channel std (biased, floor 1e-6)]; heads: diag = mean over the slots of mean_j (z - mu)^2 / var,
#   knn = mean distance to the 10 nearest bank descriptors after z-scoring; bank = the 10,000 bank images of the tier):
#     edm2 : the official U-Net policy unchanged (candidates = encoder / decoder blocks, the official structural order, the first 4 of each region
#            ranked by the ID-only proxy on one probe batch of 32 bank images, 1 encoder hook + 1 decoder hook)
#     dit  : the official code has no hook policy for DiT.  Its transformer transfer (U-ViT, Appendix E.9 of the paper) hooks an early, the middle
#            and a late block (in_blocks.2, mid_block, out_blocks.2 of 13 blocks) and pools mean / std over the image tokens.  The same three
#            relative depths in the 28 blocks of DiT-XL/2: block index floor((j + 0.5) / 13 * 28) for j = 2, 6, 9 -> blocks 5, 14, 20 (0-based);
#            three slots; the noise level is the native timestep whose sigma is nearest to exp(-3.5) on the log scale.  Nothing is tuned.
#   stages:  extract <seed>   descriptors of the bank and of every test row      -> runs/sx/aa/<model>/s<seed>/<row>__z.npy, meta.json
#            score   <seed>   both heads                                           -> runs/sx/aa/<model>/s<seed>/scores.npz  {<set>|cfs, <set>|cfsknn}
#            eval             ONCE: AUROC / FPR95 of TRD, no unit (stored scores of addenda V / Y3), CFS, CFS-kNN on the same images; near / far
#                             as code/sx_v_eval.py; paired bootstrap (2,000 draws) of TRD - row                -> runs/sx/aa/<model>/eval.json
#   usage: DG_FP16=0 python code/sx_aa_cfs.py <gpu> <dit|edm2> <stage> [<seed>]
import os, sys, re, json, time, math, zlib
os.environ.setdefault('HF_HUB_OFFLINE', '1')
assert os.environ.get('DG_FP16') == '0', 'run with DG_FP16=0 (fp32, as every CFS run)'
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); HF = f'{ROOT}/data/raw/hf'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); model = sys.argv[2]; stage = sys.argv[3]; log = lambda *s: print(*s, flush=True); t0 = time.time()
LAM = 7.0; SIG = float(np.exp(-LAM / 2)); EPS = 1e-6; SEEDS = [0, 1, 2]
SETS = ['imagenet', 'ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; OOD = SETS[1:]; NEAR, FAR = ['ssb_hard', 'ninco'], ['inaturalist', 'textures', 'openimage_o']
CFG = dict(dit=dict(lat=f'{ROOT}/runs/sx/v/lat', rows={'imagenet': 'u-id', 'id__vflip': 'u-id__vflip', 'id__hflip': 'u-id__hflip', **{k: f'u-ood-{k}' for k in OOD}},
                    shape=(4, 32, 32), trd=f'{ROOT}/runs/sx/v/scores_e1_V1_s%d.npz', ref=dict(trd=(69.36, 85.89), nounit=(68.20, 76.66))),
           edm2=dict(lat=f'{ROOT}/runs/sx/y/y3/lat', rows={'imagenet': 'id', 'id__vflip': 'id__vflip', 'id__hflip': 'id__hflip', **{k: f'ood-{k}' for k in OOD}},
                     shape=(4, 64, 64), trd=f'{ROOT}/runs/sx/y/y3/scores_s%d.npz', ref=dict(trd=(71.39, 91.39), nounit=(67.31, 83.48))))[model]
AA = f'{ROOT}/runs/sx/aa/{model}'; os.makedirs(AA, exist_ok=True)
def lat(name): return np.concatenate([np.load(f'{CFG["lat"]}/{name}_p{i}of2.npy', mmap_mode='r') for i in range(2)])
def pool4(o): o = o.float(); return torch.cat([o.mean((2, 3)), torch.sqrt(torch.clamp(o.var((2, 3), unbiased=False), min=EPS))], 1)      # [B, C, H, W]
def pool3(o): o = o.float(); return torch.cat([o.mean(1), torch.sqrt(torch.clamp(o.var(1, unbiased=False), min=EPS))], 1)                # [B, N, C] image tokens
def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)
class Stop(Exception): pass


if stage == 'extract':
    seed = int(sys.argv[4]); OD = f'{AA}/s{seed}'; os.makedirs(OD, exist_ok=True); store = {}; bank = lat('bank-id'); assert len(bank) == 10000
    probe_i = np.sort(np.random.RandomState(seed).choice(len(bank), 32, replace=False)); g = torch.Generator(device=dev); g.manual_seed(1000003 * seed + 17)
    if model == 'dit':
        from diffusers import DiTTransformer2DModel, DDPMScheduler
        REPO = 'facebook/DiT-XL-2-256'
        net = DiTTransformer2DModel.from_pretrained(REPO, subfolder='transformer', cache_dir=HF).to(dev).eval().requires_grad_(False)
        sch = DDPMScheduler.from_pretrained(REPO, subfolder='scheduler', cache_dir=HF)
        abar = np.asarray(sch.alphas_cumprod.double().numpy(), np.float64); sig_t = np.sqrt((1 - abar) / abar)
        T = int(np.argmin(np.abs(np.log(sig_t) - math.log(SIG)))); S = float(sig_t[T]); A = 1.0 / math.sqrt(1.0 + S * S); NB = len(net.transformer_blocks); assert NB == 28
        SEL = [int(math.floor((j + 0.5) / 13 * NB)) for j in (2, 6, 9)]; assert SEL == [5, 14, 20], SEL
        def mk(b):
            def f(m, inp, o):
                store[b] = pool3(o[0] if isinstance(o, (tuple, list)) else o)
                if b == SEL[-1]: raise Stop()
            return f
        for b in SEL: net.transformer_blocks[b].register_forward_hook(mk(b))
        @torch.no_grad()
        def desc(z, gen):
            store.clear(); eps = torch.randn(z.shape, generator=gen, device=dev); m = len(z)
            try: net(A * (z + S * eps), timestep=torch.full((m,), T, device=dev, dtype=torch.long), class_labels=torch.full((m,), 1000, device=dev, dtype=torch.long))
            except Stop: pass
            return torch.cat([store[b] for b in SEL], 1)
        meta = dict(model=model, seed=seed, lam=LAM, sigma_target=SIG, t=T, sigma=S, hooks=[f'transformer_blocks.{b}' for b in SEL], widths=[2 * int(net.config.num_attention_heads * net.config.attention_head_dim)] * 3,
                    policy='early / middle / late block at the relative depths of the official U-ViT transfer (Appendix E.9)')
    else:
        import dgcore
        den, net = dgcore.load_edm2_pkl(f'{ROOT}/ckpt/edm2-img512-xs-uncond-2147483-0.045.pkl', dev); mods = dict(net.named_modules()); S = SIG
        CAND = [n for n in mods if re.search(r'(^|\.)(enc|dec)\.\d+x\d+_block\d+$', n)]; assert CAND
        region = lambda n: 'enc' if re.search(r'(^|\.)enc\.', n) else 'dec'; raw = {}
        def grab(n):
            def f(m, i, o):
                if isinstance(o, (tuple, list)): o = o[0]
                if torch.is_tensor(o) and o.ndim == 4: raw[n] = o
            return f
        @torch.no_grad()
        def capture(z, names, gen):
            hs = [mods[n].register_forward_hook(grab(n)) for n in names]; raw.clear()
            try: den(z + S * torch.randn(z.shape, generator=gen, device=dev), S)
            finally:
                for h in hs: h.remove()
            return {n: raw[n] for n in names if n in raw}
        xp = torch.from_numpy(np.ascontiguousarray(bank[probe_i])).to(dev)
        out = capture(xp[:2], CAND, g); cand = [n for n in CAND if n in out]; shp = {n: tuple(out[n].shape) for n in cand}
        def order(rg):                                                     # the official _region_structural_order (as code/cfs_extract_x.py)
            idx = [n for n in cand if region(n) == rg]; res = lambda n: shp[n][2]
            if rg == 'enc': pref = [n for n in idx if res(n) > min(res(m) for m in idx)] or list(idx); levels = sorted({res(n) for n in pref})
            else: pref = [n for n in idx if res(n) < max(res(m) for m in idx)] or list(idx); levels = sorted({res(n) for n in pref}, reverse=True)
            o, used = [], set()
            for rr in levels:
                for n in reversed([n for n in pref if res(n) == rr]):
                    if n not in used: o.append(n); used.add(n)
            return o + [n for n in idx if n not in used]
        proxy = lambda n: float(pool4(capture(xp, [n], g)[n]).var(0, unbiased=False).mean())
        SEL, RANK = [], {}
        for rg in ('enc', 'dec'):
            sc = {n: proxy(n) for n in order(rg)[:4]}; RANK[rg] = sorted(sc.items(), key=lambda t: -t[1]); SEL.append(RANK[rg][0][0])
        @torch.no_grad()
        def desc(z, gen):
            o = capture(z, SEL, gen); return torch.cat([pool4(o[n]) for n in SEL], 1)
        meta = dict(model=model, seed=seed, lam=LAM, sigma=S, hooks=SEL, widths=[2 * shp[n][1] for n in SEL], shapes={n: shp[n] for n in SEL},
                    ranking={k: [[n, s, shp[n]] for n, s in v] for k, v in RANK.items()}, n_candidates=len(cand), policy='official sparse_ed_id, 1 encoder + 1 decoder hook')
    log(json.dumps(meta)); json.dump(meta, open(f'{OD}/meta.json', 'w'), indent=1)
    def run(name, L, bs=32):
        fo = f'{OD}/{name}__z.npy'
        if os.path.exists(fo): log('  exists', name); return
        gen = torch.Generator(device=dev); gen.manual_seed(1000003 * seed + zlib.crc32(name.encode())); Z = []
        for i in range(0, len(L), bs):
            d = desc(torch.from_numpy(np.ascontiguousarray(L[i:i + bs])).to(dev), gen); assert torch.isfinite(d).all(); Z.append(d.cpu().numpy())
        save(fo, np.concatenate(Z).astype(np.float32)); log('  ', name, len(L), f'{time.time() - t0:.0f}s')
    run('bank', bank)
    for k, r in CFG['rows'].items(): run(k, lat(r))
    log('SX_AA_EXTRACT_DONE', model, seed, f'{time.time() - t0:.0f}s')

if stage == 'score':
    seed = int(sys.argv[4]); OD = f'{AA}/s{seed}'; meta = json.load(open(f'{OD}/meta.json')); B = torch.from_numpy(np.load(f'{OD}/bank__z.npy')).double().to(dev)
    cut = np.concatenate([[0], np.cumsum(meta['widths'])]); assert cut[-1] == B.shape[1]; slots = [(int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]
    stat = [(B[:, s:e].mean(0), torch.clamp(B[:, s:e].var(0, unbiased=False), min=EPS)) for s, e in slots]
    mu, sd = B.mean(0), torch.clamp(B.std(0, unbiased=False), min=EPS); Bs = ((B - mu) / sd).float(); out = {}
    for k in CFG['rows']:                                                  # in chunks of 1,000 images (the 6,912-dimensional descriptors of the largest DiT row do not fit the GPU at once)
        Zc = np.load(f'{OD}/{k}__z.npy'); dg, kn = [], []
        for i in range(0, len(Zc), 1000):
            Z = torch.from_numpy(Zc[i:i + 1000]).double().to(dev)
            dg.append(torch.stack([((Z[:, s:e] - m) ** 2 / v).mean(1) for (s, e), (m, v) in zip(slots, stat)], 1).mean(1))
            kn.append(torch.cdist(((Z - mu) / sd).float(), Bs).topk(10, dim=1, largest=False).values.mean(1))
        out[f'{k}|cfs'] = (-torch.cat(dg)).cpu().numpy(); out[f'{k}|cfsknn'] = (-torch.cat(kn)).double().cpu().numpy()
    np.savez(f'{OD}/scores.npz', **out); log('SX_AA_SCORE_DONE', model, seed, {k: len(v) for k, v in out.items() if k.endswith('|cfs')})

if stage == 'eval':
    FO = f'{AA}/eval.json'; assert not os.path.exists(FO) and not os.path.exists(FO + '.started'), 'the evaluation runs once'; open(FO + '.started', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    ROWS = ['trd', 'nounit', 'cfs', 'cfsknn']; SC = {}
    for s in SEEDS:
        b = np.load(CFG['trd'] % s); c = np.load(f'{AA}/s{s}/scores.npz')
        for k in ['imagenet', 'id__vflip', 'id__hflip'] + OOD:
            for r in ROWS:
                src = b if r in ('trd', 'nounit') else c
                if f'{k}|{r}' in src.files: SC[(r, s, k)] = torch.from_numpy(np.asarray(src[f'{k}|{r}'], np.float64)).to(dev)
    n = {k: len(SC[('trd', 0, k)]) for k in SETS}; assert all(len(SC[(r, s, k)]) == n[k] for r in ROWS for s in SEEDS for k in SETS), 'the rows are not on the same images'
    def auc(x, y):                                                         # P(ID score > OOD score) + P(tie) / 2, in %
        xs = torch.sort(x).values; lo = torch.searchsorted(xs, y, right=False); hi = torch.searchsorted(xs, y, right=True)
        return 100 * float(((len(x) - hi).double().sum() + 0.5 * (hi - lo).double().sum()) / (len(x) * len(y)))
    fpr = lambda x, y: 100 * float((y >= torch.quantile(x, 0.05)).double().mean())
    m = lambda d, L: float(np.mean([d[k] for k in L])); R = {}
    for r in ROWS:
        pairs = {k: float(np.mean([auc(SC[(r, s, 'imagenet')], SC[(r, s, k)]) for s in SEEDS])) for k in OOD}
        fp = {k: float(np.mean([fpr(SC[(r, s, 'imagenet')], SC[(r, s, k)]) for s in SEEDS])) for k in OOD}
        fl = {k: float(np.mean([auc(SC[(r, s, 'imagenet')], SC[(r, s, k)]) for s in SEEDS])) for k in ('id__vflip', 'id__hflip') if (r, 0, k) in SC}
        R[r] = dict(pairs=pairs, fpr95=fp, near=m(pairs, NEAR), far=m(pairs, FAR), near_fpr95=m(fp, NEAR), far_fpr95=m(fp, FAR), flips=fl)
        log(r, {k: round(v, 2) for k, v in pairs.items()}, 'near', round(R[r]['near'], 2), 'far', round(R[r]['far'], 2), 'FPR95', round(R[r]['near_fpr95'], 1), round(R[r]['far_fpr95'], 1), 'flips', {k: round(v, 1) for k, v in fl.items()})
    chk = {r: [abs(R[r]['near'] - CFG['ref'][r][0]), abs(R[r]['far'] - CFG['ref'][r][1])] for r in ('trd', 'nounit')}; ok = all(v < 0.011 for d in chk.values() for v in d)
    log('code path (the stored rows of the earlier addendum are reproduced):', chk, 'OK' if ok else 'DIFFERENT')
    gq = torch.Generator(device=dev); gq.manual_seed(20261202); D = {}
    for b in range(2000):
        ii = torch.randint(n['imagenet'], (n['imagenet'],), generator=gq, device=dev); jj = {k: torch.randint(n[k], (n[k],), generator=gq, device=dev) for k in OOD}
        A = {r: {k: float(np.mean([auc(SC[(r, s, 'imagenet')][ii], SC[(r, s, k)][jj[k]]) for s in SEEDS])) for k in OOD} for r in ROWS}
        for r in ROWS:
            for nm, L in (('near', NEAR), ('far', FAR)):
                D.setdefault(f'{r} {nm}', []).append(m(A[r], L))
                if r != 'trd': D.setdefault(f'trd - {r} {nm}', []).append(m(A['trd'], L) - m(A[r], L))
        if b % 400 == 0: log('   bootstrap', b, f'{time.time() - t0:.0f}s')
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in D.items()}
    for k in ci:
        if k.startswith('trd - '): log(k, [round(x, 2) for x in ci[k]])
    json.dump(dict(model=model, seeds=SEEDS, n=n, R=R, ci=ci, code_path=dict(diff=chk, ok=ok), meta={s: json.load(open(f'{AA}/s{s}/meta.json')) for s in SEEDS}), open(FO, 'w'), indent=1)
    log('SX_AA_EVAL_DONE', model, f'{time.time() - t0:.0f}s')
