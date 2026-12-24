# sx_ag.py -- PROTOCOL_SX.md, addendum AG: TRD on the benchmark and with the shared diffusion models of published tables.
#   Benchmark (DiffPath, Heng et al. 2024, Table 3; CFS, Rouzoumka et al. 2026, MBE protocol): ID = CIFAR-10, SVHN, CelebA (32x32); OOD = the other two, CIFAR-100 and
#   Textures (DTD) -> 12 pairs per model; the full test sets (10,000 / 26,032 / 19,962 / 10,000 / 5,640 images).
#   Shared models (one model for the three ID data sets):
#     celeba = ckpt/diffpath_celeba32.pt        the CelebA 32x32 model released with DiffPath (improved-diffusion): the model of "DiffPath-6D-CelebA" and of the GEPC table
#     c10    = ckpt/edm-cifar10-32x32-uncond-vp.pkl   EDM, CIFAR-10 (the CIFAR-10 model of the main text): the EDM family of the CIFAR-10-source policy of the CFS paper
#   tag = <id>_by_<model>, id in c10 | svhn | celeba.
#   TRD exactly as in the manuscript (sigma_1 = 0.01, shared noise image of the seed, bank = the 50,000 ID train images of ct_extract_defs.bank_indices in the upright and the
#   transposed orientation, the pass stops at X, d_g from the bank, noise seeds 0-2), under BOTH readout rules, each computed from ID train images only (nested 10,000-image bank,
#   the 5,000 held-out train images of sx_y_lib.view_positions in the eight orientations, noise seed 0, R in sx_y_lib.RS; rule_A_block of code/sx_y_lib.py):
#     main    U = argmax_b max_R of the mean discriminability of the seven symmetries (the rule of the main text)
#     transp  U = argmax_b max_R of the discriminability of the transposition (the rule of addendum AC)
#     X = the last decoder block at twice the resolution of U (the last block if there is none).
#   Comparison methods run here on the same images: CFS (code/cfs_extract_x.py and code/cfs_score.py unchanged; both heads; lambda = 5, the operating point of its paper, and
#   lambda = 7, the value used in the manuscript; fp32; seeds 0-2) and DiffPath-6D (diffpath() of code/baselines.py unchanged; six statistics; GMM grid of the official
#   eval_6d.py as in code/sx_u_bl_eval.py, fitted to the 50,000 bank images of the ID data set).
#   stages: rulefeat <tag> | rule <tag> | feat <tag> <seed> | score <tag> | cfs <tag> <seed> <lam> | dp <model> | dpscore <model> | eval
#           (score and dpscore write per-image scores and compute no AUROC; eval computes every AUROC in ONE run and refuses to run twice)
#   usage: python code/sx_ag.py <gpu|cpu> <stage> [<args>]
import os, sys, json, time, re, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); AG = f'{ROOT}/runs/sx/ag'; stage = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time(); SIG = 0.01; SEEDS = [0, 1, 2]
BB = dict(celeba='iddpm:diffpath_celeba32.pt', c10='edm:edm-cifar10-32x32-uncond-vp.pkl')
TRAIN = dict(c10='cifar10_train', svhn='svhn_train', celeba='celeba_train')
TEST = dict(c10='cifar10_test', svhn='svhn_test', celeba='celeba_test', c100='cifar100_test', dtd='textures')
OOD_OF = {i: [k for k in TEST if k != i] for i in TRAIN}; TAGS = [f'{i}_by_{b}' for b in BB for i in TRAIN]; OWN = dict(c10_by_c10='edmc10', celeba_by_celeba='dpceleba'); LAMS = ['5', '7']
def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)
def exit_of(U, prt, res): cand = [b for b in range(len(prt)) if prt[b] == 'dec' and res[b] == 2 * res[U]]; return cand[-1] if cand else len(prt) - 1
def choose(ABRG, prt, res):
    """ABRG [NB, len(RS), 7] discriminabilities (sx_y_lib.ORI[1:] order) -> both rules"""
    om = ABRG.mean(2); A = om.max(1); TB = ABRG[:, :, 5].max(1); out = {}                      # ORI[1:][5] == 'transp'
    for c, v in (('main', A), ('transp', TB)): U = int(v.argmax()); out[c] = dict(U=U, X=exit_of(U, prt, res), value=float(v[U]))
    return out, A, TB, om.argmax(1)

if stage not in ('eval', 'score', 'dpscore'):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dgcore
    from dgcore import NPY, to_t, TF, shared_noise
    from ct_extract_defs import PATS, bank_indices, part
    from sx_y_lib import ORI, RS, view_positions, own_rows, rule_A_block
    assert ORI[1:][5] == 'transp'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    amp = lambda h: (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
    class Stop(Exception): pass
    def model(dev, bbk, trainset):
        den, net = dgcore.load_model(BB[bbk], dev); mods = dict(net.named_modules()); order, shape, hs = [], {}, []
        def disc(name):
            def h(m, i, o):
                o = o[0] if isinstance(o, (list, tuple)) else o
                if torch.is_tensor(o) and o.ndim == 4: order.append(name); shape[name] = tuple(o.shape[1:])
            return h
        for name in mods:
            if any(re.search(p, name) for p in PATS): hs.append(mods[name].register_forward_hook(disc(name)))
        full = np.load(f'{NPY}/{trainset}.npy', mmap_mode='r')
        with torch.no_grad(): den(to_t(np.array(full[:2], copy=True, order='C'), dev), 0.2)
        for h in hs: h.remove()
        assert len(order) == len(set(order)) and len(order) > 4, len(order); return den, mods, order, shape, full
    def batches(den, xs, idx, pre, seed, store, nkeys, dev, bs=250):
        for i in range(0, len(idx), bs):
            x = to_t(np.ascontiguousarray(np.stack([xs[int(j)] for j in idx[i:i + bs]])), dev); x = x if pre in ('none', 'id') else TF[pre][0](x); store.clear()
            try:
                with torch.no_grad(): den(x + SIG * shared_noise(x.shape[1:], seed, 0, 0, dev), SIG)
            except Stop: pass
            assert len(store) == nkeys, (len(store), nkeys); yield i, len(x)

if stage == 'dp':                                                      # DiffPath statistics of one model: the three ID banks and the five test sets (they do not depend on the ID data set)
    import baselines as BLN
    dev = torch.device(f'cuda:{int(sys.argv[1])}' if torch.cuda.is_available() else 'cpu'); bbk = sys.argv[3]; OD = f'{AG}/dp_{bbk}'; os.makedirs(OD, exist_ok=True); den, net = dgcore.load_model(BB[bbk], dev)
    rows = [[f'train-{i}', TRAIN[i]] for i in TRAIN] + [[f'te-{k}', TEST[k]] for k in TEST]
    for name, data in rows:
        if os.path.exists(f'{OD}/{name}.npz'): continue
        xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); idx = bank_indices(len(xs))[0] if name.startswith('train-') else np.arange(len(xs)); out = {}
        for i in range(0, len(idx), 250):
            st = BLN.diffpath(den, to_t(np.ascontiguousarray(np.stack([xs[int(j)] for j in idx[i:i + 250]])), dev))
            for k, v in st.items(): out.setdefault(k, []).append(v.numpy())
        np.savez(f'{OD}/{name}.tmp.npz', idx=np.asarray(idx, np.int64), dp_sig=np.asarray(BLN.DP_SIG), **{k: np.concatenate(v) for k, v in out.items()}); os.replace(f'{OD}/{name}.tmp.npz', f'{OD}/{name}.npz')
        log('  dp', bbk, name, len(idx), f'{time.time() - t0:.0f}s')
    log('SX_AG_DP_DONE', bbk, f'{time.time() - t0:.0f}s'); sys.exit(0)

if stage in ('rulefeat', 'rule', 'feat', 'cfs', 'score'):
    tag = sys.argv[3]; assert tag in TAGS, tag; idk, bbk = tag.split('_by_'); T = f'{AG}/{tag}'; os.makedirs(T, exist_ok=True)

if stage == 'cfs':
    import runpy, builtins, ct_extract_defs
    HERE = os.path.dirname(os.path.abspath(__file__)); assert os.environ.get('DG_FP16') == '0'; gpu, seed, lam = sys.argv[1], sys.argv[4], sys.argv[5]; assert lam in LAMS
    ct_extract_defs.SPEC[tag] = (BB[bbk], TRAIN[idk], 500); SF = f'{AG}/sets_{tag}.json'
    if not os.path.exists(SF): json.dump([[f'te-{k}', TEST[k], list(range(len(np.load(f'{NPY}/{TEST[k]}.npy', mmap_mode='r')))), 'none'] for k in TEST], open(SF + '.tmp', 'w')); os.replace(SF + '.tmp', SF)
    _open = builtins.open
    def open_(f, *a, **k):
        if isinstance(f, str) and f == f'{dgcore.ROOT}/runs/ok/sets_{tag}.json': f = SF
        return _open(f, *a, **k)
    builtins.open = open_
    sys.argv = ['cfs_extract_x.py', '--tag', tag, '--gpu', gpu, '--seed', seed, '--lam', lam, '--out', f'runs/sx/ag/cfs_l{lam}', '--prefix', 'te-']; runpy.run_path(os.path.join(HERE, 'cfs_extract_x.py'), run_name='__main__')
    builtins.open = _open
    sys.argv = ['cfs_score.py', '--tag', tag, '--gpu', gpu, '--seed', seed, '--run', f'runs/sx/ag/cfs_l{lam}']; runpy.run_path(os.path.join(HERE, 'cfs_score.py'), run_name='__main__')
    log('SX_AG_CFS_DONE', tag, seed, lam, f'{time.time() - t0:.0f}s'); sys.exit(0)

if stage == 'rulefeat':
    dev = torch.device(f'cuda:{int(sys.argv[1])}' if torch.cuda.is_available() else 'cpu'); den, mods, BL, shape, full = model(dev, bbk, TRAIN[idk]); NB = len(BL); store = {}; OD = f'{T}/rule'; os.makedirs(OD, exist_ok=True); assert not os.path.exists(f'{OD}/meta.json')
    def grab(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[('f', i)] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1); store[('z', i)] = amp(o)
        return h
    for i, n in enumerate(BL): mods[n].register_forward_hook(grab(i))
    bidx, small = bank_indices(len(full)); pos = view_positions(len(bidx))
    def allfz(idx, pre):
        Fo = Zo = None
        for i, m in batches(den, full, idx, pre, 0, store, 2 * NB, dev):
            f = torch.cat([store[('f', b)] for b in range(NB)], 1)
            if Fo is None: Fo = np.empty((len(idx), f.shape[1]), np.float16); Zo = np.empty((len(idx), NB), np.float32)
            Fo[i:i + m] = f.half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[('z', b)] for b in range(NB)], 1).cpu().numpy()
        return Fo, Zo
    bf, bz = allfz(bidx[small], 'none'); save(f'{OD}/bank_f.npy', bf); save(f'{OD}/bank_z.npy', bz); D = bf.shape[1]; del bf; log('  rule bank', len(small), 'D', D, f'{time.time() - t0:.0f}s')
    VF = np.lib.format.open_memmap(f'{OD}/views_f.tmp.npy', mode='w+', dtype=np.float16, shape=(len(pos), 8, D)); VZ = np.empty((len(pos), 8, NB), np.float32)
    for v, o in enumerate(ORI): VF[:, v], VZ[:, v] = allfz(bidx[pos], 'none' if o == 'id' else o); log('  rule view', o, f'{time.time() - t0:.0f}s')
    VF.flush(); del VF; os.replace(f'{OD}/views_f.tmp.npy', f'{OD}/views_f.npy'); save(f'{OD}/views_z.npy', VZ); C = [shape[n][0] for n in BL]; off = np.cumsum([0] + [2 * c for c in C]); assert off[-1] == D
    json.dump(dict(blocks=BL, C=C, res=[shape[n][-1] for n in BL], part=[part(n) for n in BL], off=[int(v) for v in off], D=int(D), pos=[int(p) for p in pos], n_train=int(len(full))), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_AG_RULEFEAT_DONE', tag, 'blocks', NB, 'D', D, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    dev = torch.device(f'cuda:{int(sys.argv[1])}' if torch.cuda.is_available() else 'cpu'); OD = f'{T}/rule'; M = json.load(open(f'{OD}/meta.json')); BK = np.load(f'{OD}/bank_f.npy', mmap_mode='r'); VW = np.load(f'{OD}/views_f.npy', mmap_mode='r'); assert not os.path.exists(f'{T}/rule.json')
    BL, res, prt, off = M['blocks'], M['res'], M['part'], M['off']; NB = len(BL); bidx, small = bank_indices(M['n_train']); pos = view_positions(len(bidx)); assert [int(p) for p in pos] == M['pos']; own = own_rows(bidx, small, pos, dev)
    ABRG = np.zeros((NB, len(RS), 7))
    for b in range(NB): sl = slice(off[b], off[b + 1]); ABRG[b] = rule_A_block(np.asarray(BK[:, sl]), np.asarray(VW[:, :, sl]), own, dev)
    R_, A, TB, jo = choose(ABRG, prt, res); chk = None
    if tag in OWN:                                                         # the model of the ID data set itself: the main rule must give the blocks of the test evaluation
        MC = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{OWN[tag]}/ap/meta.json')); chk = dict(stored_U=MC['upright'], stored_X=MC['exit'], U=BL[R_['main']['U']], X=BL[R_['main']['X']], n_blocks=[NB, MC['n_blocks']])
        log('  check against the blocks of the test evaluation:', chk); assert chk['U'] == chk['stored_U'] and chk['X'] == chk['stored_X'] and NB == MC['n_blocks'] and R_['main']['U'] == MC['i_upright'] and R_['main']['X'] == MC['i_exit'], chk
    for c in R_: R_[c].update(U_name=BL[R_[c]['U']], X_name=BL[R_[c]['X']], res_U=res[R_[c]['U']])
    json.dump(dict(tag=tag, main=R_['main'], transp=R_['transp'], same=R_['main']['U'] == R_['transp']['U'], A=A.tolist(), T=TB.tolist(), A_R=[RS[j] for j in jo], A_by_g=[ABRG[b, jo[b]].tolist() for b in range(NB)],
                   check=chk, blocks=BL, res=res, part=prt, C=M['C']), open(f'{T}/rule.json', 'w'), indent=1)
    log('SX_AG_RULE_DONE', tag, '| main U', R_['main']['U'], BL[R_['main']['U']], f"A {R_['main']['value']:.2f} X {R_['main']['X']}", '| transp U', R_['transp']['U'], BL[R_['transp']['U']], f"T {R_['transp']['value']:.2f} X {R_['transp']['X']}",
        '| T at the main block', round(float(TB[R_['main']['U']]), 2), '| A', [round(float(a), 1) for a in A])

if stage == 'feat':
    dev = torch.device(f'cuda:{int(sys.argv[1])}' if torch.cuda.is_available() else 'cpu'); seed = int(sys.argv[4]); RJ = json.load(open(f'{T}/rule.json')); den, mods, BL, shape, full = model(dev, bbk, TRAIN[idk]); assert BL == RJ['blocks']; bidx, _ = bank_indices(len(full))
    for c in ['main'] + ([] if RJ['same'] else ['transp']):
        bu, bx = RJ[c]['U'], RJ[c]['X']; OD = f'{T}/feat_{c}/s{seed}'; os.makedirs(OD, exist_ok=True); store = {}; hs = []; C = shape[BL[bu]][0]
        def rd(i, bu=bu, bx=bx, store=store):
            def h(m, inp, o):
                o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
                if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
                if i == bx: raise Stop()
            return h
        for i in range(bx + 1): hs.append(mods[BL[i]].register_forward_hook(rd(i)))
        def run(xs, idx, pre):
            Fo = np.empty((len(idx), 2 * C), np.float16); Zo = np.empty((len(idx), bx + 1), np.float32)
            for i, m in batches(den, xs, idx, pre, seed, store, bx + 2, dev): Fo[i:i + m] = store['f'].half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
            return Fo, Zo
        if c == 'main' and tag in OWN:                                     # the first 64 bank images (upright, transposed) against the stored bank features of the test evaluation
            CA = f'{ROOT}/runs/sx/nt/feat/s{seed}/{OWN[tag]}'; cf = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:64], np.float32); cz = np.asarray(np.load(f'{CA}/ap/bank.npy', mmap_mode='r')[:64], np.float32); chk = {}
            un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
            for v, pre in ((0, 'id'), (6, 'transp')): f, z = run(full, bidx[:64], pre); chk[pre] = [float(np.abs(un(f.astype(np.float32)) - un(cf[:, v])).max()), float(np.abs(z - cz[:, v]).max())]
            log('  check against the stored bank features (64 images; f unit, z):', chk); assert all(max(v) < 5e-3 for v in chk.values()), chk
        rows = [['bank-id', TRAIN[idk], bidx, 'none'], ['bank-transp', TRAIN[idk], bidx, 'transp']] + [[f'te-{k}', TEST[k], None, 'none'] for k in TEST]
        for name, data, idx, pre in rows:
            fo, zo = f'{OD}/{name}_f.npy', f'{OD}/{name}_z.npy'
            if os.path.exists(fo) and os.path.exists(zo): continue
            xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); idx = np.arange(len(xs)) if idx is None else idx; Fo, Zo = run(xs, idx, pre); save(fo, Fo); save(zo, Zo); log('  feat', c, name, len(idx), f'{time.time() - t0:.0f}s')
        for h in hs: h.remove()
    log('SX_AG_FEAT_DONE', tag, seed, f'{time.time() - t0:.0f}s')

ROWS = ['TRD', 'TRD (transp. rule)', 'no unit', 'f only', 'z only', 'CFS l5', 'CFS-kNN l5', 'CFS l7', 'CFS-kNN l7', 'DiffPath-6D']; KS = list(TEST)

if stage == 'score':                                                       # per-image scores of TRD and its parts on the five test sets (no AUROC)
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sx_y_lib import banks, score_all, tau_median
    dev = torch.device(f'cuda:{int(sys.argv[1])}' if torch.cuda.is_available() else 'cpu'); RJ = json.load(open(f'{T}/rule.json')); INFO = dict(d_g={}, tau={})
    for s in SEEDS:
        FO = f'{T}/scores_s{s}.npz'; out = {}
        if os.path.exists(FO): continue
        for c, rows in (('main', (('TRD', 'trd'), ('no unit', 'nounit'), ('f only', 'fonly'), ('z only', 'zonly'))), ('transp', (('TRD (transp. rule)', 'trd'),))):
            if c == 'transp' and RJ['same']: continue
            ld = lambda n: (np.load(f'{T}/feat_{c}/s{s}/{n}_f.npy'), np.load(f'{T}/feat_{c}/s{s}/{n}_z.npy')); (Fi, Zi), (Ft, Zt) = ld('bank-id'), ld('bank-transp')
            Fb, Zb = np.stack([Fi, Ft], 1), np.stack([Zi, Zt], 1); bf, bz, mu, sd = banks(Fb, Zb, dev); INFO['d_g'][f'{c}{s}'] = [float(bf[2]), float(bz[2])]; INFO['tau'][f'{c}{s}'] = tau_median(Fb, Zb); del Fi, Ft, Zi, Zt, Fb, Zb
            for k in KS:
                sc = score_all(*ld(f'te-{k}'), bf, bz, mu, sd, dev, check=(k == idk))
                for r, v in rows: out[f'{r}|{k}'] = np.asarray(sc[v], np.float64)
            del bf, bz
            if dev.type == 'cuda': torch.cuda.empty_cache()
        np.savez(FO[:-4] + '.tmp.npz', **out); os.replace(FO[:-4] + '.tmp.npz', FO); log('  scored', tag, 'seed', s, f'{time.time() - t0:.0f}s')
        json.dump(INFO, open(f'{T}/score_info_s{s}.json', 'w'))
    log('SX_AG_SCORE_DONE', tag, f'{time.time() - t0:.0f}s')

if stage == 'dpscore':                                                     # DiffPath-6D scores (no AUROC): GMM grid of the official eval_6d.py, as code/sx_u_bl_eval.py
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import GridSearchCV
    bbk = sys.argv[3]; OD = f'{AG}/dp_{bbk}'; dp6 = lambda d: np.column_stack([d['e1'].sum(1), d['e2'].sum(1), d['e3'].sum(1), d['d1'].sum(1), d['d2'].sum(1), d['d3'].sum(1)])
    for i in TRAIN:
        FO = f'{OD}/scores_{i}.npz'
        if os.path.exists(FO): continue
        pipe = Pipeline([('scaler', StandardScaler()), ('GMM', GaussianMixture(random_state=0))])
        g = GridSearchCV(pipe, {'GMM__n_components': [50, 100], 'GMM__covariance_type': ['full', 'tied', 'diag', 'spherical'], 'GMM__max_iter': [200]}, cv=10, n_jobs=int(os.environ.get('SX_AG_JOBS', '5')))
        g.fit(dp6(np.load(f'{OD}/train-{i}.npz'))); est = g.best_estimator_; bp = {k: (v if isinstance(v, str) else int(v)) for k, v in g.best_params_.items()}
        np.savez(FO[:-4] + '.tmp.npz', **{k: est.score_samples(dp6(np.load(f'{OD}/te-{k}.npz'))) for k in KS}); os.replace(FO[:-4] + '.tmp.npz', FO); json.dump(bp, open(f'{OD}/gmm_{i}.json', 'w')); log('  dpscore', bbk, i, bp, f'{time.time() - t0:.0f}s')
    log('SX_AG_DPSCORE_DONE', bbk, f'{time.time() - t0:.0f}s')

if stage == 'eval':
    from scipy.stats import rankdata
    def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
    def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
    FO = f'{AG}/eval.json'; NBOOT = 1000; assert not os.path.exists(FO) and not os.path.exists(FO + '.started'), 'the evaluation of addendum AG runs once'
    RULES = {t: json.load(open(f'{AG}/{t}/rule.json')) for t in TAGS}; BROWS = ['TRD', 'TRD (transp. rule)', 'no unit', 'CFS l5', 'CFS-kNN l5', 'CFS-kNN l7', 'DiffPath-6D']
    for t in TAGS:                                                         # everything must be there before the first AUROC
        for s in SEEDS:
            assert os.path.exists(f'{AG}/{t}/scores_s{s}.npz'), (t, s)
            for lam in LAMS: assert all(os.path.exists(f'{AG}/cfs_l{lam}/s{s}/{t}/te-{k}__scores.npz') for k in KS), (t, s, lam)
    for b in BB: assert all(os.path.exists(f'{AG}/dp_{b}/scores_{i}.npz') for i in TRAIN), b
    S = {}; INFO = {}                                                      # S[tag][row][seed][set] = ID-high scores of the full test set
    for t in TAGS:
        idk, bbk = t.split('_by_'); S[t] = {r: {} for r in ROWS}; INFO[t] = dict(d_g={}, tau={})
        for s in SEEDS:
            Z = np.load(f'{AG}/{t}/scores_s{s}.npz'); I = json.load(open(f'{AG}/{t}/score_info_s{s}.json')); INFO[t]['d_g'].update(I['d_g']); INFO[t]['tau'].update(I['tau'])
            for r in ('TRD', 'no unit', 'f only', 'z only'): S[t][r][s] = {k: Z[f'{r}|{k}'] for k in KS}
            S[t]['TRD (transp. rule)'][s] = S[t]['TRD'][s] if RULES[t]['same'] else {k: Z[f'TRD (transp. rule)|{k}'] for k in KS}
            for lam in LAMS:
                C = {k: np.load(f'{AG}/cfs_l{lam}/s{s}/{t}/te-{k}__scores.npz') for k in KS}; assert all(len(C[k]['knn']) == len(S[t]['TRD'][s][k]) for k in KS), (t, s, lam)
                S[t][f'CFS l{lam}'][s] = {k: np.asarray(C[k]['diag'], np.float64) for k in KS}; S[t][f'CFS-kNN l{lam}'][s] = {k: np.asarray(C[k]['knn'], np.float64) for k in KS}
        Z = np.load(f'{AG}/dp_{bbk}/scores_{idk}.npz'); S[t]['DiffPath-6D'][0] = {k: Z[k] for k in KS}; INFO[t]['gmm'] = json.load(open(f'{AG}/dp_{bbk}/gmm_{idk}.json')); INFO[t]['n'] = {k: int(len(S[t]['TRD'][0][k])) for k in KS}
        assert all(len(S[t][r][s][k]) == INFO[t]['n'][k] and np.isfinite(S[t][r][s][k]).all() for r in ROWS for s in S[t][r] for k in KS), t
    open(FO + '.started', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    def prep(x, y): o = np.argsort(y, kind='stable'); ys = y[o]; return o, np.searchsorted(ys, x, 'left'), np.searchsorted(ys, x, 'right')
    def wauc(pre, w, v): o, lo, hi = pre; cv = np.concatenate([[0.0], np.cumsum(v[o])]); return 100 * float((w * (cv[lo] + cv[hi])).sum() / (2.0 * w.sum() * v.sum()))
    PAIRS = [(i, o) for i in TRAIN for o in OOD_OF[i]]; keys = [f'{i}>{o}' for i, o in PAIRS]; k9 = [k for k in keys if not k.endswith('>dtd')]; RES = {}; ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for b in BB:
        P = {r: {} for r in ROWS}; FP = {r: {} for r in ROWS}; PRE = {}
        for i, o in PAIRS:
            t = f'{i}_by_{b}'
            for r in ROWS:
                P[r][f'{i}>{o}'] = float(np.mean([auc(S[t][r][s][i], S[t][r][s][o]) for s in S[t][r]])); FP[r][f'{i}>{o}'] = float(np.mean([fpr95(S[t][r][s][i], S[t][r][s][o]) for s in S[t][r]]))
                if r in BROWS: PRE[(r, i, o)] = [prep(S[t][r][s][i], S[t][r][s][o]) for s in S[t][r]]
            one = np.ones(INFO[t]['n'][i]), np.ones(INFO[t]['n'][o]); assert abs(np.mean([wauc(q, *one) for q in PRE[('TRD', i, o)]]) - P['TRD'][f'{i}>{o}']) < 1e-8
        mean = {r: float(np.mean([P[r][k] for k in keys])) for r in ROWS}; mean9 = {r: float(np.mean([P[r][k] for k in k9])) for r in ROWS}; worst = {r: float(np.mean([min(P[r][f'{i}>{o}'] for o in OOD_OF[i]) for i in TRAIN])) for r in ROWS}
        rng = np.random.RandomState(20261204); n = INFO[f'c10_by_{b}']['n']; D = {r: np.zeros(NBOOT) for r in BROWS}
        for j in range(NBOOT):                                             # every test set is resampled once per draw (counts) and used in all its pairs, rows and seeds
            W = {k: np.bincount(rng.randint(0, n[k], n[k]), minlength=n[k]).astype(np.float64) for k in KS}
            for r in BROWS: D[r][j] = np.mean([np.mean([wauc(q, W[i], W[o]) for q in PRE[(r, i, o)]]) for i, o in PAIRS])
        RES[b] = dict(pairs=P, fpr=FP, mean=mean, mean9=mean9, mean_worst=worst, fpr_mean={r: float(np.mean([FP[r][k] for k in keys])) for r in ROWS}, ci={r: ci(D[r]) for r in BROWS},
                      diff={r: [mean['TRD'] - mean[r]] + ci(D['TRD'] - D[r]) for r in BROWS if r != 'TRD'}, n_boot=NBOOT)
        log(f'== model {b}: 12 pairs', keys)
        for r in ROWS: log(f'{r:22s}', ' '.join(f'{P[r][k]:5.1f}' for k in keys), f'| mean {mean[r]:.2f} | 9 pairs {mean9[r]:.2f} | worst {worst[r]:.2f}', '' if r not in RES[b]['diff'] else f"| TRD - row {RES[b]['diff'][r][0]:+.2f} [{RES[b]['diff'][r][1]:.2f}, {RES[b]['diff'][r][2]:.2f}]")
    OUT = dict(seeds=SEEDS, tags=TAGS, pairs=keys, rules={t: {c: RULES[t][c] for c in ('main', 'transp', 'same', 'check')} for t in TAGS}, info=INFO, res=RES)
    s_ = json.dumps(OUT, separators=(',', ':'), ensure_ascii=True); open(FO, 'w').write(s_); log('MD5 eval', hashlib.md5(s_.encode()).hexdigest(), len(s_)); log('SX_AG_EVAL_DONE', f'{time.time() - t0:.0f}s')
