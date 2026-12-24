# sx_ai.py -- PROTOCOL_SX.md, addendum AI (registered 2026-12-06T05:58:23Z): five redraws of the splits.
#   part 1: the protocol of the manuscript (the 51 pairs of testd, the models of the five ID data sets): new evaluation images (500 per data file) and new banks of svhn / celeba / fmnist.
#   part 2: the benchmark of published tables (addendum AG): new banks of SVHN and CelebA with the two shared models; complete test sets; CFS at lambda = 7.
#   part 3: the noise seeds of AG (stored scores; no new run).
#   stages:  sets                               (no image is read)
#            feat <gpu> <tag> <r> <seed>         part 1, TRD features (the pass of code/sx_t_extract.py)
#            cfs <gpu> <tag> <r> <seed>          part 1, CFS lambda 7 (code/e11_cfs_extract.py and code/cfs_score.py, only inputs / outputs redirected)
#            pubfeat <gpu> <tag> <r> <seed>      part 2, TRD bank features (the pass of code/sx_ag.py feat)
#            pubcfs <gpu> <tag> <r> <seed>       part 2, CFS lambda 7 bank descriptors (code/cfs_extract_x.py, only inputs / outputs redirected) and heads (code/cfs_score.py)
#            pubscore <gpu> <tag> <r>            part 2, TRD scores of the complete test sets (code/sx_y_lib.py banks / score_all, as code/sx_ag.py score)
#            evalcheck <gpu>                     the code-path checks of eval only (stored testd and AG numbers; no AUROC of a redraw)
#            eval <gpu>                          ONE run (it refuses to run twice): the checks, then every AUROC of the redraws -> runs/sx/ai/eval_pairs.json, eval.json
#            summary                             eval.json again from eval_pairs.json (no AUROC is computed)
#   usage: python code/sx_ai.py <stage> [<args>]
import os, sys, json, time, zlib, glob, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); AI = f'{ROOT}/runs/sx/ai'; AG = f'{ROOT}/runs/sx/ag'; NPY = f'{ROOT}/data/npy'; HERE = os.path.dirname(os.path.abspath(__file__))
log = lambda *s: print(*s, flush=True); t0 = time.time(); stage = sys.argv[1]
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; RS_ = [1, 2, 3, 4, 5]; SEEDS = [0, 1, 2]; NEVAL = 500; NBANK = 50000
DEVP = ('sel', 'devall', 'fresh', 'val2', 'cal')
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
BB = dict(celeba='iddpm:diffpath_celeba32.pt', c10='edm:edm-cifar10-32x32-uncond-vp.pkl')                      # as code/sx_ag.py
TRAIN = dict(c10='cifar10_train', svhn='svhn_train', celeba='celeba_train')
TEST = dict(c10='cifar10_test', svhn='svhn_test', celeba='celeba_test', c100='cifar100_test', dtd='textures'); KS = list(TEST)
OOD_OF = {i: [k for k in TEST if k != i] for i in TRAIN}; PTAGS = [f'{i}_by_{b}' for b in BB for i in TRAIN]; PRED = [t for t in PTAGS if not t.startswith('c10_')]
def sd_of(r, name): return (20261206 + 1000 * r + zlib.crc32(name.encode())) % 2 ** 32
def banks_of(r): return {b: np.asarray(v, np.int64) for b, v in json.load(open(f'{AI}/sets/r{r}/banks.json')).items()}
def where_in(stored, bank):                                                     # positions of the bank images in the (sorted) stored bank; inb: present there
    pos = np.minimum(np.searchsorted(stored, bank), len(stored) - 1); return pos, stored[pos] == bank

# ------------------------------------------------------------------------------------------------------------------------------------------------ sets
if stage == 'sets':
    sys.path.insert(0, HERE)
    from ct_extract_defs import SPEC, bank_indices
    assert not os.path.exists(f'{AI}/sets/sets_info.json'), 'the sets exist already'
    dev, nfiles = {}, 0
    for f in sorted(set(glob.glob(f'{ROOT}/runs/**/sets*.json', recursive=True))):
        if f.startswith(AI + '/'): continue
        try: rows = json.load(open(f))
        except Exception: continue
        if not isinstance(rows, list): continue
        nfiles += 1
        for r in rows:
            if isinstance(r, list) and len(r) >= 4 and isinstance(r[2], list) and str(r[0]).split('-')[0] in DEVP: dev.setdefault(r[1], set()).update(int(i) for i in r[2])
    T = {t: json.load(open(f'{ROOT}/runs/sx/t/sets_{t}.json')) for t in TAGS}; assert sum(len(v) for v in T.values()) == 61
    files = sorted({r[1] for t in TAGS for r in T[t]}); assert len(files) == 27, len(files)
    testd = {}
    for t in TAGS:
        for n, d, idx, pre in T[t]: assert testd.setdefault(d, sorted(idx)) == sorted(idx), d            # one draw per file in testd
    trains = sorted({SPEC[t][1] for t in TAGS}); N = {d: int(np.load(f'{NPY}/{d}.npy', mmap_mode='r').shape[0]) for d in files + trains}
    stored = {b: bank_indices(N[b])[0] for b in trains}; pools = {}
    for d in files: pools[d] = np.array(sorted(set(range(N[d])) - dev.get(d, set())), np.int64); assert len(pools[d]) >= NEVAL, d
    INFO = dict(files_scanned=nfiles, dev_prefixes=list(DEVP), pool={d: dict(n=N[d], dev=len(dev.get(d, ())), pool=int(len(pools[d]))) for d in files}, redraws={})
    for r in RS_:
        OD = f'{AI}/sets/r{r}'; os.makedirs(OD, exist_ok=True); draw, banks, info = {}, {}, dict(eval={}, bank={})
        for d in files:
            draw[d] = np.sort(np.random.RandomState(sd_of(r, d)).choice(pools[d], NEVAL, replace=False)); s_ = set(draw[d].tolist())
            assert len(s_) == NEVAL and not (s_ & dev.get(d, set())); info['eval'][d] = dict(in_testd=len(s_ & set(testd[d])))
        for b in trains:
            banks[b] = np.sort(np.random.RandomState(sd_of(r, b)).choice(N[b], NBANK, replace=False)) if N[b] > NBANK else stored[b]
            assert len(set(banks[b].tolist())) == len(banks[b]); info['bank'][b] = dict(n=int(len(banks[b])), of=N[b], redrawn=bool(N[b] > NBANK), in_stored_bank=int(where_in(stored[b], banks[b])[1].sum()))
        json.dump({b: v.tolist() for b, v in banks.items()}, open(f'{OD}/banks.json', 'w'))
        for t in TAGS:
            rows = [[f'ai{r}-' + n[len('testd-'):], d, draw[d].tolist(), pre] for n, d, idx, pre in T[t]]; assert all(n.startswith('testd-') for n, *_ in T[t])
            json.dump(rows, open(f'{OD}/sets_{t}.json', 'w'))
        INFO['redraws'][r] = info
        log('redraw', r, '| bank images also in the stored bank:', {b: f"{info['bank'][b]['in_stored_bank']}/{info['bank'][b]['n']}" for b in trains},
            '| evaluation images also in testd (mean per file):', round(float(np.mean([v['in_testd'] for v in info['eval'].values()])), 1))
    INFO['md5'] = {os.path.relpath(f, AI): hashlib.md5(open(f, 'rb').read()).hexdigest() for f in sorted(glob.glob(f'{AI}/sets/r*/*.json'))}
    json.dump(INFO, open(f'{AI}/sets/sets_info.json', 'w'), indent=1); log('pools', {d: v['pool'] for d, v in INFO['pool'].items()}); log('SX_AI_SETS_DONE', nfiles, 'sets files scanned', f'{time.time() - t0:.0f}s')

# ------------------------------------------------------------------------------------------------------------------------------------------------ part 1: TRD features
if stage == 'feat':
    import re, torch
    sys.path.insert(0, HERE)
    import dgcore
    from dgcore import to_t, TF, shared_noise
    from ct_extract_defs import SPEC, PATS, bank_indices, part
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    gpu, tag, r, seed = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); assert tag in TAGS and r in RS_ and seed in SEEDS
    dev = torch.device(f'cuda:{gpu}'); spec, bankset, bs = SPEC[tag]; bs = min(bs, 250)
    CA = f'{ROOT}/runs/sx/nt/feat/s{seed}/{tag}'; MC = json.load(open(f'{CA}/ap/meta.json')); OD = f'{AI}/main/r{r}/feat/s{seed}/{tag}'
    if os.path.exists(f'{OD}/meta.json'): log('done already', tag, r, seed); sys.exit(0)
    os.makedirs(f'{OD}/tv', exist_ok=True); os.makedirs(f'{OD}/ap', exist_ok=True)
    den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); order, shape, hs = [], {}, []          # from here to run(): code/sx_t_extract.py
    def disc(name):
        def h(m, i, o):
            o = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(o) and o.ndim == 4: order.append(name); shape[name] = tuple(o.shape[1:])
        return h
    for name in mods:
        if any(re.search(p, name) for p in PATS): hs.append(mods[name].register_forward_hook(disc(name)))
    full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r')
    with torch.no_grad(): den(to_t(np.array(full[:2], copy=True, order='C'), dev), 0.2)
    for h in hs: h.remove()
    assert len(order) == len(set(order)) == MC['n_blocks'], (len(order), MC['n_blocks'])
    bu = order.index(MC['upright']); bx = order.index(MC['exit']); assert bu == MC['i_upright'] and bx == MC['i_exit'] and part(order[bx]) == 'dec' and shape[order[bx]][-1] == 2 * shape[order[bu]][-1]
    assert order[bu] == json.load(open(f'{ROOT}/runs/knorm/up/s{seed}/{tag}/meta.json'))['name']; C = shape[order[bu]][0]; nb = bx + 1; store = {}
    class Stop(Exception): pass
    def rd(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mean = o.mean((2, 3))
            store[i] = (o - mean[:, :, None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if i == bu: store['f'] = torch.cat([mean, o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(nb): mods[order[i]].register_forward_hook(rd(i))
    @torch.no_grad()
    def feats(x):
        store.clear(); eps = shared_noise(x.shape[1:], seed, 0, 0, dev)
        try: den(x + 0.01 * eps, 0.01)
        except Stop: pass
        assert len(store) == nb + 1, len(store)
        return store['f'].half().cpu().numpy(), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy()
    def run(data, idx, pre):
        idx = np.asarray(idx, np.int64); Fo = np.empty((len(idx), 2 * C), np.float16); Zo = np.empty((len(idx), nb), np.float32)
        for i in range(0, len(idx), bs):
            x = to_t(np.ascontiguousarray(np.stack([data[j] for j in idx[i:i + bs]])), dev); f, z = feats(x if pre in ('none', 'id') else TF[pre][0](x)); Fo[i:i + len(x)] = f; Zo[i:i + len(x)] = z
        return Fo, Zo
    bidx, _ = bank_indices(len(full)); k = 64; chk = {}; un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
    U8 = np.load(f'{CA}/union.npy', mmap_mode='r'); A8 = np.load(f'{CA}/ap/bank.npy', mmap_mode='r'); assert U8.shape == (len(bidx), 8, 2 * C) and A8.shape == (len(bidx), 8, nb), (U8.shape, A8.shape)
    cf = np.asarray(U8[:k], np.float32); cz = np.asarray(A8[:k], np.float32)
    for v, pre in ((0, 'id'), (6, 'transp')):
        f, z = run(full, bidx[:k], pre); chk[pre] = dict(f_unit_max_abs=float(np.abs(un(f.astype(np.float32)) - un(cf[:, v])).max()), z_max_abs=float(np.abs(z - cz[:, v]).max()))
    log(tag, 'r', r, 'seed', seed, 'check against the stored bank (64 images, upright and transposed):', chk); assert all(c['f_unit_max_abs'] < 5e-3 and c['z_max_abs'] < 5e-3 for c in chk.values()), chk
    bank = banks_of(r)[bankset]
    if np.array_equal(bank, bidx): src = 'stored'                                                 # cifar10_train, in64_imagenet_train10: the complete training file, as in the manuscript
    else:
        pos, inb = where_in(bidx, bank); new = bank[~inb]; BF = np.empty((len(bank), 2, 2 * C), np.float16); BZ = np.empty((len(bank), 2, nb), np.float32)
        BF[inb] = np.asarray(U8[pos[inb]])[:, [0, 6]]; BZ[inb] = np.asarray(A8[pos[inb]])[:, [0, 6]]
        for v, pre in ((0, 'id'), (1, 'transp')): f, z = run(full, new, pre); BF[~inb, v] = f; BZ[~inb, v] = z
        np.save(f'{OD}/bank_f.npy', BF); np.save(f'{OD}/bank_z.npy', BZ); np.save(f'{OD}/bank_idx.npy', bank); src = dict(reused=int(inb.sum()), computed=int((~inb).sum()))
        log('  bank', src, f'{time.time() - t0:.0f}s')
    rows = json.load(open(f'{AI}/sets/r{r}/sets_{tag}.json')); n_img = 0
    for name, data, idx, pre in rows:
        assert name.startswith(f'ai{r}-'); f, z = run(np.load(f'{NPY}/{data}.npy', mmap_mode='r'), idx, pre)
        np.save(f'{OD}/tv/{name}.npy', f[:, None]); np.save(f'{OD}/ap/{name}.npy', z); n_img += len(idx)
    json.dump(dict(tag=tag, r=r, seed=seed, upright=order[bu], i_upright=bu, exit=order[bx], i_exit=bx, n_profile=nb, n_blocks=len(order), C=C, bank=src, sets=[w[0] for w in rows], check=chk, batch=bs,
                   seconds=time.time() - t0), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_AI_FEAT_DONE', tag, r, seed, len(rows), 'sets', n_img, 'images', f'{time.time() - t0:.0f}s')

# ------------------------------------------------------------------------------------------------------------------------------------------------ CFS (parts 1 and 2)
def cfs_redirect(P, R, argv):                    # run a frozen CFS script with only its inputs / outputs replaced (as code/sx_t_cfs.py)
    src = open(P).read()
    for a_, b_ in R: assert src.count(a_) == 1, a_; src = src.replace(a_, b_)
    sys.argv = argv; exec(compile(src, P, 'exec'), {'__file__': P, '__name__': '__main__'})
BANKLINE = "run(bank_all[bidx], bidx, 'none', 'bank'); print(a.tag, 'bank', len(bidx), f'{time.time() - t0:.0f}s', flush=True)"
def cfs_bank(od_, src_, bank, xname):            # bank descriptors of the redraw: rows of the stored bank where present, the computed ones (xname) for the others
    old = np.load(f'{src_}/bank__idx.npy'); pos, inb = where_in(old, bank); Zs = np.load(f'{src_}/bank__z.npy', mmap_mode='r')
    assert np.array_equal(np.load(f'{od_}/{xname}__idx.npy'), bank[~inb]); Zn = np.load(f'{od_}/{xname}__z.npy')
    B = np.empty((len(bank), Zs.shape[1]), np.float32); B[inb] = np.asarray(Zs[pos[inb]]); B[~inb] = Zn
    np.save(f'{od_}/bank__z.npy', B); np.save(f'{od_}/bank__idx.npy', bank); os.makedirs(f'{od_}/xbank', exist_ok=True)
    for s_ in ('__z.npy', '__idx.npy'): os.replace(f'{od_}/{xname}{s_}', f'{od_}/xbank/{xname}{s_}')      # cfs_score.py scores every *__z.npy of the directory
    return dict(reused=int(inb.sum()), computed=int((~inb).sum()))

if stage == 'cfs':
    import shutil
    sys.path.insert(0, HERE)
    from ct_extract_defs import SPEC
    assert os.environ.get('DG_FP16') == '0'
    gpu, tag, r, seed = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); assert tag in TAGS and r in RS_ and seed in SEEDS; bankset = SPEC[tag][1]
    src_ = f'{ROOT}/runs/sx/cfs_l7/s{seed}/{tag}'; RUN = f'runs/sx/ai/main/r{r}/cfs_l7'; od_ = f'{ROOT}/{RUN}/s{seed}/{tag}'
    if os.path.exists(f'{od_}/done.json'): log('done already', tag, r, seed); sys.exit(0)
    os.makedirs(od_, exist_ok=True); shutil.copy(f'{src_}/meta.json', f'{od_}/meta.json')                       # e11_cfs_extract.py asserts these hooks
    bank = banks_of(r)[bankset]; old = np.load(f'{src_}/bank__idx.npy'); rows = json.load(open(f'{AI}/sets/r{r}/sets_{tag}.json')); same = np.array_equal(bank, old); xname = f'ai{r}x-bank'
    if same:
        for f_ in ('bank__z.npy', 'bank__idx.npy'):
            if not os.path.exists(f'{od_}/{f_}'): os.symlink(f'{src_}/{f_}', f'{od_}/{f_}')
    else: rows = rows + [[xname, bankset, bank[~where_in(old, bank)[1]].tolist(), 'none']]
    SF = f'{AI}/main/r{r}/cfs_sets_{tag}_s{seed}.json'; json.dump(rows, open(SF, 'w'))
    cfs_redirect(os.path.join(HERE, 'e11_cfs_extract.py'), [("json.load(open(f'{ROOT}/runs/e11/sets_{a.tag}.json'))", f"json.load(open('{SF}'))"), (BANKLINE, 'pass')],
                 ['e11_cfs_extract.py', '--tag', tag, '--gpu', str(gpu), '--seed', str(seed), '--lam', '7', '--out', RUN, '--prefix', f'ai{r}-,ai{r}x-'])
    info = 'stored' if same else cfs_bank(od_, src_, bank, xname)
    cfs_redirect(os.path.join(HERE, 'cfs_score.py'), [], ['cfs_score.py', '--tag', tag, '--gpu', str(gpu), '--seed', str(seed), '--run', RUN])
    for name, *_ in json.load(open(f'{AI}/sets/r{r}/sets_{tag}.json')): assert os.path.exists(f'{od_}/{name}__scores.npz'), name
    json.dump(dict(tag=tag, r=r, seed=seed, bank=info, seconds=time.time() - t0), open(f'{od_}/done.json', 'w')); log('SX_AI_CFS_DONE', tag, r, seed, info, f'{time.time() - t0:.0f}s')

if stage == 'pubcfs':
    sys.path.insert(0, HERE)
    import ct_extract_defs
    assert os.environ.get('DG_FP16') == '0'
    gpu, tag, r, seed = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); assert tag in PRED and r in RS_ and seed in SEEDS; idk, bbk = tag.split('_by_')
    src_ = f'{AG}/cfs_l7/s{seed}/{tag}'; RUN = f'runs/sx/ai/pub/r{r}/cfs_l7'; od_ = f'{ROOT}/{RUN}/s{seed}/{tag}'
    if os.path.exists(f'{od_}/done.json'): log('done already', tag, r, seed); sys.exit(0)
    PBS = int(os.environ.get('AI_PUB_BS', '500')); os.makedirs(od_, exist_ok=True); ct_extract_defs.SPEC[tag] = (BB[bbk], TRAIN[idk], PBS)   # as code/sx_ag.py cfs (batch 500 there)
    bank = banks_of(r)[TRAIN[idk]]; old = np.load(f'{src_}/bank__idx.npy'); xname = f'ai{r}x-bank'; SF = f'{AI}/pub/r{r}/cfs_sets_{tag}_s{seed}.json'
    os.makedirs(os.path.dirname(SF), exist_ok=True); json.dump([[xname, TRAIN[idk], bank[~where_in(old, bank)[1]].tolist(), 'none']], open(SF, 'w'))
    cfs_redirect(os.path.join(HERE, 'cfs_extract_x.py'), [("json.load(open(f'{ROOT}/runs/ok/sets_{a.tag}.json'))", f"json.load(open('{SF}'))"), (BANKLINE, 'pass')],
                 ['cfs_extract_x.py', '--tag', tag, '--gpu', str(gpu), '--seed', str(seed), '--lam', '7', '--out', RUN, '--prefix', f'ai{r}x-'])
    M, M0 = json.load(open(f'{od_}/meta.json')), json.load(open(f'{src_}/meta.json'))
    assert M['hooks'] == M0['hooks'] and abs(M['lam'] - M0['lam']) < 1e-9 and str(M['fp16']) == str(M0['fp16']), (M['hooks'], M0['hooks'])
    info = cfs_bank(od_, src_, bank, xname)
    for k in KS:                                                                                                   # the stored test-set descriptors of AG (same images, model, hooks, noise)
        for s_ in ('__z.npy', '__idx.npy'):
            if not os.path.exists(f'{od_}/te-{k}{s_}'): os.symlink(f'{src_}/te-{k}{s_}', f'{od_}/te-{k}{s_}')
    cfs_redirect(os.path.join(HERE, 'cfs_score.py'), [], ['cfs_score.py', '--tag', tag, '--gpu', str(gpu), '--seed', str(seed), '--run', RUN])
    assert all(os.path.exists(f'{od_}/te-{k}__scores.npz') for k in KS)
    json.dump(dict(tag=tag, r=r, seed=seed, bank=info, hooks=M['hooks'], batch=PBS, seconds=time.time() - t0), open(f'{od_}/done.json', 'w')); log('SX_AI_PUBCFS_DONE', tag, r, seed, info, 'batch', PBS, f'{time.time() - t0:.0f}s')

# ------------------------------------------------------------------------------------------------------------------------------------------------ part 2: TRD
if stage == 'pubfeat':
    import re, torch
    sys.path.insert(0, HERE)
    import dgcore
    from dgcore import to_t, TF, shared_noise
    from ct_extract_defs import PATS, bank_indices
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    gpu, tag, r, seed = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); assert tag in PRED and r in RS_ and seed in SEEDS; idk, bbk = tag.split('_by_')
    dev = torch.device(f'cuda:{gpu}'); RJ = json.load(open(f'{AG}/{tag}/rule.json')); OD = f'{AI}/pub/r{r}/{tag}/s{seed}'; SA = f'{AG}/{tag}/feat_main/s{seed}'
    if os.path.exists(f'{OD}/meta.json'): log('done already', tag, r, seed); sys.exit(0)
    os.makedirs(OD, exist_ok=True)
    den, net = dgcore.load_model(BB[bbk], dev); mods = dict(net.named_modules()); order, shape, hs = [], {}, []         # model() and feat of code/sx_ag.py
    def disc(name):
        def h(m, i, o):
            o = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(o) and o.ndim == 4: order.append(name); shape[name] = tuple(o.shape[1:])
        return h
    for name in mods:
        if any(re.search(p, name) for p in PATS): hs.append(mods[name].register_forward_hook(disc(name)))
    full = np.load(f'{NPY}/{TRAIN[idk]}.npy', mmap_mode='r')
    with torch.no_grad(): den(to_t(np.array(full[:2], copy=True, order='C'), dev), 0.2)
    for h in hs: h.remove()
    BL = order; assert len(BL) == len(set(BL)) and BL == RJ['blocks']; bu, bx = RJ['main']['U'], RJ['main']['X']; C = shape[BL[bu]][0]; store = {}
    amp = lambda h: (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
    class Stop(Exception): pass
    def rd(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(bx + 1): mods[BL[i]].register_forward_hook(rd(i))
    def run(xs, idx, pre, bs=250):
        Fo = np.empty((len(idx), 2 * C), np.float16); Zo = np.empty((len(idx), bx + 1), np.float32)
        for i in range(0, len(idx), bs):
            x = to_t(np.ascontiguousarray(np.stack([xs[int(j)] for j in idx[i:i + bs]])), dev); x = x if pre in ('none', 'id') else TF[pre][0](x); store.clear()
            try:
                with torch.no_grad(): den(x + 0.01 * shared_noise(x.shape[1:], seed, 0, 0, dev), 0.01)
            except Stop: pass
            assert len(store) == bx + 2, (len(store), bx + 2); Fo[i:i + len(x)] = store['f'].half().cpu().numpy(); Zo[i:i + len(x)] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
        return Fo, Zo
    bidx, _ = bank_indices(len(full)); un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True); chk = {}
    for nm, pre in (('bank-id', 'id'), ('bank-transp', 'transp')):                                                  # the first 64 bank images against the stored bank features of AG
        f, z = run(full, bidx[:64], pre); cf = np.asarray(np.load(f'{SA}/{nm}_f.npy', mmap_mode='r')[:64], np.float32); cz = np.asarray(np.load(f'{SA}/{nm}_z.npy', mmap_mode='r')[:64], np.float32)
        chk[pre] = [float(np.abs(un(f.astype(np.float32)) - un(cf)).max()), float(np.abs(z - cz).max())]
    log(tag, 'r', r, 'seed', seed, 'check against the stored bank features of AG (64 images; f unit, z):', chk); assert all(max(v) < 5e-3 for v in chk.values()), chk
    bank = banks_of(r)[TRAIN[idk]]; pos, inb = where_in(bidx, bank); new = bank[~inb]; BF = np.empty((len(bank), 2, 2 * C), np.float16); BZ = np.empty((len(bank), 2, bx + 1), np.float32)
    for v, nm, pre in ((0, 'bank-id', 'id'), (1, 'bank-transp', 'transp')):
        SF_, SZ_ = np.load(f'{SA}/{nm}_f.npy', mmap_mode='r'), np.load(f'{SA}/{nm}_z.npy', mmap_mode='r'); assert SF_.shape == (len(bidx), 2 * C) and SZ_.shape == (len(bidx), bx + 1)
        BF[inb, v] = np.asarray(SF_[pos[inb]]); BZ[inb, v] = np.asarray(SZ_[pos[inb]]); f, z = run(full, new, pre); BF[~inb, v] = f; BZ[~inb, v] = z
    np.save(f'{OD}/bank_f.npy', BF); np.save(f'{OD}/bank_z.npy', BZ); np.save(f'{OD}/bank_idx.npy', bank)
    json.dump(dict(tag=tag, r=r, seed=seed, U=BL[bu], X=BL[bx], C=C, bank=dict(reused=int(inb.sum()), computed=int((~inb).sum())), check=chk, seconds=time.time() - t0), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_AI_PUBFEAT_DONE', tag, r, seed, dict(reused=int(inb.sum()), computed=int((~inb).sum())), f'{time.time() - t0:.0f}s')

if stage == 'pubscore':
    import torch
    sys.path.insert(0, HERE)
    from sx_y_lib import banks, score_all, tau_median
    gpu, tag, r = int(sys.argv[2]), sys.argv[3], int(sys.argv[4]); assert tag in PRED and r in RS_; idk = tag.split('_by_')[0]; dev = torch.device(f'cuda:{gpu}'); T = f'{AI}/pub/r{r}/{tag}'; INFO = dict(d_g={}, tau={})
    for s in SEEDS:
        FO = f'{T}/scores_s{s}.npz'
        if os.path.exists(FO): continue
        assert json.load(open(f'{T}/s{s}/meta.json'))['r'] == r; Fb, Zb = np.load(f'{T}/s{s}/bank_f.npy'), np.load(f'{T}/s{s}/bank_z.npy'); bf, bz, mu, sd = banks(Fb, Zb, dev)
        INFO['d_g'][s] = [float(bf[2]), float(bz[2])]; INFO['tau'][s] = tau_median(Fb, Zb); out = {}; SA = f'{AG}/{tag}/feat_main/s{s}'
        for k in KS:
            sc = score_all(np.load(f'{SA}/te-{k}_f.npy'), np.load(f'{SA}/te-{k}_z.npy'), bf, bz, mu, sd, dev, check=(k == idk))
            out[f'TRD|{k}'] = np.asarray(sc['trd'], np.float64); out[f'no unit|{k}'] = np.asarray(sc['nounit'], np.float64)
        np.savez(FO[:-4] + '.tmp.npz', **out); os.replace(FO[:-4] + '.tmp.npz', FO); del bf, bz; torch.cuda.empty_cache(); log('  scored', tag, 'r', r, 'seed', s, INFO['d_g'][s], f'{time.time() - t0:.0f}s')
    json.dump(INFO, open(f'{T}/score_info.json', 'w')); log('SX_AI_PUBSCORE_DONE', tag, r, f'{time.time() - t0:.0f}s')

# ------------------------------------------------------------------------------------------------------------------------------------------------ evaluation
def stat(v): v = [float(x) for x in v]; return dict(values=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, min=float(np.min(v)), max=float(np.max(v)))
ROWS1 = ['TRD', 'no unit', 'CFS', 'CFS-kNN']; ROWS2 = ['TRD', 'no unit', 'CFS l7', 'CFS-kNN l7']

def summarize(EP):
    """eval.json from the per-pair AUROCs (EP = eval_pairs.json); no AUROC is computed here"""
    OUT = dict(registered='2026-12-06T05:58:23Z', redraws=RS_, seeds=SEEDS, part1={}, part2={}, part3=EP['part3'], checks=EP['checks'])
    P1, NAT, PAIRS = EP['part1']['auroc'], EP['part1']['natural'], EP['part1']['pairs']; FP1 = EP['part1']['fpr95']
    def per(r, row):                                                                                              # per redraw: natural mean per ID, five-mean, upside-down, mirrored, FPR95
        ids = [float(np.mean([P1[str(r)][row][f'{t}|{o}'] for o in NAT[t]])) for t in TAGS]
        return dict(ids=ids, five=float(np.mean(ids)), vflip=float(np.mean([P1[str(r)][row][f'{t}|{IDD[t]}__vflip'] for t in TAGS])),
                    hflip=float(np.mean([P1[str(r)][row][f'{t}|{IDD[t]}__hflip'] for t in TAGS])), fpr=float(np.mean([np.mean([FP1[str(r)][row][f'{t}|{o}'] for o in NAT[t]]) for t in TAGS])))
    S = {str(r): {row: per(r, row) for row in ROWS1} for r in [0] + RS_}; OUT['part1']['per_redraw'] = S
    for row in ROWS1:
        o = dict(five=stat([S[str(r)][row]['five'] for r in RS_]), ids=[stat([S[str(r)][row]['ids'][i] for r in RS_]) for i in range(len(TAGS))], vflip=stat([S[str(r)][row]['vflip'] for r in RS_]),
                 fpr=stat([S[str(r)][row]['fpr'] for r in RS_]), testd=S['0'][row])
        if row != 'TRD':
            o['diff_five'] = stat([S[str(r)]['TRD']['five'] - S[str(r)][row]['five'] for r in RS_]); o['diff_ids'] = [stat([S[str(r)]['TRD']['ids'][i] - S[str(r)][row]['ids'][i] for r in RS_]) for i in range(len(TAGS))]
            o['redraws_trd_above'] = int(sum(S[str(r)]['TRD']['five'] > S[str(r)][row]['five'] for r in RS_)); o['diff_testd'] = S['0']['TRD']['five'] - S['0'][row]['five']
            cnt = {}
            for r in [0] + RS_: d = [P1[str(r)]['TRD'][k] - P1[str(r)][row][k] for k in PAIRS]; cnt[str(r)] = [int(sum(x >= 0.05 for x in d)), int(sum(abs(x) < 0.05 for x in d)), int(sum(x <= -0.05 for x in d))]
            o['counts_005'] = cnt
            o['pairs'] = {k: [int(sum(P1[str(r)]['TRD'][k] - P1[str(r)][row][k] >= 0.05 for r in RS_)), int(sum(abs(P1[str(r)]['TRD'][k] - P1[str(r)][row][k]) < 0.05 for r in RS_)),
                              int(sum(P1[str(r)]['TRD'][k] - P1[str(r)][row][k] <= -0.05 for r in RS_))] for k in PAIRS}
        OUT['part1'][row] = o
    P2 = EP['part2']['auroc']; KEYS = EP['part2']['pairs']
    for b in BB:
        S2 = {str(r): {row: float(np.mean([P2[str(r)][b][row][k] for k in KEYS])) for row in ROWS2} for r in [0] + RS_}; o = dict(per_redraw=S2)
        for row in ROWS2: o[row] = stat([S2[str(r)][row] for r in RS_])
        for row in ROWS2[1:]:
            o[f'diff {row}'] = stat([S2[str(r)]['TRD'] - S2[str(r)][row] for r in RS_]); o[f'redraws_trd_above {row}'] = int(sum(S2[str(r)]['TRD'] > S2[str(r)][row] for r in RS_))
        o['pairs_sd'] = {row: {k: float(np.std([P2[str(r)][b][row][k] for r in RS_], ddof=1)) for k in KEYS} for row in ROWS2}; OUT['part2'][b] = o
    return OUT

if stage in ('eval', 'evalcheck'):
    import torch, torch.nn.functional as F
    from scipy.stats import rankdata
    sys.path.insert(0, HERE)
    from sx_m_trd_score import build_bank, term
    dev = torch.device(f'cuda:{int(sys.argv[2])}'); FO, FP_, ST = f'{AI}/eval.json', f'{AI}/eval_pairs.json', f'{AI}/eval.started'
    if stage == 'eval': assert not any(os.path.exists(p) for p in (FO, FP_, ST)), 'the evaluation of addendum AI runs once'
    def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
    def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
    t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(t_(a), dim=-1)
    def bank1(t, s, r):                                                                                           # part 1: (bf, bz, mu, sg); r = 0 or an unchanged bank: the stored bank of the manuscript
        CA = f'{ROOT}/runs/sx/nt/feat/s{s}/{t}'; FD = f'{AI}/main/r{r}/feat/s{s}/{t}'; stored = r == 0 or json.load(open(f'{FD}/meta.json'))['bank'] == 'stored'
        if stored: Gf = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32); AP = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]]
        else: Gf = np.load(f'{FD}/bank_f.npy').astype(np.float32); AP = np.load(f'{FD}/bank_z.npy'); assert len(Gf) == len(AP) == NBANK
        bf = build_bank(un(Gf), unit=True); mu, sg = AP[:, 0].mean(0), AP[:, 0].std(0) + 1e-6; bz = build_bank(t_((AP - mu) / sg))
        if stored: D = json.load(open(f'{ROOT}/runs/sx/n_final/meta_{t}_s{s}.json'))['d']; assert abs(bf[2] - D['f']) < 1e-3 and abs(bz[2] - D['z']) < 1e-3, (t, s, bf[2], bz[2], D)
        return bf, bz, mu, sg
    def two(bf, bz, mu, sg, f, z):                                                                                # code/sx_t_eval.py two()
        qf = un(np.asarray(f, np.float32)); qz = t_((z - mu) / sg); o = lambda b: torch.zeros_like(b[1])
        return ((bf[2] * term(qf, bf[0], bf[1], True, 64) + bz[2] * term(qz, bz[0], bz[1], False, 64)).cpu().numpy().astype(np.float64),
                (bf[2] * term(qf, bf[0], o(bf), True, 64) + bz[2] * term(qz, bz[0], o(bz), False, 64)).cpu().numpy().astype(np.float64))
    def scores1(t, s, r):                                                                                         # part 1: {set (without prefix): {row: ID-high scores}}
        if r == 0: SETS, FD, CD, pre = f'{ROOT}/runs/sx/t/sets_{t}.json', f'{ROOT}/runs/sx/t/feat/s{s}/{t}', f'{ROOT}/runs/sx/t/cfs_l7/s{s}/{t}', 'testd-'
        else: SETS, FD, CD, pre = f'{AI}/sets/r{r}/sets_{t}.json', f'{AI}/main/r{r}/feat/s{s}/{t}', f'{AI}/main/r{r}/cfs_l7/s{s}/{t}', f'ai{r}-'
        rows = json.load(open(SETS)); M = json.load(open(f'{FD}/meta.json')); assert M['sets'] == [w[0] for w in rows]; bf, bz, mu, sg = bank1(t, s, r); out = {}
        for name, data, idx, p_ in rows:
            S = {}; S['TRD'], S['no unit'] = two(bf, bz, mu, sg, np.load(f'{FD}/tv/{name}.npy')[:, 0], np.load(f'{FD}/ap/{name}.npy'))
            z = np.load(f'{CD}/{name}__scores.npz'); assert np.array_equal(z['idx'], np.asarray(idx, np.int64)) and len(z['knn']) == len(S['TRD']) == len(idx), (t, s, r, name)
            S['CFS'] = z['diag'].astype(np.float64); S['CFS-kNN'] = z['knn'].astype(np.float64); out[name[len(pre):]] = S
        del bf, bz; torch.cuda.empty_cache(); return out
    def part1(r):
        P = {row: {} for row in ROWS1}; FP = {row: {} for row in ROWS1}; NAT = {}; PAIRS = []
        for t in TAGS:
            SC = {s: scores1(t, s, r) for s in SEEDS}; idn = IDD[t]; hf = idn + '__hflip'; names = list(SC[0]); pairs = [n for n in names if n not in (idn, hf)]
            NAT[t] = [o for o in pairs if '__' not in o and 'synth' not in o]; PAIRS += [f'{t}|{o}' for o in pairs]
            for o in pairs + [hf]:
                for row in ROWS1:
                    P[row][f'{t}|{o}'] = float(np.mean([auc(SC[s][idn][row], SC[s][o][row]) for s in SEEDS])); FP[row][f'{t}|{o}'] = float(np.mean([fpr95(SC[s][idn][row], SC[s][o][row]) for s in SEEDS]))
            log(f'  part 1, redraw {r}, {t}: {len(pairs)} pairs', f'{time.time() - t0:.0f}s')
        assert len(PAIRS) == 51, len(PAIRS); return P, FP, NAT, PAIRS
    def scores2(t, s, r):
        idk = t.split('_by_')[0]
        if r == 0 or idk == 'c10': Z = np.load(f'{AG}/{t}/scores_s{s}.npz'); CD = f'{AG}/cfs_l7/s{s}/{t}'
        else: Z = np.load(f'{AI}/pub/r{r}/{t}/scores_s{s}.npz'); CD = f'{AI}/pub/r{r}/cfs_l7/s{s}/{t}'
        C = {k: np.load(f'{CD}/te-{k}__scores.npz') for k in KS}; out = {'TRD': {k: Z[f'TRD|{k}'] for k in KS}, 'no unit': {k: Z[f'no unit|{k}'] for k in KS},
                                                                        'CFS l7': {k: C[k]['diag'].astype(np.float64) for k in KS}, 'CFS-kNN l7': {k: C[k]['knn'].astype(np.float64) for k in KS}}
        assert all(len(out[row][k]) == len(np.load(f'{AG}/cfs_l7/s{s}/{t}/te-{k}__idx.npy')) for row in ROWS2 for k in KS); return out
    def part2(r, by_seed=False):
        P = {b: {row: {} for row in ROWS2} for b in BB}; PS = {b: {row: {s: {} for s in SEEDS} for row in ROWS2} for b in BB}
        for b in BB:
            for i in TRAIN:
                t = f'{i}_by_{b}'; SC = {s: scores2(t, s, r) for s in SEEDS}
                for o in OOD_OF[i]:
                    for row in ROWS2:
                        v = [auc(SC[s][row][i], SC[s][row][o]) for s in SEEDS]; P[b][row][f'{i}>{o}'] = float(np.mean(v))
                        for s, x in zip(SEEDS, v): PS[b][row][s][f'{i}>{o}'] = x
        return (P, PS) if by_seed else P
    # ---- code path: the stored numbers of testd and of AG are reproduced before any AUROC of a redraw
    P0, FP0, NAT0, PAIRS0 = part1(0); PR = json.load(open(f'{ROOT}/runs/sx/t/testd_pairs.json')); dmax = 0.0
    for t in TAGS:
        for key, v in PR[t].items():
            o = IDD[t] + '__hflip' if key == '__hflip' else key
            for j, row in enumerate(ROWS1): dmax = max(dmax, abs(P0[row][f'{t}|{o}'] - v['full'][j]))
    E = json.load(open(f'{AG}/eval.json'))['res']; Q0, QS = part2(0, by_seed=True); dag = 0.0
    for b in BB:
        for row in ROWS2:
            dag = max(dag, abs(float(np.mean(list(Q0[b][row].values()))) - E[b]['mean'][row])); dag = max([dag] + [abs(Q0[b][row][k] - E[b]['pairs'][row][k]) for k in Q0[b][row]])
    CHK = dict(testd_max_abs=dmax, ag_max_abs=dag); log('code path: testd per-pair AUROC and AG means reproduced, max abs difference', CHK); assert dmax < 1e-6 and dag < 1e-6, CHK
    P3 = {b: {str(s): {row: float(np.mean([QS[b][row][s][k] for k in QS[b][row][s]])) for row in ROWS2} for s in SEEDS} for b in BB}
    for b in BB:
        for s in SEEDS: P3[b][str(s)]['diff CFS-kNN l7'] = P3[b][str(s)]['TRD'] - P3[b][str(s)]['CFS-kNN l7']
    log('part 3 (noise seeds of AG; 12-pair means):', json.dumps(P3))
    if stage == 'evalcheck': log('SX_AI_EVALCHECK_DONE', f'{time.time() - t0:.0f}s'); sys.exit(0)
    for r in RS_:                                                                                                 # every input of every redraw must be there before the first AUROC of a redraw
        for t in TAGS:
            for s in SEEDS: assert os.path.exists(f'{AI}/main/r{r}/feat/s{s}/{t}/meta.json') and os.path.exists(f'{AI}/main/r{r}/cfs_l7/s{s}/{t}/done.json'), (r, t, s)
        for t in PRED:
            for s in SEEDS: assert os.path.exists(f'{AI}/pub/r{r}/{t}/scores_s{s}.npz') and os.path.exists(f'{AI}/pub/r{r}/cfs_l7/s{s}/{t}/done.json'), (r, t, s)
    open(ST, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    A1 = {'0': P0}; F1 = {'0': FP0}; A2 = {'0': Q0}
    for r in RS_:
        P, FP, NAT, PAIRS = part1(r); assert NAT == NAT0 and PAIRS == PAIRS0; A1[str(r)] = P; F1[str(r)] = FP; A2[str(r)] = part2(r); log('redraw', r, 'done', f'{time.time() - t0:.0f}s')
    EP = dict(checks=CHK, part1=dict(auroc=A1, fpr95=F1, natural=NAT0, pairs=PAIRS0), part2=dict(auroc=A2, pairs=list(A2['0']['c10']['TRD'])), part3=P3)
    s_ = json.dumps(EP, separators=(',', ':'), ensure_ascii=True); open(FP_, 'w').write(s_); log('MD5 eval_pairs', hashlib.md5(s_.encode()).hexdigest(), len(s_))
    stage = 'summary'

if stage == 'summary':
    EP = json.load(open(f'{AI}/eval_pairs.json')); OUT = summarize(EP); s_ = json.dumps(OUT, separators=(',', ':'), ensure_ascii=True); open(f'{AI}/eval.json', 'w').write(s_); log('MD5 eval', hashlib.md5(s_.encode()).hexdigest(), len(s_))
    f2 = lambda d: f"{d['mean']:.2f} +- {d['sd']:.2f} [{d['min']:.2f}, {d['max']:.2f}]"
    for row in ROWS1:
        o = OUT['part1'][row]; log(f'part 1 {row:8s} five-mean {f2(o["five"])} (testd {o["testd"]["five"]:.2f})', '' if row == 'TRD' else f'| TRD - row {f2(o["diff_five"])} (testd {o["diff_testd"]:.2f}) | redraws with TRD above {o["redraws_trd_above"]}/5 | counts by 0.05 {o["counts_005"]}')
    for b in BB:
        o = OUT['part2'][b]; log(f'part 2 model {b}:', ' | '.join(f'{row} {f2(o[row])} (AG {o["per_redraw"]["0"][row]:.2f})' for row in ROWS2))
        log(f'part 2 model {b}:', ' | '.join(f'TRD - {row} {f2(o["diff " + row])} above {o["redraws_trd_above " + row]}/5' for row in ROWS2[1:]))
    log('SX_AI_EVAL_DONE', f'{time.time() - t0:.0f}s')
