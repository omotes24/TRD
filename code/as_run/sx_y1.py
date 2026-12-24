# sx_y1.py -- PROTOCOL_Y.md Y1 (the symmetry intervention): per model the paper's rule for U and X on train images, the descriptors of TRD
#   (sigma_1 = 0.01, shared noise image of the seed; the image is transformed, the noise is not; fp16 network as the paper's 32x32 tiers), the
#   snapshots, and the ONE evaluation.
#   models: a050 a025 a010 a000 (runs/sx/y/models/<m>/final.pt, trained by code/sx_y_train.py) and fmnist_s (the paper's model
#           runs/models/fmnist_s/final.pt, through the same code: a check of the code path -- U, X, the stored bank descriptors and the testd numbers)
#   stages:  rulefeat <m>      f = [channel mean, std] of EVERY block (hooks of ct_extract_defs.PATS, forward order): the nested 10k bank (upright) and
#                              the 5,000 held-out bank images in the eight orientations (positions of code/tc3_feat.py), seed 0
#            rule <m>          U = argmax_b A_b (code/tc3_depth.py: A_b = max_R mean over the 7 non-identity symmetries); X = the last decoder block at
#                              twice U's resolution (if U is at the highest resolution: the last block); also rule D of Y2 is NOT run here
#            feat <m> <seed>   f at U and z of blocks 1..X: the 50,000-image bank (upright, transposed) and the 9 rows of runs/sx/t/sets_fmnist.json
#            snap <m>          every snapshot (0.125 ... 8 Mimg) and the final model, seed 0: f at the final model's U and z 1..X of the 10k bank
#                              (upright, transposed) and of the 5,000 held-out images (upright, transposed) -> median tau, discriminability of T at U
#            eval              ONCE, after every model (it refuses to run twice): -> runs/sx/y/y1/eval.json, scores_<m>_s<seed>.npz
#   usage: python code/sx_y1.py <gpu> <stage> [<model> [<seed>]]
import os, sys, re, json, time, glob
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import PATS, part, bank_indices
from sx_y_lib import ORI, RS, auc, fpr95, view_positions, own_rows, rule_A_block, knn_unit, unit_t, banks, score_all, tau_median, boot_mean_diff
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); NPY = f'{ROOT}/data/npy'; Y = f'{ROOT}/runs/sx/y/y1'; os.makedirs(Y, exist_ok=True)
dev = torch.device(f'cuda:{int(sys.argv[1])}'); stage = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time()
MODELS = ['a000', 'a010', 'a025', 'a050', 'fmnist_s']; ALPHA = {'a000': 0.0, 'a010': 0.1, 'a025': 0.25, 'a050': 0.5, 'fmnist_s': 0.0}
CK = lambda m: 'models/fmnist_s' if m == 'fmnist_s' else f'sx/y/models/{m}'
BANKSET = 'g32_fmnist_train'; BS = 125; SIG = 0.01; SNAPS = ['0.125', '0.25', '0.5', '1', '2', '4', '8']
NAT = ['g32_mnist_test', 'g32_kmnist_test', 'g32_omniglot_eval', 'g32_notmnist']; IDN = 'g32_fmnist_test'


class Stop(Exception): pass


def load(m, file='final.pt'):
    den, net = dgcore.load_model(f'own:{CK(m)}/{file}', dev); mods = dict(net.named_modules()); order, shape, hs = [], {}, []
    def disc(name):
        def h(mm, i, o):
            o = o[0] if isinstance(o, (list, tuple)) else o
            if torch.is_tensor(o) and o.ndim == 4 and name not in shape: order.append(name); shape[name] = tuple(o.shape[1:])
        return h
    for name in mods:
        if any(re.search(p, name) for p in PATS): hs.append(mods[name].register_forward_hook(disc(name)))
    full = np.load(f'{NPY}/{BANKSET}.npy', mmap_mode='r')
    with torch.no_grad(): den(to_t(np.array(full[:2], copy=True, order='C'), dev), 0.2)
    for h in hs: h.remove()
    return den, mods, order, shape


def run_pass(den, x, seed):
    eps = shared_noise(x.shape[1:], seed, 0, 0, dev)
    try: den(x + SIG * eps, SIG)
    except Stop: pass


def batches(xs, idx, view):
    for i in range(0, len(idx), BS):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + BS]])), dev)
        yield i, (x if view in ('none', 'id') else TF[view][0](x))


def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


def desc_hooks(mods, order, bu, bx, store):
    """f at bu and the amplitudes of blocks 0..bx; the pass stops after bx (code/sx_t_extract.py)"""
    hs = []
    def rd(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mean = o.mean((2, 3))
            store[i] = (o - mean[:, :, None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if i == bu: store['f'] = torch.cat([mean, o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(bx + 1): hs.append(mods[order[i]].register_forward_hook(rd(i)))
    return hs


def describe(den, xs, idx, view, bu, bx, store, seed):
    idx = np.asarray(idx, np.int64); Fo = Zo = None
    with torch.no_grad():
        for i, x in batches(xs, idx, view):
            store.clear(); run_pass(den, x, seed); assert len(store) == bx + 2, len(store)
            if Fo is None: Fo = np.empty((len(idx), store['f'].shape[1]), np.float16); Zo = np.empty((len(idx), bx + 1), np.float32)
            Fo[i:i + len(x)] = store['f'].half().cpu().numpy(); Zo[i:i + len(x)] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
    return Fo, Zo


full = np.load(f'{NPY}/{BANKSET}.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); assert len(bidx) == 50000 and len(small) == 10000
pos = view_positions(len(bidx))

if stage == 'rulefeat':
    m = sys.argv[3]; OD = f'{Y}/rule/{m}'; os.makedirs(OD, exist_ok=True); den, mods, order, shape = load(m); store = {}
    C = [shape[n][0] for n in order]; off = np.cumsum([0] + [2 * c for c in C]); D = int(off[-1])
    meta = dict(model=m, blocks=order, C=C, res=[shape[n][-1] for n in order], part=[part(n) for n in order], off=[int(v) for v in off], D=D, seed=0)
    def grab(i):
        def h(mm, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
        return h
    for i, n in enumerate(order): mods[n].register_forward_hook(grab(i))
    def allf(xs, idx, view):
        out = np.empty((len(idx), D), np.float16)
        with torch.no_grad():
            for i, x in batches(xs, idx, view):
                store.clear(); run_pass(den, x, 0); out[i:i + len(x)] = torch.cat([store[b] for b in range(len(order))], 1).half().cpu().numpy()
        return out
    if not os.path.exists(f'{OD}/bank.npy'): save(f'{OD}/bank.npy', allf(full, bidx[small], 'none'))
    if not os.path.exists(f'{OD}/views.npy'):
        VW = np.empty((5000, 8, D), np.float16)
        for v, o in enumerate(ORI): VW[:, v] = allf(full, bidx[pos], o)
        save(f'{OD}/views.npy', VW)
    json.dump(meta, open(f'{OD}/meta.json', 'w'), indent=1); log('SX_Y1_RULEFEAT_DONE', m, len(order), 'blocks D', D, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    m = sys.argv[3]; OD = f'{Y}/rule/{m}'; M = json.load(open(f'{OD}/meta.json')); BK = np.load(f'{OD}/bank.npy', mmap_mode='r'); VW = np.load(f'{OD}/views.npy', mmap_mode='r')
    own = own_rows(bidx, small, pos, dev); nB = len(M['blocks']); off = M['off']; ABRG = np.zeros((nB, len(RS), 7))
    for b in range(nB):
        sl = slice(off[b], off[b + 1]); ABRG[b] = rule_A_block(np.asarray(BK[:, sl]), np.asarray(VW[:, :, sl]), own, dev)
    om = ABRG.mean(2); A = om.max(1); jo = om.argmax(1); U = int(A.argmax()); res, prt = M['res'], M['part']
    cand = [b for b in range(nB) if prt[b] == 'dec' and res[b] == 2 * res[U]]; X = cand[-1] if cand else nB - 1
    it = ORI[1:].index('transp')
    out = dict(model=m, U=U, U_name=M['blocks'][U], X=X, X_name=M['blocks'][X], X_rule='last decoder block at twice U' if cand else 'fallback: last block', A=A.tolist(),
               A_R=[RS[j] for j in jo], A_by_g=[ABRG[b, jo[b]].tolist() for b in range(nB)], transp_at_U=float(ABRG[U, jo[U], it]), transp_at_U_maxR=float(ABRG[U, :, it].max()),
               own_in_bank=int((own >= 0).sum()), blocks=M['blocks'], res=res, part=prt)
    json.dump(out, open(f'{Y}/rule_{m}.json', 'w'), indent=1)
    log('SX_Y1_RULE_DONE', m, 'U', U, M['blocks'][U], 'A', round(float(A[U]), 2), 'transp', round(out['transp_at_U'], 2), '| X', X, M['blocks'][X])

if stage == 'feat':
    m, seed = sys.argv[3], int(sys.argv[4]); RJ = json.load(open(f'{Y}/rule_{m}.json')); OD = f'{Y}/feat/{m}/s{seed}'; os.makedirs(OD, exist_ok=True)
    den, mods, order, shape = load(m); assert order == RJ['blocks']; bu, bx = RJ['U'], RJ['X']; store = {}; desc_hooks(mods, order, bu, bx, store)
    if m == 'fmnist_s':                        # the code path against the stored bank of the paper's test evaluation (as code/sx_t_extract.py)
        MC = json.load(open(f'{ROOT}/runs/sx/nt/feat/s{seed}/fmnist/ap/meta.json')); same = (MC['upright'], MC['exit']) == (order[bu], order[bx]); chk = dict(paper_U_X=[MC['upright'], MC['exit']], same_U_X=same)
        if same:
            CA = f'{ROOT}/runs/sx/nt/feat/s{seed}/fmnist'; un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
            cf = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:64], np.float32); cz = np.asarray(np.load(f'{CA}/ap/bank.npy', mmap_mode='r')[:64], np.float32)
            for v, pre in ((0, 'id'), (6, 'transp')):
                f, z = describe(den, full, bidx[:64], pre, bu, bx, store, seed); chk[pre] = [float(np.abs(un(f.astype(np.float32)) - un(cf[:, v])).max()), float(np.abs(z - cz[:, v]).max())]
            assert all(chk[p][0] < 5e-3 and chk[p][1] < 5e-3 for p in ('id', 'transp')), chk
        log('fmnist_s against the paper (U, X and 64 stored bank descriptors; f unit, z):', chk); json.dump(chk, open(f'{OD}/check.json', 'w'))
    rows = [['bank-id', BANKSET, bidx.tolist(), 'none'], ['bank-transp', BANKSET, bidx.tolist(), 'transp']] + json.load(open(f'{ROOT}/runs/sx/t/sets_fmnist.json'))
    for name, data, idx, view in rows:
        fo, zo = f'{OD}/{name}_f.npy', f'{OD}/{name}_z.npy'
        if os.path.exists(fo) and os.path.exists(zo): continue
        f, z = describe(den, np.load(f'{NPY}/{data}.npy', mmap_mode='r'), idx, view, bu, bx, store, seed); save(fo, f); save(zo, z)
    json.dump(dict(model=m, seed=seed, U=order[bu], X=order[bx], rows=[r[0] for r in rows]), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_Y1_FEAT_DONE', m, seed, f'{time.time() - t0:.0f}s')

if stage == 'snap':
    m = sys.argv[3]; RJ = json.load(open(f'{Y}/rule_{m}.json')); bu, bx = RJ['U'], RJ['X']; OUT = {}; own = own_rows(bidx, small, pos, dev); it = ORI.index('transp')
    files = [f'snap_{s}M.pt' for s in SNAPS] + ['final.pt']
    for fn in files:
        if not os.path.exists(f'{ROOT}/runs/{CK(m)}/{fn}'): log('  missing', fn); continue
        den, mods, order, shape = load(m, fn); assert order == RJ['blocks']; store = {}; hs = desc_hooks(mods, order, bu, bx, store)
        Fb = {v: describe(den, full, bidx[small], v, bu, bx, store, 0) for v in ('id', 'transp')}; Fv = {v: describe(den, full, bidx[pos], v, bu, bx, store, 0) for v in ('id', 'transp')}
        for h in hs: h.remove()
        Bm = unit_t(Fb['id'][0], dev); L = {v: -np.log(knn_unit(unit_t(Fv[v][0], dev), Bm, own)) for v in ('id', 'transp')}
        tr = [auc(L['id'][:, r], L['transp'][:, r]) for r in range(len(RS))]
        OUT[fn] = dict(tau_median_bank10k=tau_median(np.stack([Fb['id'][0], Fb['transp'][0]], 1), np.stack([Fb['id'][1], Fb['transp'][1]], 1)),
                       transp_at_U_maxR=float(max(tr)), transp_at_U_by_R=tr)
        log('  snap', m, fn, json.dumps({k: (v if not isinstance(v, list) else None) for k, v in OUT[fn].items()}), f'{time.time() - t0:.0f}s'); del den, mods; torch.cuda.empty_cache()
    json.dump(OUT, open(f'{Y}/snap_{m}.json', 'w'), indent=1); log('SX_Y1_SNAP_DONE', m, f'{time.time() - t0:.0f}s')

if stage == 'eval':
    FOUT = f'{Y}/eval.json'; assert not os.path.exists(FOUT), 'the evaluation of Y1 ran already'
    open(f'{Y}/eval.started', 'x').write(time.strftime('%FT%TZ', time.gmtime()))
    ROWS = json.load(open(f'{ROOT}/runs/sx/t/sets_fmnist.json')); NAMES = [r[0] for r in ROWS]; ID = f'testd-{IDN}'; PAIRS = [n for n in NAMES if n != ID]
    NATR = [f'testd-{n}' for n in NAT]; assert all(n in NAMES for n in NATR); SEEDS = [0, 1, 2]; RES = dict(models={}, natural=NATR)
    ld = lambda m, s, n: (np.load(f'{Y}/feat/{m}/s{s}/{n}_f.npy'), np.load(f'{Y}/feat/{m}/s{s}/{n}_z.npy'))
    for m in MODELS:
        RJ = json.load(open(f'{Y}/rule_{m}.json')); SC = {}; DG = {}; TAU = {}
        for s in SEEDS:
            (Fi, Zi), (Ft, Zt) = ld(m, s, 'bank-id'), ld(m, s, 'bank-transp'); Fb, Zb = np.stack([Fi, Ft], 1), np.stack([Zi, Zt], 1)
            bf, bz, mu, sd = banks(Fb, Zb, dev); DG[s] = [bf[2], bz[2]]; TAU[s] = tau_median(Fb, Zb); SC[s] = {}
            for n in NAMES: SC[s][n] = score_all(*ld(m, s, n), bf, bz, mu, sd, dev, check=(n == ID))
            np.savez(f'{Y}/scores_{m}_s{s}.npz', **{f'{n}|{v}': SC[s][n][v] for n in NAMES for v in SC[s][n]}, d_f=bf[2], d_z=bz[2]); del bf, bz; torch.cuda.empty_cache()
        R = {}
        for r in ('trd', 'nounit'):
            P = {n: float(np.mean([auc(SC[s][ID][r], SC[s][n][r]) for s in SEEDS])) for n in PAIRS}; FP = {n: float(np.mean([fpr95(SC[s][ID][r], SC[s][n][r]) for s in SEEDS])) for n in PAIRS}
            R[r] = dict(pairs=P, fpr95=FP, natural=float(np.mean([P[n] for n in NATR])), natural_fpr95=float(np.mean([FP[n] for n in NATR])),
                        vflip=P[f'{ID}__vflip'], hflip=P[f'{ID}__hflip'], seeds=[float(np.mean([auc(SC[s][ID][r], SC[s][n][r]) for n in NATR])) for s in SEEDS])
        ci, _ = boot_mean_diff(SC, SEEDS, ID, NATR); civ, _ = boot_mean_diff(SC, SEEDS, ID, [f'{ID}__vflip'])
        snap = json.load(open(f'{Y}/snap_{m}.json')) if os.path.exists(f'{Y}/snap_{m}.json') else None
        RES['models'][m] = dict(alpha=ALPHA[m], R=R, gain=R['trd']['natural'] - R['nounit']['natural'], ci=ci, gain_vflip=R['trd']['vflip'] - R['nounit']['vflip'], ci_vflip=civ,
                                d_g=DG, tau_median=TAU, U=RJ['U_name'], X=RJ['X_name'], A_U=RJ['A'][RJ['U']], transp_at_U=RJ['transp_at_U'], transp_at_U_maxR=RJ['transp_at_U_maxR'],
                                A_by_g_at_U=RJ['A_by_g'][RJ['U']], snapshots=snap)
        q = RES['models'][m]; log(f"{m:8s} a={ALPHA[m]:<5} U {q['U']:24s} X {q['X']:24s} A_U {q['A_U']:5.1f} transp {q['transp_at_U']:5.1f} | natural TRD {R['trd']['natural']:6.2f} "
                                   f"no unit {R['nounit']['natural']:6.2f} gain {q['gain']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | upside-down {R['trd']['vflip']:.1f} vs {R['nounit']['vflip']:.1f} "
                                   f"| tau f {TAU[0]['f']:.4f} z {TAU[0]['z']:.3f}", f'{time.time() - t0:.0f}s')
    T = json.load(open(f'{ROOT}/runs/sx/t/testd.json')); ref = dict(trd=T['TRD']['ids'][4], nounit=T['rows']['no unit']['ids'][4])
    got = RES['models']['fmnist_s']['R']; RES['fmnist_s_vs_paper'] = dict(paper=ref, here=dict(trd=got['trd']['natural'], nounit=got['nounit']['natural']),
                                                                           reproduced=bool(abs(got['trd']['natural'] - ref['trd']) <= 0.15 and abs(got['nounit']['natural'] - ref['nounit']) <= 0.15))
    g = {m: RES['models'][m]['gain'] for m in MODELS}; c = {m: RES['models'][m]['ci'] for m in MODELS}
    mono = g['a000'] > g['a010'] > g['a025'] > g['a050']; sup = mono and c['a050'][0] <= 0 and c['a000'][0] > 0 and c['fmnist_s'][0] > 0
    con = c['a050'][0] > 0 and c['a050'][0] <= c['a000'][1] and c['a000'][0] <= c['a050'][1]
    RES['reading'] = 'supported' if sup else ('contradicted' if con else 'neither (as registered)'); RES['monotone'] = mono
    json.dump(RES, open(FOUT, 'w'), indent=1); log('fmnist_s vs paper', RES['fmnist_s_vs_paper']); log('Y1 reading:', RES['reading'], '| gains', {m: round(v, 2) for m, v in g.items()})
    log('SX_Y1_EVAL_DONE', f'{time.time() - t0:.0f}s')
