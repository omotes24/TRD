# sx_u_eval.py -- PROTOCOL_U.md: the evaluations.  Each mode runs once and refuses to run twice; all modes were written and registered before any
#   score of a test image existed ('dry' checks the code on bank images only and writes nothing under runs/sx/u except dry.json).
#   TRD = code/sx_m_trd_score.py (trd/score.py is a rewrite of it): build_bank, term, neg_log_dist; f unit-normalised,
#   z standardised with the upright bank rows (mean, std + 1e-6), d_g from the bank.  Parts printed with TRD (declared as parts, not candidates):
#   no unit = d_f R_f + d_z R_z (R_g = sum_k w_k log 1/r_g), unit only = d_f T_f + d_z T_z (T_g = sum_k w_k log tau_g(i_k)), f only = d_f B_f, z only = d_z B_z.
#   auc / fpr95 as code/sx_g_eval.py (ID high).  near = mean(SSB-hard, NINCO), far = mean(iNaturalist, Textures, OpenImage-O); noise seeds averaged.
#   modes:  dry  the code on bank images only (no test image)                                                   -> runs/sx/u/dry.json
#           e1   the benchmark, seeds 0-2, rows std / L52 / fresh, flips, paired bootstrap TRD - no unit         -> runs/sx/u/e1.json, scores_e1_s<seed>.npz
#           e2   file probe (all images) and the image-history controls (seed 0, subsets)                       -> runs/sx/u/e2.json
#           e3   symmetry atlas: train images (stored, runs/tc3/depth_*.json; bank views at U) and test sets (seed 0) -> runs/sx/u/e3.json
#           e4   bank size N = 1k ... 100k (seed 0, std rows)                                                     -> runs/sx/u/e4.json
#           cfs  CFS diag and kNN head (seeds 0-2, std rows), paired bootstrap TRD - CFS                        -> runs/sx/u/cfs.json
#   usage: python code/sx_u_eval.py <gpu> <mode>
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_m_trd_score import build_bank, term, neg_log_dist
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); U = f'{ROOT}/runs/sx/u'; dev = torch.device(f'cuda:{int(sys.argv[1])}'); mode = sys.argv[2]
FOUT = f'{U}/{mode}.json'; assert not os.path.exists(FOUT), 'the evaluation has been run already'
log = lambda *s: print(*s, flush=True); t0 = time.time()
SETS = ['imagenet', 'ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; OOD = SETS[1:]; NEAR, FAR = ['ssb_hard', 'ninco'], ['inaturalist', 'textures', 'openimage_o']
VAR = ['trd', 'nounit', 'unit', 'fonly', 'zonly']; ORI = ['id', 'rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']
ROW = lambda k: 'u-id' if k == 'imagenet' else f'u-ood-{k}'


def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())


def load_rows(seed, name, n0=4):
    D = f'{U}/feat/s{seed}'
    return (np.concatenate([np.load(f'{D}/{name}_f_p{i}of{n0}.npy') for i in range(n0)]), np.concatenate([np.load(f'{D}/{name}_z_p{i}of{n0}.npy') for i in range(n0)]))


def g_bank(seed, views=(0, 6)):
    G = f'{ROOT}/runs/sx/g/feat/s{seed}/adm256c'
    Fb = np.concatenate([np.load(f'{G}/bank_f_p{i}of4.npy') for i in range(4)]); Zb = np.concatenate([np.load(f'{G}/bank_z_p{i}of4.npy') for i in range(4)])
    assert len(Fb) == len(Zb) == 10000; return Fb[:, list(views)], Zb[:, list(views)]


def banks(Fb, Zb):
    """Fb [N, 2, 2C] (index 0 upright, 1 transposed), Zb [N, 2, X] -> (bank_f, bank_z, mu, sd), as in the self-check of code/trd_score.py"""
    Zb = np.asarray(Zb, np.float32); mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
    bf = build_bank(F.normalize(torch.from_numpy(np.asarray(Fb)).to(dev).float(), dim=-1), unit=True); bz = build_bank(torch.from_numpy((Zb - mu) / sd).to(dev))
    return bf, bz, mu, sd


@torch.no_grad()
def parts(Q, bank, bs=256):
    """R = sum_k w_k (-log r(x, i_k)), T = sum_k w_k log tau(i_k), nearest first (the sort of term() in code/trd_score.py); B = R + T"""
    Ub, lt, d, unit = bank; N = len(Ub); w = 1.0 / torch.arange(1, N + 1, device=Ub.device).double(); w = w / w.sum(); R, T = [], []
    for i in range(0, len(Q), bs):
        l, ix = neg_log_dist(Q[i:i + bs], Ub, unit).sort(1, descending=True); R.append((l * w[None]).sum(1)); T.append((lt[ix] * w[None]).sum(1))
    return torch.cat(R), torch.cat(T)


def score_all(Fq, Zq, bf, bz, mu, sd, check=False):
    qf = F.normalize(torch.from_numpy(np.asarray(Fq)).to(dev).float(), dim=-1); qz = torch.from_numpy((np.asarray(Zq, np.float32) - mu) / sd).to(dev)
    Rf, Tf = parts(qf, bf); Rz, Tz = parts(qz, bz); df, dz = bf[2], bz[2]
    if check:                                                 # the reference implementation on the first 512 rows
        ref = (df * term(qf[:512], bf[0], bf[1], bf[3]) + dz * term(qz[:512], bz[0], bz[1], bz[3])).cpu().numpy(); mine = (df * (Rf + Tf) + dz * (Rz + Tz))[:512].cpu().numpy()
        assert np.abs(ref - mine).max() < 1e-6 * max(1.0, np.abs(ref).max()), np.abs(ref - mine).max()
    c = lambda t: t.cpu().numpy()
    return dict(trd=c(df * (Rf + Tf) + dz * (Rz + Tz)), nounit=c(df * Rf + dz * Rz), unit=c(df * Tf + dz * Tz), fonly=c(df * (Rf + Tf)), zonly=c(dz * (Rz + Tz)))


def summarize(SC, seeds, var, mid=None, mo=None, flip=None):
    """SC[seed][set][var] -> AUROC / FPR95 per OOD set (masks mid / mo[k]; a set with fewer than 500 images gets None), near, far, flips"""
    out = dict(pairs={}, fpr95={}, n={})
    for k in OOD:
        mi = slice(None) if mid is None else mid; mk = slice(None) if mo is None else mo[k]; nk = len(SC[seeds[0]][k][var][mk]); out['n'][k] = int(nk)
        if nk < 500: out['pairs'][k] = out['fpr95'][k] = None; continue
        out['pairs'][k] = float(np.mean([auc(SC[s]['imagenet'][var][mi], SC[s][k][var][mk]) for s in seeds]))
        out['fpr95'][k] = float(np.mean([fpr95(SC[s]['imagenet'][var][mi], SC[s][k][var][mk]) for s in seeds]))
    out['n_id'] = int(len(SC[seeds[0]]['imagenet'][var][slice(None) if mid is None else mid]))
    m = lambda D, L: float(np.mean([D[k] for k in L])) if all(D[k] is not None for k in L) else None
    out['near'], out['far'], out['near_fpr95'], out['far_fpr95'] = m(out['pairs'], NEAR), m(out['pairs'], FAR), m(out['fpr95'], NEAR), m(out['fpr95'], FAR)
    if flip is not None:
        for fl in ('vflip', 'hflip'): out[fl] = float(np.mean([auc(SC[s]['imagenet'][var][flip], SC[s][f'id__{fl}'][var]) for s in seeds]))
    return out


def boot(SC, seeds, pairs_of_rows, draws=2000, mid=None):
    """paired bootstrap of the near and far means (ID and every OOD set resampled; same draws for all rows); pairs_of_rows: [(a, b), ...] -> a - b"""
    rng = np.random.RandomState(0); ids = np.arange(len(SC[seeds[0]]['imagenet']['trd'])) if mid is None else np.flatnonzero(mid); B = {}
    rows = sorted({r for p in pairs_of_rows for r in p}, key=str)
    for b in range(draws):
        I = ids[rng.randint(0, len(ids), len(ids))]; J = {k: rng.randint(0, len(SC[seeds[0]][k]['trd']), len(SC[seeds[0]][k]['trd'])) for k in OOD}
        A = {r: {k: float(np.mean([auc(SC[s]['imagenet'][r][I], SC[s][k][r][J[k]]) for s in seeds])) for k in OOD} for r in rows}
        for r in rows:
            for nm, L in (('near', NEAR), ('far', FAR)): B.setdefault(f'{r} {nm}', []).append(np.mean([A[r][k] for k in L]))
        for a, c in pairs_of_rows:
            for nm, L in (('near', NEAR), ('far', FAR)): B.setdefault(f'{a} - {c} {nm}', []).append(np.mean([A[a][k] - A[c][k] for k in L]))
        if b % 200 == 0: log('   bootstrap', b, f'{time.time() - t0:.0f}s')
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}


def table(title, R, rows):
    log(f'\n== {title}'); log(f'{"":34s}{"near":>7s}{"far":>7s}{"FPRn":>6s}{"FPRf":>6s}  ' + ' '.join(f'{k[:9]:>9s}' for k in OOD) + f'{"vflip":>7s}{"hflip":>7s}')
    f = lambda v, w=7, p=2: f'{v:{w}.{p}f}' if v is not None else f'{"--":>{w}s}'
    for nm in rows:
        r = R[nm]; log(f'{nm:34s}{f(r["near"])}{f(r["far"])}{f(r["near_fpr95"], 6, 1)}{f(r["far_fpr95"], 6, 1)}  ' + ' '.join(f(r['pairs'][k], 9) for k in OOD) + f'{f(r.get("vflip"))}{f(r.get("hflip"))}')


if mode == 'dry':                         # bank images only: half of the bank as "ID" (upright) and "OOD" (the same images rotated by 90), the other half as the bank
    G = f'{ROOT}/runs/sx/g/feat/s0/adm256c'; Fb = np.concatenate([np.load(f'{G}/bank_f_p{i}of4.npy') for i in range(4)]); Zb = np.concatenate([np.load(f'{G}/bank_z_p{i}of4.npy') for i in range(4)])
    bf, bz, mu, sd = banks(Fb[5000:, [0, 6]], Zb[5000:, [0, 6]]); SC = {0: {}}
    SC[0]['imagenet'] = score_all(Fb[:5000, 0], Zb[:5000, 0], bf, bz, mu, sd, check=True)
    for j, k in enumerate(OOD): SC[0][k] = score_all(Fb[:1000 * (j + 1), 1 + j], Zb[:1000 * (j + 1), 1 + j], bf, bz, mu, sd)
    for fl, v in (('vflip', 5), ('hflip', 4)): SC[0][f'id__{fl}'] = score_all(Fb[:2000, v], Zb[:2000, v], bf, bz, mu, sd)
    R = {v: summarize(SC, [0], v, flip=np.arange(2000)) for v in VAR}; table('DRY (bank images; "OOD" = rot90 .. vflip views; no test image)', R, VAR)
    ci = boot(SC, [0], [('trd', 'nounit')], draws=20); log(ci)
    json.dump(dict(R=R, ci=ci, d_f=bf[2], d_z=bz[2]), open(FOUT, 'w'), indent=1); log('SX_U_EVAL_DONE dry', f'{time.time() - t0:.0f}s')

if mode == 'e1':
    SJ = json.load(open(f'{U}/sets_u.json')); SEEDS = [0, 1, 2]; flip = np.asarray(SJ['flip'])
    HEAD = {k: np.load(f'{U}/data/u256_{k}_head.npy') for k in SETS}; PATHS = {k: [l.strip() for l in open(f'{U}/data/u256_{k}_paths.txt') if l.strip()] for k in SETS}
    used = set()
    for f in os.listdir(f'{ROOT}/data/npy'):
        if f.startswith(('i256_', 'j256_')) and f.endswith('_paths.txt'): used |= {os.path.basename(l.strip()) for l in open(f'{ROOT}/data/npy/{f}') if l.strip()}
    MASK = {'std': None, 'L52': {k: np.minimum(HEAD[k][:, 0], HEAD[k][:, 1]) >= 256 for k in SETS}, 'fresh': {k: np.array([os.path.basename(p) not in used for p in PATHS[k]]) for k in SETS}}
    SC, DG = {}, {}
    for s in SEEDS:
        Fb, Zb = g_bank(s); bf, bz, mu, sd = banks(Fb, Zb); DG[s] = [bf[2], bz[2]]; SC[s] = {}
        for k in SETS: SC[s][k] = score_all(*load_rows(s, ROW(k)), bf, bz, mu, sd, check=(k == 'imagenet'))
        for fl in ('vflip', 'hflip'): SC[s][f'id__{fl}'] = score_all(*load_rows(s, f'u-id__{fl}'), bf, bz, mu, sd)
        np.savez(f'{U}/scores_e1_s{s}.npz', **{f'{k}|{v}': SC[s][k][v] for k in SC[s] for v in VAR}, d_f=bf[2], d_z=bz[2])
        log('seed', s, 'scored; d_f', round(bf[2], 2), 'd_z', round(bz[2], 2), f'{time.time() - t0:.0f}s')
    R = {}
    for rk, M in MASK.items():
        for v in VAR: R[f'{rk} {v}'] = summarize(SC, SEEDS, v, None if M is None else M['imagenet'], M, flip if rk == 'std' else None)
    PS = {f'std {v}': [summarize(SC, [s], v)['near'] for s in SEEDS] + [summarize(SC, [s], v)['far'] for s in SEEDS] for v in ('trd', 'nounit')}
    for rk in MASK: table(f'E1 ImageNet-1K 256x256, OpenOOD v1.5 lists, rows {rk} (seeds {SEEDS})', R, [f'{rk} {v}' for v in VAR])
    log('per seed (near s0 s1 s2, far s0 s1 s2):', {k: [round(x, 2) for x in v] for k, v in PS.items()})
    ci = boot(SC, SEEDS, [('trd', 'nounit')]); log('95% intervals (paired bootstrap, 2,000 draws, std rows):', ci)
    json.dump(dict(R=R, per_seed=PS, ci=ci, d_g=DG, seeds=SEEDS, n={k: len(PATHS[k]) for k in SETS},
                   L52_n={k: int(MASK['L52'][k].sum()) for k in SETS}, fresh_n={k: int(MASK['fresh'][k].sum()) for k in SETS}), open(FOUT, 'w'), indent=1)
    log('SX_U_EVAL_DONE e1', f'{time.time() - t0:.0f}s')

if mode == 'e2':
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    SJ = json.load(open(f'{U}/sets_u.json')); HEAD = {k: np.load(f'{U}/data/u256_{k}_head.npy') for k in SETS}
    def fields(H):
        w, h = H[:, 0], H[:, 1]
        return dict(short=np.minimum(w, h), long=np.maximum(w, h), quality=H[:, 5], progressive=H[:, 7], sampling=H[:, 8], format=H[:, 3], mode=H[:, 4], qmean=H[:, 6], bpp=H[:, 2] / (w * h))
    MAKE = ['short', 'long', 'quality', 'progressive', 'sampling', 'format', 'mode']; a2 = lambda y, x: (lambda a: max(a, 1 - a))(roc_auc_score(y, np.nan_to_num(x, nan=-1.0)))
    I = fields(HEAD['imagenet']); DESC, PROBE = {}, {}
    for k in SETS:
        O = fields(HEAD[k]); DESC[k] = dict(n=len(O['short']), short_pct=np.percentile(O['short'], [0, 5, 50, 95, 100]).tolist(), long_median=float(np.median(O['long'])),
                                           frac_short_ge_256=float((O['short'] >= 256).mean()), quality_pct=np.percentile(O['quality'], [5, 50, 95]).tolist(),
                                           progressive=float((O['progressive'] == 1).mean()), sampling={str(int(v)): int(c) for v, c in zip(*np.unique(O['sampling'], return_counts=True))},
                                           format={str(int(v)): int(c) for v, c in zip(*np.unique(O['format'], return_counts=True))}, bpp_median=float(np.median(O['bpp'])))
        if k == 'imagenet': continue
        y = np.r_[np.ones(len(I['short'])), np.zeros(len(O['short']))]; X = np.stack([np.r_[I[f], O[f]] for f in MAKE], 1)
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, cv=5, method='predict_proba')[:, 1]
        PROBE[k] = dict(fields={f: 100 * a2(y, np.r_[I[f], O[f]]) for f in MAKE + ['qmean', 'bpp']}, logreg_making=100 * float(roc_auc_score(y, p)))
        log(k, 'file probe', {f: round(v, 1) for f, v in PROBE[k]['fields'].items()}, 'logreg', round(PROBE[k]['logreg_making'], 1))
    log('header summary', json.dumps(DESC))
    sub = {k: np.asarray(SJ['sub'][k]) for k in SETS}; CT = {}
    Fb, Zb = g_bank(0); bf, bz, mu, sd = banks(Fb, Zb); SC = {0: {}}
    for k in SETS: Fq, Zq = load_rows(0, ROW(k)); SC[0][k] = score_all(Fq[sub[k]], Zq[sub[k]], bf, bz, mu, sd)
    CT['none'] = {v: summarize(SC, [0], v) for v in VAR}
    for c in ('half', 'quarter', 'grey'):
        A, B_ = load_rows(0, f'ctl-{c}-bank'), load_rows(0, f'ctl-{c}-bank__transp'); bfc, bzc, muc, sdc = banks(np.stack([A[0], B_[0]], 1), np.stack([A[1], B_[1]], 1))
        SC = {0: {k: score_all(*load_rows(0, f'ctl-{c}-{k}'), bfc, bzc, muc, sdc) for k in SETS}}; CT[c] = {v: summarize(SC, [0], v) for v in VAR}; CT[c]['d_g'] = [bfc[2], bzc[2]]
    for c in CT: table(f'E2 control {c} (seed 0; subsets of up to 5,000 images per set; bank processed alike)', CT[c], VAR)
    json.dump(dict(header=DESC, probe=PROBE, controls=CT), open(FOUT, 'w'), indent=1); log('SX_U_EVAL_DONE e2', f'{time.time() - t0:.0f}s')

if mode == 'e3':
    SJ = json.load(open(f'{U}/sets_u.json')); ST = {}
    for tag in ('adm256c', 'lsb256', 'dit256j'):
        D = json.load(open(f'{ROOT}/runs/tc3/depth_{tag}.json')); ST[tag] = dict(labels=D['labels'], A=D['A'], A_by_g=D['A_by_g'], order=ORI[1:], upright=int(np.argmax(D['A'])))
        log(tag, 'U', D['labels'][ST[tag]['upright']], 'discriminability at U:', dict(zip(ORI[1:], [round(a, 1) for a in D['A_by_g'][ST[tag]['upright']]])))
    G = f'{ROOT}/runs/sx/g/feat/s0/adm256c'; Fb = np.concatenate([np.load(f'{G}/bank_f_p{i}of4.npy') for i in range(4)]); Zb = np.concatenate([np.load(f'{G}/bank_z_p{i}of4.npy') for i in range(4)])
    mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
    nf = lambda X: F.normalize(torch.from_numpy(np.asarray(X)).to(dev).float(), dim=-1); nz = lambda X: torch.from_numpy((np.asarray(X, np.float32) - mu) / sd).to(dev)
    Bf, Bz = nf(Fb[:, 0]), nz(Zb[:, 0])
    @torch.no_grad()
    def dmin(Q, Bk, unit, own=None, bs=512):                # distance to the nearest upright bank image (own: the bank row of the query, left out)
        out = []
        for i in range(0, len(Q), bs):
            l = neg_log_dist(Q[i:i + bs], Bk, unit)
            if own is not None: l[torch.arange(len(l), device=dev), torch.as_tensor(own[i:i + bs], device=dev)] = -float('inf')
            out.append(torch.exp(-l.max(1).values))
        return torch.cat(out).cpu().numpy()
    TR = {}
    for g, (Q, Bk, unit) in dict(f=(nf, Bf, True), z=(nz, Bz, False)).items():
        Xs = Fb if g == 'f' else Zb; own = np.arange(2000); d0 = dmin(Q(Xs[:2000, 0]), Bk, unit, own)
        TR[g] = {o: auc(-d0, -dmin(Q(Xs[:2000, v]), Bk, unit, own)) for v, o in enumerate(ORI) if v > 0}
        log('bank images (first 2,000, left out) at U /', g, {o: round(a, 1) for o, a in TR[g].items()})
    TS, TAU = {}, {}
    for k in SETS:
        V = {o: load_rows(0, f'atl-{k}__{o}') for o in ORI}; TS[k] = {}
        for g, (Q, Bk, unit) in dict(f=(nf, Bf, True), z=(nz, Bz, False)).items():
            j = 0 if g == 'f' else 1; d0 = dmin(Q(V['id'][j]), Bk, unit); TS[k][g] = {o: auc(-d0, -dmin(Q(V[o][j]), Bk, unit)) for o in ORI[1:]}
        TAU[k] = dict(f=float(np.median((nf(V['id'][0]) - nf(V['transp'][0])).norm(dim=1).cpu().numpy())), z=float(np.median((nz(V['id'][1]) - nz(V['transp'][1])).norm(dim=1).cpu().numpy())))
        log(k, 'test images (1,000) /', {g: {o: round(a, 1) for o, a in TS[k][g].items()} for g in TS[k]}, 'median tau', {g: round(t, 4) for g, t in TAU[k].items()})
    TAU['bank'] = dict(f=float(np.median((nf(Fb[:, 0]) - nf(Fb[:, 6])).norm(dim=1).cpu().numpy())), z=float(np.median((nz(Zb[:, 0]) - nz(Zb[:, 6])).norm(dim=1).cpu().numpy())))
    json.dump(dict(stored=ST, bank_at_U=TR, test_sets=TS, median_tau=TAU), open(FOUT, 'w'), indent=1); log('SX_U_EVAL_DONE e3', f'{time.time() - t0:.0f}s')

if mode == 'e4':
    SJ = json.load(open(f'{U}/sets_u.json')); flip = np.asarray(SJ['flip'])
    A, B_ = load_rows(0, 'b100'), load_rows(0, 'b100__transp'); Fb, Zb = np.stack([A[0], B_[0]], 1), np.stack([A[1], B_[1]], 1); del A, B_
    Q = {k: load_rows(0, ROW(k)) for k in SETS} | {f'id__{fl}': load_rows(0, f'u-id__{fl}') for fl in ('vflip', 'hflip')}
    perm = np.random.RandomState(4).permutation(len(Fb)); R = {}
    for N in (1000, 2000, 5000, 10000, 20000, 50000, 100000):
        sel = perm[:N]; bf, bz, mu, sd = banks(Fb[sel], Zb[sel]); SC = {0: {k: score_all(*Q[k], bf, bz, mu, sd) for k in Q}}
        for v in ('trd', 'nounit'): R[f'N={N} {v}'] = summarize(SC, [0], v, flip=flip); R[f'N={N} {v}']['d_g'] = [bf[2], bz[2]]
        log('N', N, 'done', f'{time.time() - t0:.0f}s')
    table('E4 bank size (seed 0, std rows; banks from j256_imagenet_train100)', R, list(R))
    json.dump(dict(R=R), open(FOUT, 'w'), indent=1); log('SX_U_EVAL_DONE e4', f'{time.time() - t0:.0f}s')

if mode == 'cfs':
    SJ = json.load(open(f'{U}/sets_u.json')); SEEDS = [0, 1, 2]; flip = np.asarray(SJ['flip']); SC = {}
    names = {k: ROW(k) for k in SETS} | {f'id__{fl}': f'u-id__{fl}' for fl in ('vflip', 'hflip')}
    for s in SEEDS:
        D = f'{U}/cfs/s{s}/adm256c'; assert json.load(open(f'{D}/meta.json'))['hooks'] == json.load(open(f'{ROOT}/runs/sx/h/cfs_l7/s{s}/adm256c/meta.json'))['hooks']
        E = np.load(f'{U}/scores_e1_s{s}.npz'); SC[s] = {}
        for k, n in names.items():
            Z = [np.load(f'{D}/{n}__p{i}of4__scores.npz') for i in range(4)]; S = {v: E[f'{k}|{v}'] for v in VAR}
            S['cfs_diag'] = np.concatenate([z['diag'] for z in Z]).astype(np.float64); S['cfs_knn'] = np.concatenate([z['knn'] for z in Z]).astype(np.float64)
            assert len(S['cfs_diag']) == len(S['trd']), (s, k); SC[s][k] = S
    R = {v: summarize(SC, SEEDS, v, flip=flip) for v in ('trd', 'nounit', 'cfs_diag', 'cfs_knn')}; table('CFS (lambda 7, fp32) beside TRD, std rows, seeds 0-2', R, list(R))
    ci = boot(SC, SEEDS, [('trd', 'cfs_diag'), ('trd', 'cfs_knn')]); log('95% intervals (paired bootstrap, 2,000 draws):', ci)
    json.dump(dict(R=R, ci=ci), open(FOUT, 'w'), indent=1); log('SX_U_EVAL_DONE cfs', f'{time.time() - t0:.0f}s')
