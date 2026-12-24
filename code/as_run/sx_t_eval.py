# sx_t_eval.py -- PROTOCOL_T.md, part 1: the ONE evaluation of the split testd (it refuses to run twice).  Rows: TRD (the reference implementation code/sx_m_trd_score.py with the
#   stored bank of the test evaluation: the upright and the transposed views of runs/sx/nt/feat), no unit (tau removed), CFS (diagonal head), CFS-kNN (runs/sx/t/cfs_l7).
#   Metrics and paired bootstrap as code/sx_r_sum.py.  Before any AUROC: the code path must reproduce the stored test2 terms of the ID set (seed 0; no AUROC of test2 is computed).
#   usage: python code/sx_t_eval.py <gpu>   -> runs/sx/t/testd.json, testd_pairs.json
import os, sys, json, time, hashlib
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
from decimal import Decimal, ROUND_HALF_UP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_m_trd_score import build_bank, term
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; OUT = f'{R}/sx/t'; assert not os.path.exists(f'{OUT}/testd.json') and not os.path.exists(f'{OUT}/testd.started'), 'the evaluation of testd ran already'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); t0 = time.time(); log = lambda *s: print(*s, flush=True)
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; SEEDS = [0, 1, 2]; NB = 2000; ROWS = ['no unit', 'CFS', 'CFS-kNN']
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
r2 = lambda v: None if v is None else float(Decimal(repr(float(v))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(t_(a), dim=-1)
def banks(t, sd):
    CA = f'{R}/sx/nt/feat/s{sd}/{t}'; bf = build_bank(un(np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32)), unit=True)       # views: 0 = upright, 6 = transposed
    AP = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]]; mu, sg = AP[:, 0].mean(0), AP[:, 0].std(0) + 1e-6; bz = build_bank(t_((AP - mu) / sg))
    D = json.load(open(f'{R}/sx/n_final/meta_{t}_s{sd}.json'))['d']; assert abs(bf[2] - D['f']) < 1e-3 and abs(bz[2] - D['z']) < 1e-3, (t, sd, bf[2], bz[2], D)
    return bf, bz, mu, sg
def two(bf, bz, mu, sg, f, z):                       # TRD and the same without the unit, from the raw features of a set (neighbour search in batches of 64, as code/sx_n_final_terms.py)
    qf = un(np.asarray(f, np.float32)); qz = t_((z - mu) / sg); o = lambda b: torch.zeros_like(b[1])
    return ((bf[2] * term(qf, bf[0], bf[1], True, 64) + bz[2] * term(qz, bz[0], bz[1], False, 64)).cpu().numpy().astype(np.float64),
            (bf[2] * term(qf, bf[0], o(bf), True, 64) + bz[2] * term(qz, bz[0], o(bz), False, 64)).cpu().numpy().astype(np.float64))
# ---- the code path against the stored terms of the test evaluation (ID set of test2, seed 0): the reference row 'ours' of code/sx_r_sum.py is d_f hb|transp|f + d_z hb|transp|z
chk = {}
for t in TAGS:
    bf, bz, mu, sg = banks(t, 0); CA = f'{R}/sx/nt/feat/s0/{t}'; s = f'test2-{IDD[t]}'; Nn = np.load(f'{R}/sx/n_final/terms_{t}_s0.npz')
    a, b = two(bf, bz, mu, sg, np.load(f'{CA}/tv/{s}.npy')[:, 0], np.load(f'{CA}/ap/{s}.npy')); ref = lambda k: bf[2] * Nn[f'{k}|f|{s}'].astype(np.float64) + bz[2] * Nn[f'{k}|z|{s}'].astype(np.float64)
    chk[t] = [float(np.abs(a - ref('hb|transp')).max()), float(np.abs(b - ref('hlu')).max())]; del bf, bz; torch.cuda.empty_cache()
log('code path against the stored test2 terms (max abs difference of the score; TRD, no unit):', chk); assert all(max(v) < 1e-3 for v in chk.values()), chk
open(f'{OUT}/testd.started', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
def scores(t, sd):
    FD = f'{OUT}/feat/s{sd}/{t}'; rows = json.load(open(f'{OUT}/sets_{t}.json')); M = json.load(open(f'{FD}/meta.json')); assert M['sets'] == [r[0] for r in rows]; bf, bz, mu, sg = banks(t, sd); out = {}
    for name, data, idx, pre in rows:
        S = {}; S['TRD'], S['no unit'] = two(bf, bz, mu, sg, np.load(f'{FD}/tv/{name}.npy')[:, 0], np.load(f'{FD}/ap/{name}.npy'))
        z = np.load(f'{OUT}/cfs_l7/s{sd}/{t}/{name}__scores.npz'); assert np.array_equal(z['idx'], np.asarray(idx, np.int64)) and len(z['knn']) == len(S['TRD']) == len(idx), (t, sd, name)
        S['CFS'] = z['diag'].astype(np.float64); S['CFS-kNN'] = z['knn'].astype(np.float64); out[name[len('testd-'):]] = S
    del bf, bz; torch.cuda.empty_cache(); return out
g = torch.Generator(device=dev); g.manual_seed(20261127)
def counts(n): ix = torch.randint(0, n, (NB, n), device=dev, generator=g); c = torch.zeros(NB, n, device=dev); c.scatter_add_(1, ix, torch.ones(NB, n, device=dev)); return c
ALL = ['TRD'] + ROWS; P = {r: {} for r in ALL}; FP = {r: {} for r in ALL}; AB = {r: {} for r in ALL}; NAT = {}; ALLP = []; SEEDM = np.zeros((len(TAGS), len(SEEDS))); PL = {}
for it, t in enumerate(TAGS):
    idn = IDD[t]; names = [r[0][len('testd-'):] for r in json.load(open(f'{OUT}/sets_{t}.json'))]; hf = idn + '__hflip'; pairs = [n for n in names if n not in (idn, hf)]; PL[t] = pairs
    NAT[t] = [o for o in pairs if '__' not in o and 'synth' not in o]; ALLP += [(t, o) for o in pairs]
    SC = {sd: scores(t, sd) for sd in SEEDS}; n = len(SC[0][idn]['TRD']); W = counts(n)
    for o in pairs + [hf]:
        m = len(SC[0][o]['TRD']); V = counts(m)
        for r in ALL:
            P[r][(t, o)] = float(np.mean([auc(SC[sd][idn][r], SC[sd][o][r]) for sd in SEEDS])); FP[r][(t, o)] = float(np.mean([fpr95(SC[sd][idn][r], SC[sd][o][r]) for sd in SEEDS])); acc = torch.zeros(NB, device=dev, dtype=torch.float64)
            for sd in SEEDS:
                x = torch.from_numpy(SC[sd][idn][r]).to(dev); y = torch.from_numpy(SC[sd][o][r]).to(dev); G = ((x[:, None] > y[None, :]).float() + 0.5 * (x[:, None] == y[None, :]).float()); acc += ((W @ G) * V).sum(1).double() / (n * m)
            AB[r][(t, o)] = (100 * acc / len(SEEDS)).cpu().numpy()
    SEEDM[it] = [np.mean([auc(SC[sd][idn]['TRD'], SC[sd][o]['TRD']) for o in NAT[t]]) for sd in SEEDS]; log(t, f'{len(pairs)} pairs ({len(NAT[t])} natural)', f'{time.time() - t0:.0f}s')
assert len(ALLP) == 51, len(ALLP)
five = lambda r: np.mean([np.mean([AB[r][(t, o)] for o in NAT[t]], 0) for t in TAGS], 0); ci = lambda v: [r2(np.percentile(v, 2.5)), r2(np.percentile(v, 97.5))]; F0 = five('TRD')
def verdict(r, k): dv = AB['TRD'][k] - AB[r][k]; lo, hi = np.percentile(dv, [2.5, 97.5]); df = P['TRD'][k] - P[r][k]; return 'w' if lo > 0 and df >= 0.05 else ('l' if hi < 0 and df <= -0.05 else 't')
def summary(r):
    ids = [float(np.mean([P[r][(t, o)] for o in NAT[t]])) for t in TAGS]; vf = [P[r][(t, IDD[t] + '__vflip')] for t in TAGS]; hfv = [P[r][(t, IDD[t] + '__hflip')] for t in TAGS]; fp = [float(np.mean([FP[r][(t, o)] for o in NAT[t]])) for t in TAGS]
    return dict(ids=[r2(v) for v in ids], mean=r2(np.mean(ids)), mean_full=float(np.mean(ids)), vflip=[r2(v) for v in vf], vflip_mean=r2(np.mean(vf)), hflip=[r2(v) for v in hfv], hflip_mean=r2(np.mean(hfv)), fpr=[r2(v) for v in fp], fpr_mean=r2(np.mean(fp)))
RES = dict(split='testd', seeds=SEEDS, n_pairs=len(ALLP), bootstrap=NB, code_path_check=chk, TRD=summary('TRD'), rows={})
RES['TRD']['ci'] = ci(F0); RES['TRD']['seeds'] = [r2(v) for v in SEEDM.mean(0)]; RES['TRD']['fpr_ci'] = None
for r in ROWS:
    o = summary(r); v = [verdict(r, k) for k in ALLP]; o['wtl'] = [v.count('w'), v.count('t'), v.count('l')]; o['d5'] = [r2(RES['TRD']['mean_full'] - o['mean_full'])] + ci(F0 - five(r))
    df = [P['TRD'][k] - P[r][k] for k in ALLP]; o['cmp'] = [sum(d >= 0.05 for d in df), sum(abs(d) < 0.05 for d in df), sum(d <= -0.05 for d in df)]
    o['d_ids'] = [[r2(np.mean([P['TRD'][(t, q)] - P[r][(t, q)] for q in NAT[t]]))] + ci(np.mean([AB['TRD'][(t, q)] - AB[r][(t, q)] for q in NAT[t]], 0)) for t in TAGS]; RES['rows'][r] = o
PR = {t: {('__hflip' if o.endswith('__hflip') else o): dict(o=r2(P['TRD'][(t, o)]), n=[r2(P['no unit'][(t, o)]), verdict('no unit', (t, o))], c=[r2(P['CFS'][(t, o)]), verdict('CFS', (t, o))], k=[r2(P['CFS-kNN'][(t, o)]), verdict('CFS-kNN', (t, o))],
                                                              full=[P[r][(t, o)] for r in ALL], fpr=[r2(FP[r][(t, o)]) for r in ALL]) for o in PL[t] + [IDD[t] + '__hflip']} for t in TAGS}
for nm, obj in (('testd', RES), ('testd_pairs', PR)):
    s = json.dumps(obj, separators=(',', ':'), ensure_ascii=True); open(f'{OUT}/{nm}.json', 'w').write(s); log('MD5', nm, hashlib.md5(s.encode()).hexdigest(), len(s))
B = RES['TRD']; log('testd  TRD', B['ids'], 'mean', B['mean'], B['ci'], '| FPR95', B['fpr_mean'], '| upside-down', B['vflip_mean'], '| mirrored', B['hflip_mean'], '| seeds', B['seeds'])
for r in ROWS: o = RES['rows'][r]; log(f'testd  {r:8s}', o['ids'], 'mean', o['mean'], '| FPR95', o['fpr_mean'], '| upside-down', o['vflip_mean'], '| mirrored', o['hflip_mean'], '| TRD - row', o['d5'], '| W/T/L', o['wtl'], '| by 0.05', o['cmp'], '| per ID', o['d_ids'])
log('SX_T_EVAL_DONE', f'{time.time() - t0:.0f}s')
