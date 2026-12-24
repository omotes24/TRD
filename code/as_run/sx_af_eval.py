# sx_af_eval.py -- PROTOCOL_SX.md, addendum AF: the ONE evaluation on OOD data sets that the models of the ID data sets have never seen (it refuses to run twice).
#   Rows: TRD, the same without the unit, CFS, CFS-kNN (all frozen: banks, blocks, d_g, hooks and heads of the test evaluation).  ID images: those of the confirmation split (testd).
#   Metrics, bootstrap (2,000 resamples, the ID images resampled once per ID data set) and verdicts as code/sx_t_eval.py.      usage: python code/sx_af_eval.py <gpu>   -> runs/sx/af/af.json
import os, sys, json, time, hashlib
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_m_trd_score import build_bank, term
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; T = f'{R}/sx/t'; OUT = f'{R}/sx/af'; assert not os.path.exists(f'{OUT}/af.json') and not os.path.exists(f'{OUT}/af.started'), 'the evaluation of addendum AF ran already'
dev = torch.device(f'cuda:{int(sys.argv[1])}' if torch.cuda.is_available() else 'cpu'); t0 = time.time(); log = lambda *s: print(*s, flush=True)
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64']; SEEDS = [0, 1, 2]; NB = 2000; ROWS = ['no unit', 'CFS', 'CFS-kNN']; ALL = ['TRD'] + ROWS
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(t_(a), dim=-1)
def banks(t, sd):                                                    # code/sx_t_eval.py, unchanged
    CA = f'{R}/sx/nt/feat/s{sd}/{t}'; bf = build_bank(un(np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32)), unit=True)
    AP = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]]; mu, sg = AP[:, 0].mean(0), AP[:, 0].std(0) + 1e-6; bz = build_bank(t_((AP - mu) / sg))
    D = json.load(open(f'{R}/sx/n_final/meta_{t}_s{sd}.json'))['d']; assert abs(bf[2] - D['f']) < 1e-3 and abs(bz[2] - D['z']) < 1e-3, (t, sd, bf[2], bz[2], D)
    return bf, bz, mu, sg
def two(bf, bz, mu, sg, f, z):                                       # code/sx_t_eval.py, unchanged
    qf = un(np.asarray(f, np.float32)); qz = t_((z - mu) / sg); o = lambda b: torch.zeros_like(b[1])
    return ((bf[2] * term(qf, bf[0], bf[1], True, 64) + bz[2] * term(qz, bz[0], bz[1], False, 64)).cpu().numpy().astype(np.float64),
            (bf[2] * term(qf, bf[0], o(bf), True, 64) + bz[2] * term(qz, bz[0], o(bz), False, 64)).cpu().numpy().astype(np.float64))
def scores(t, sd, with_check):
    bf, bz, mu, sg = banks(t, sd); out = {}; chk = None
    def one(FD, CD, name):
        S = {}; S['TRD'], S['no unit'] = two(bf, bz, mu, sg, np.load(f'{FD}/tv/{name}.npy')[:, 0], np.load(f'{FD}/ap/{name}.npy'))
        z = np.load(f'{CD}/{name}__scores.npz'); assert len(z['knn']) == len(S['TRD']); S['CFS'] = z['diag'].astype(np.float64); S['CFS-kNN'] = z['knn'].astype(np.float64); return S
    idn = 'testd-' + IDD[t]; out['id'] = one(f'{T}/feat/s{sd}/{t}', f'{T}/cfs_l7/s{sd}/{t}', idn)
    if with_check:                                                   # the code path: one pair of the confirmation split must reproduce its stored AUROCs (all four rows, this seed is one of three)
        o = [r[0] for r in json.load(open(f'{T}/sets_{t}.json')) if r[0] != idn and '__' not in r[0] and 'synth' not in r[0]][0]; S = one(f'{T}/feat/s{sd}/{t}', f'{T}/cfs_l7/s{sd}/{t}', o)
        chk = (o[len('testd-'):], [auc(out['id'][r], S[r]) for r in ALL])
    for name, data, idx, pre in json.load(open(f'{OUT}/sets_{t}.json')): out[name[len('af-'):]] = one(f'{OUT}/feat/s{sd}/{t}', f'{OUT}/cfs_l7/s{sd}/{t}', name)
    del bf, bz; return out, chk
for t in TAGS:
    for sd in SEEDS: assert os.path.exists(f'{OUT}/feat/s{sd}/{t}/meta.json') and all(os.path.exists(f'{OUT}/cfs_l7/s{sd}/{t}/{r[0]}__scores.npz') for r in json.load(open(f'{OUT}/sets_{t}.json'))), (t, sd)
# ---- code path (no AUROC of the new sets yet): the stored AUROCs of one confirmation pair per ID data set
PRD = json.load(open(f'{T}/testd_pairs.json')); SC = {}; CHK = {}
for t in TAGS:
    cs = []
    for sd in SEEDS: SC[(t, sd)], c = scores(t, sd, True); cs.append(c)
    o = cs[0][0]; mine = np.mean([c[1] for c in cs], 0); ref = PRD[t][o]['full']; CHK[t] = [o, float(np.abs(mine - np.asarray(ref)).max())]
log('code path against the stored AUROCs of the confirmation split (largest difference over the four rows):', CHK); assert all(v[1] < 0.02 for v in CHK.values()), CHK
open(f'{OUT}/af.started', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
g = torch.Generator(device=dev); g.manual_seed(20261204)
def counts(n): ix = torch.randint(0, n, (NB, n), device=dev, generator=g); c = torch.zeros(NB, n, device=dev); c.scatter_add_(1, ix, torch.ones(NB, n, device=dev)); return c
P = {r: {} for r in ALL}; FP = {r: {} for r in ALL}; AB = {r: {} for r in ALL}; SETS = {}; ALLP = []
for t in TAGS:
    SETS[t] = [r[0][len('af-'):] for r in json.load(open(f'{OUT}/sets_{t}.json'))]; ALLP += [(t, o) for o in SETS[t]]; n = len(SC[(t, 0)]['id']['TRD']); W = counts(n)
    for o in SETS[t]:
        m = len(SC[(t, 0)][o]['TRD']); V = counts(m)
        for r in ALL:
            P[r][(t, o)] = float(np.mean([auc(SC[(t, sd)]['id'][r], SC[(t, sd)][o][r]) for sd in SEEDS])); FP[r][(t, o)] = float(np.mean([fpr95(SC[(t, sd)]['id'][r], SC[(t, sd)][o][r]) for sd in SEEDS])); acc = torch.zeros(NB, device=dev, dtype=torch.float64)
            for sd in SEEDS:
                x = torch.from_numpy(SC[(t, sd)]['id'][r]).to(dev); y = torch.from_numpy(SC[(t, sd)][o][r]).to(dev); G = ((x[:, None] > y[None, :]).float() + 0.5 * (x[:, None] == y[None, :]).float()); acc += ((W @ G) * V).sum(1).double() / (n * m)
            AB[r][(t, o)] = (100 * acc / len(SEEDS)).cpu().numpy()
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def verdict(r, k): dv = AB['TRD'][k] - AB[r][k]; lo, hi = np.percentile(dv, [2.5, 97.5]); df = P['TRD'][k] - P[r][k]; return 'w' if lo > 0 and df >= 0.05 else ('l' if hi < 0 and df <= -0.05 else 't')
idm = lambda r, t: float(np.mean([P[r][(t, o)] for o in SETS[t]])); idb = lambda r, t: np.mean([AB[r][(t, o)] for o in SETS[t]], 0)
RES = dict(seeds=SEEDS, bootstrap=NB, n_pairs=len(ALLP), code_path_check=CHK, sets=SETS, ids={r: [idm(r, t) for t in TAGS] for r in ALL}, mean={r: float(np.mean([idm(r, t) for t in TAGS])) for r in ALL},
           fpr={r: [float(np.mean([FP[r][(t, o)] for o in SETS[t]])) for t in TAGS] for r in ALL}, rows={}, pairs={t: {o: dict(auroc={r: P[r][(t, o)] for r in ALL}, fpr={r: FP[r][(t, o)] for r in ALL},
           gain=[P['TRD'][(t, o)] - P['no unit'][(t, o)]] + ci(AB['TRD'][(t, o)] - AB['no unit'][(t, o)]), verdict={r: verdict(r, (t, o)) for r in ROWS}) for o in SETS[t]} for t in TAGS})
for r in ROWS:
    v = [verdict(r, k) for k in ALLP]; d = np.mean([idb('TRD', t) - idb(r, t) for t in TAGS], 0)
    RES['rows'][r] = dict(wtl=[v.count('w'), v.count('t'), v.count('l')], d_mean=[RES['mean']['TRD'] - RES['mean'][r]] + ci(d), d_ids=[[idm('TRD', t) - idm(r, t)] + ci(idb('TRD', t) - idb(r, t)) for t in TAGS])
s = json.dumps(RES, separators=(',', ':'), ensure_ascii=True); open(f'{OUT}/af.json', 'w').write(s); log('MD5 af', hashlib.md5(s.encode()).hexdigest(), len(s))
f1 = lambda v: ' '.join(f'{x:6.2f}' for x in v)
for r in ALL: log(f'{r:8s} per ID', f1(RES['ids'][r]), '| mean', f"{RES['mean'][r]:.2f}", '' if r == 'TRD' else f"| TRD - row {f1(RES['rows'][r]['d_mean'])} | W/T/L {RES['rows'][r]['wtl']}")
for t in TAGS:
    for o in SETS[t]: p = RES['pairs'][t][o]; log(f'{t:9s} {o:22s}', ' '.join(f"{r} {p['auroc'][r]:.1f}" for r in ALL), '| gain', f1(p['gain']), p['verdict'])
log('SX_AF_EVAL_DONE', f'{time.time() - t0:.0f}s')
