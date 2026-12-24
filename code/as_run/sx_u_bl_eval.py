# sx_u_bl_eval.py -- PROTOCOL_U.md, addendum 2: the evaluation of DiffPath, MSMA* and GEPC beside TRD, no unit and CFS on the bl- images
#   (1,000 per set; runs once and refuses to run twice).  Fits use ID train images only (bl-cal; GEPC: its own fit).
#   DiffPath-6D as eval_6d.py of github.com/clear-nus/diffpath: features = the step sums of eps, eps^2, eps^3, deps/dt, (deps/dt)^2,
#     (deps/dt)^3; Pipeline(StandardScaler, GaussianMixture) with GridSearchCV(n_components [50, 100], covariance [full, tied, diag,
#     spherical], max_iter [200], cv 10), refit on all calibration images; score = log-likelihood (ID high).  random_state 0.
#   MSMA*: the ten score norms with the same GMM recipe (MSMA's GMM variant).   GEPC: the official score, negated (ID high).
#   TRD, no unit (scores_e1_s<seed>.npz) and CFS diag / kNN head (runs/sx/u/cfs) on the same images, seeds 0-2 averaged.
#   AUROC / FPR95 as code/sx_g_eval.py; near = mean(SSB-hard, NINCO), far = mean(iNaturalist, Textures, OpenImage-O); paired bootstrap
#   (2,000 draws) of TRD minus every other row; cost: network evaluations per test image and measured seconds per image.
#   usage: python code/sx_u_bl_eval.py      -> runs/sx/u/bl.json
import os, sys, json, time
import numpy as np
from scipy.stats import rankdata
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); U = f'{ROOT}/runs/sx/u'; OD = f'{U}/bl'; FOUT = f'{U}/bl.json'
assert not os.path.exists(FOUT), 'the evaluation has been run already'
log = lambda *s: print(*s, flush=True); t0 = time.time()
SETS = ['imagenet', 'ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; OOD = SETS[1:]; NEAR, FAR = OOD[:2], OOD[2:]
ROW = lambda k: 'u-id' if k == 'imagenet' else f'u-ood-{k}'
R = json.load(open(f'{U}/sets_bl.json')); POS = {r[0][3:]: np.asarray(r[2], np.int64) for r in R['test']}


def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())


def parts(method, name, n0):
    Z = [np.load(f'{OD}/{method}/{name}_p{i}of{n0}.npz') for i in range(n0)]
    out = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files if k not in ('sec_per_image', 't_ms', 'sig_ms', 't_dp')}
    out['sec'] = float(np.mean([float(z['sec_per_image']) for z in Z])); return out


def gmm_fit(F):
    pipe = Pipeline([('scaler', StandardScaler()), ('GMM', GaussianMixture(random_state=0))])
    g = GridSearchCV(pipe, {'GMM__n_components': [50, 100], 'GMM__covariance_type': ['full', 'tied', 'diag', 'spherical'], 'GMM__max_iter': [200]}, cv=10, n_jobs=5)
    g.fit(F); return g.best_estimator_, g.best_params_


N0 = {'dp': 2, 'ms': 2, 'gepc': 2}
S, COST = {}, {}                                  # S[method][seed][set] = ID-high scores on the bl- images
dp6 = lambda d: np.column_stack([d['e1'].sum(1), d['e2'].sum(1), d['e3'].sum(1), d['d1'].sum(1), d['d2'].sum(1), d['d3'].sum(1)])
cal = parts('dp', 'bl-cal', N0['dp']); est, bp = gmm_fit(dp6(cal)); S['DiffPath'] = {0: {}}; sec = []
for k in SETS:
    d = parts('dp', f'bl-{k}', N0['dp']); assert np.array_equal(d['idx'], POS[k]); S['DiffPath'][0][k] = est.score_samples(dp6(d)); sec.append(d['sec'])
COST['DiffPath'] = dict(nfe=10, sec=float(np.mean(sec)), gmm=bp); log('DiffPath GMM', bp, f'{time.time() - t0:.0f}s')
cal = parts('ms', 'bl-cal', N0['ms']); est, bp = gmm_fit(cal['msn']); S['MSMA*'] = {0: {}}; sec = []
for k in SETS:
    d = parts('ms', f'bl-{k}', N0['ms']); assert np.array_equal(d['idx'], POS[k]); S['MSMA*'][0][k] = est.score_samples(d['msn']); sec.append(d['sec'])
COST['MSMA*'] = dict(nfe=10, sec=float(np.mean(sec)), gmm=bp); log('MSMA* GMM', bp, f'{time.time() - t0:.0f}s')
S['GEPC'] = {0: {}}; sec = []
for k in SETS:
    d = parts('gepc', f'bl-{k}', N0['gepc']); assert np.array_equal(d['idx'], POS[k]); S['GEPC'][0][k] = -d['score_ood_high'].astype(np.float64); sec.append(d['sec'])
sys.path.insert(0, f"{ROOT}/ext/gepc_repo"); import torch
F = torch.load(f'{OD}/gepc/fit.pt', weights_only=False); COST['GEPC'] = dict(sec=float(np.mean(sec)), kept_t=sorted(F['state']['_t_kept']), t=F['state']['_t_final'], w_t=F['state']['_w_t'])
for s in (0, 1, 2):
    E = np.load(f'{U}/scores_e1_s{s}.npz'); CD = f'{U}/cfs/s{s}/adm256c'
    for nm, key in (('TRD', 'trd'), ('no unit', 'nounit')): S.setdefault(nm, {})[s] = {k: E[f'{k}|{key}'][POS[k]] for k in SETS}
    for k in SETS:
        Z = [np.load(f'{CD}/{ROW(k)}__p{i}of4__scores.npz') for i in range(4)]
        for nm, key in (('CFS (diag)', 'diag'), ('CFS (kNN head)', 'knn')): S.setdefault(nm, {}).setdefault(s, {})[k] = np.concatenate([z[key] for z in Z]).astype(np.float64)[POS[k]]
ROWS = ['TRD', 'no unit', 'CFS (diag)', 'CFS (kNN head)', 'DiffPath', 'MSMA*', 'GEPC']; RES = {}
for r in ROWS:
    sd = sorted(S[r]); A = {k: float(np.mean([auc(S[r][s]['imagenet'], S[r][s][k]) for s in sd])) for k in OOD}; Fp = {k: float(np.mean([fpr95(S[r][s]['imagenet'], S[r][s][k]) for s in sd])) for k in OOD}
    RES[r] = dict(pairs=A, fpr95=Fp, near=float(np.mean([A[k] for k in NEAR])), far=float(np.mean([A[k] for k in FAR])), near_fpr95=float(np.mean([Fp[k] for k in NEAR])), far_fpr95=float(np.mean([Fp[k] for k in FAR])), seeds=sd)
log(f'\n== Addendum 2: 1,000 images per set (bl- rows), ImageNet 256x256 ADM')
log(f'{"":16s}{"near":>7s}{"far":>7s}{"FPRn":>6s}{"FPRf":>6s}  ' + ' '.join(f'{k[:9]:>9s}' for k in OOD))
for r in ROWS: x = RES[r]; log(f'{r:16s}{x["near"]:7.2f}{x["far"]:7.2f}{x["near_fpr95"]:6.1f}{x["far_fpr95"]:6.1f}  ' + ' '.join(f'{x["pairs"][k]:9.2f}' for k in OOD))
rng = np.random.RandomState(0); B = {}; nid = len(POS['imagenet'])
for b in range(2000):
    I = rng.randint(0, nid, nid); J = {k: rng.randint(0, len(POS[k]), len(POS[k])) for k in OOD}
    A = {r: {k: np.mean([auc(S[r][s]['imagenet'][I], S[r][s][k][J[k]]) for s in sorted(S[r])]) for k in OOD} for r in ROWS}
    for r in ROWS[1:]:
        for nm, L in (('near', NEAR), ('far', FAR)): B.setdefault(f'TRD - {r} {nm}', []).append(np.mean([A['TRD'][k] - A[r][k] for k in L]))
    if b % 200 == 0: log('   bootstrap', b, f'{time.time() - t0:.0f}s')
CI = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}; log('95% intervals:', {k: [round(v[0], 2), round(v[1], 2)] for k, v in CI.items()})
COST.update({'TRD': dict(nfe='one pass stopped at X (0.54 of a pass), fp16'), 'CFS': dict(nfe='one full pass, fp32')}); log('cost', COST)
json.dump(dict(R=RES, ci=CI, cost=COST, n={k: len(POS[k]) for k in SETS}), open(FOUT, 'w'), indent=1, default=str); log('SX_U_BL_EVAL_DONE', f'{time.time() - t0:.0f}s')
