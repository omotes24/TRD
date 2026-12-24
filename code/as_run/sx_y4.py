# sx_y4.py -- PROTOCOL_Y.md Y4: Proposition 1 of the manuscript as a predictor of the pairs where the unit helps.  ONE run (it refuses to run twice).
#   Per image the two parts of TRD: s_r = 'no unit' (d_f sum_k w_k (-log r_f) + d_z ...), s_tau = TRD - s_r.  Per pair (ID set I, OOD set O) and seed:
#     m_r = mean_I s_r - mean_O s_r, m_tau likewise; v_r = var_I s_r + var_O s_r, v_tau likewise; c = cov_I + cov_O (population moments)
#     predicted AUROC(s_r + s_tau) = Phi((m_r + m_tau) / sqrt(v_r + v_tau + 2c)) (eq. two), predicted AUROC(s_r) = Phi(m_r / sqrt(v_r)); predicted gain = difference
#     (for m_r > 0 its sign is the condition (eq. cond)).  Seed means.
#   Observed: AUROC of TRD and of no unit (seed means); significance of the observed gain: DeLong's paired interval (seed-averaged placements), and for
#   the split testd also the stored bootstrap verdicts of code/sx_t_eval.py.
#   Groups (registered): testd (51 pairs, the five U-Nets; parts recomputed from the stored descriptors with the code path of code/sx_t_eval.py, checked against
#   runs/sx/t/testd_pairs.json), E1-ADM, E1-DiT-V1, E1-DiT-V2 (stored per-image scores), testd-UViT-V1, testd-UViT-V2 (recomputed from runs/sx/w/feat).
#   Reported apart (added after their evaluations): Y1 models, Y3 (EDM2-512).
#   usage: python code/sx_y4.py <gpu>        -> runs/sx/y/y4/y4.json
import os, sys, json, time
import numpy as np, torch
from scipy.stats import norm, spearmanr, pearsonr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_y_lib import auc, banks, score_all, delong_paired
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; OD = f'{R}/sx/y/y4'; os.makedirs(OD, exist_ok=True); FOUT = f'{OD}/y4.json'
assert not os.path.exists(FOUT), 'Y4 ran already'; open(f'{OD}/y4.started', 'x').write(time.strftime('%FT%TZ', time.gmtime()))
dev = torch.device(f'cuda:{int(sys.argv[1])}'); log = lambda *s: print(*s, flush=True); t0 = time.time(); SEEDS = [0, 1, 2]
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
PAIRS = []          # (group, pair name, {seed: (sr_I, st_I, sr_O, st_O)})


def add(group, name, D): PAIRS.append((group, name, D))


# ---- testd: the five U-Nets of the paper (code path of code/sx_t_eval.py banks / two)
TP = json.load(open(f'{R}/sx/t/testd_pairs.json')); CHK = {}
for t in TAGS:
    rows = json.load(open(f'{R}/sx/t/sets_{t}.json')); names = [r[0][len('testd-'):] for r in rows]; idn = IDD[t]; hf = idn + '__hflip'; pairs = [n for n in names if n not in (idn, hf)]; S = {}
    for sd in SEEDS:
        CA = f'{R}/sx/nt/feat/s{sd}/{t}'; Fb = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32); Zb = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]]
        bf, bz, mu, sg = banks(Fb, Zb, dev); D = json.load(open(f'{R}/sx/n_final/meta_{t}_s{sd}.json'))['d']; assert abs(bf[2] - D['f']) < 1e-3 and abs(bz[2] - D['z']) < 1e-3
        FD = f'{R}/sx/t/feat/s{sd}/{t}'; S[sd] = {n: score_all(np.load(f'{FD}/tv/testd-{n}.npy')[:, 0], np.load(f'{FD}/ap/testd-{n}.npy'), bf, bz, mu, sg, dev) for n in names}
        del bf, bz; torch.cuda.empty_cache()
    for o in pairs:
        add('testd', f'{t}/{o}', {sd: (S[sd][idn]['nounit'], S[sd][idn]['unit'], S[sd][o]['nounit'], S[sd][o]['unit']) for sd in SEEDS})
        ob = [float(np.mean([auc(S[sd][idn][r], S[sd][o][r]) for sd in SEEDS])) for r in ('trd', 'nounit')]; st = TP[t][o]['full'][:2]; CHK[f'{t}/{o}'] = max(abs(a - b) for a, b in zip(ob, st))
    log('testd', t, len(pairs), 'pairs', f'{time.time() - t0:.0f}s')
log('testd: recomputed against the stored AUROCs, max abs difference', max(CHK.values())); assert max(CHK.values()) < 0.01, sorted(CHK.items(), key=lambda kv: -kv[1])[:5]
assert len([p for p in PAIRS if p[0] == 'testd']) == 51


# ---- stored per-image scores: E1 ADM, DiT V1/V2; Y1, Y3 when present
def from_npz(group, pat, idk, ood, flipmask=None, flips=()):
    E = {sd: np.load(pat.format(s=sd)) for sd in SEEDS}
    for o in ood: add(group, o, {sd: (E[sd][f'{idk}|nounit'], E[sd][f'{idk}|unit'], E[sd][f'{o}|nounit'], E[sd][f'{o}|unit']) for sd in SEEDS})
    for fl in flips:
        m = slice(None) if flipmask is None else flipmask
        add(group, fl, {sd: (E[sd][f'{idk}|nounit'][m], E[sd][f'{idk}|unit'][m], E[sd][f'{fl}|nounit'], E[sd][f'{fl}|unit']) for sd in SEEDS})


FLIP = np.asarray(json.load(open(f'{R}/sx/u/sets_u.json'))['flip']); E1 = ['ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']
from_npz('E1-ADM', f'{R}/sx/u/scores_e1_s{{s}}.npz', 'imagenet', E1, FLIP, ('id__vflip', 'id__hflip'))
for V in ('V1', 'V2'): from_npz(f'E1-DiT-{V}', f'{R}/sx/v/scores_e1_{V}_s{{s}}.npz', 'imagenet', E1, FLIP, ('id__vflip', 'id__hflip'))

# ---- U-ViT V1 / V2 (recomputed from the stored descriptors of addendum W, as code/sx_w_eval.py)
W = f'{R}/sx/w'; UW = json.load(open(f'{W}/rule.json'))['U']; ROWW = [r[0] for r in json.load(open(f'{R}/sx/t/sets_edmc10.json'))]; IDW = 'testd-cifar10_test'
ldw = lambda s, n: (np.load(f'{W}/feat/s{s}/{n}_f.npy'), np.load(f'{W}/feat/s{s}/{n}_z.npy'))
for V, nz in (('V1', 13), ('V2', UW + 1)):
    S = {}
    for s in SEEDS:
        (Fi, Zi), (Ft, Zt) = ldw(s, 'bank-id'), ldw(s, 'bank-transp'); bf, bz, mu, sg = banks(np.stack([Fi, Ft], 1), np.stack([Zi, Zt], 1)[..., :nz], dev)
        S[s] = {n: score_all(ldw(s, n)[0], ldw(s, n)[1][:, :nz], bf, bz, mu, sg, dev) for n in ROWW}; del bf, bz; torch.cuda.empty_cache()
    for o in ROWW:
        if o != IDW: add(f'testd-UViT-{V}', o[len('testd-'):], {s: (S[s][IDW]['nounit'], S[s][IDW]['unit'], S[s][o]['nounit'], S[s][o]['unit']) for s in SEEDS})
REG = sorted({p[0] for p in PAIRS}); log('registered groups', REG, len(PAIRS), 'pairs', f'{time.time() - t0:.0f}s')

Y1 = f'{R}/sx/y/y1'
for m in ('a000', 'a010', 'a025', 'a050', 'fmnist_s'):
    if all(os.path.exists(f'{Y1}/scores_{m}_s{s}.npz') for s in SEEDS):
        names = [r[0] for r in json.load(open(f'{R}/sx/t/sets_fmnist.json'))]; idk = 'testd-g32_fmnist_test'
        from_npz(f'Y1-{m}', f'{Y1}/scores_{m}_s{{s}}.npz', idk, [n for n in names if n not in (idk, idk + '__hflip')])
if all(os.path.exists(f'{R}/sx/y/y3/scores_s{s}.npz') for s in SEEDS):
    from_npz('Y3-EDM2-512', f'{R}/sx/y/y3/scores_s{{s}}.npz', 'imagenet', E1, slice(0, 1000), ('id__vflip', 'id__hflip'))


# ---- Proposition 1 per pair
def moments(a, b, c, d):
    m_r, m_t = a.mean() - c.mean(), b.mean() - d.mean(); v_r, v_t = a.var() + c.var(), b.var() + d.var()
    cv = np.mean((a - a.mean()) * (b - b.mean())) + np.mean((c - c.mean()) * (d - d.mean())); return m_r, m_t, v_r, v_t, cv


def predict(m_r, m_t, v_r, v_t, cv):
    pb = 100 * norm.cdf((m_r + m_t) / np.sqrt(max(v_r + v_t + 2 * cv, 1e-30))); pn = 100 * norm.cdf(m_r / np.sqrt(max(v_r, 1e-30))); return pb, pn


def delong_diff(D):
    """TRD (= s_r + s_tau) against no unit (s_r) on the same images: DeLong's paired interval of the seed-averaged placements"""
    return delong_paired({sd: (a + b, c + d, a, c) for sd, (a, b, c, d) in D.items()})


ROWS = []
for g, name, D in PAIRS:
    P = [moments(*D[sd]) for sd in SEEDS]; pr = [predict(*p) for p in P]
    ob = [auc(D[sd][0] + D[sd][1], D[sd][2] + D[sd][3]) for sd in SEEDS]; on = [auc(D[sd][0], D[sd][2]) for sd in SEEDS]; dif, ci = delong_diff(D)
    mm = np.mean(P, 0); row = dict(group=g, pair=name, m_r=float(mm[0]), m_tau=float(mm[1]), v_r=float(mm[2]), v_tau=float(mm[3]), c=float(mm[4]),
                                    z_tau=float(mm[1] / np.sqrt(mm[2])), pred_trd=float(np.mean([p[0] for p in pr])), pred_nounit=float(np.mean([p[1] for p in pr])),
                                    obs_trd=float(np.mean(ob)), obs_nounit=float(np.mean(on)), delong=[float(dif)] + [float(v) for v in ci], n_id=len(D[0][0]), n_ood=len(D[0][2]))
    row['pred_gain'] = row['pred_trd'] - row['pred_nounit']; row['obs_gain'] = row['obs_trd'] - row['obs_nounit']; row['sig'] = bool(ci[0] > 0 or ci[1] < 0)
    row['cond'] = (bool(row['m_tau'] / row['m_r'] > np.sqrt((row['v_r'] + row['v_tau'] + 2 * row['c']) / row['v_r']) - 1) if row['m_r'] > 0 and row['v_r'] > 0 else None)
    if g == 'testd':
        t, o = name.split('/'); v = TP[t][o]['n'][1]; row['boot_verdict'] = v; row['sig_boot'] = v in ('w', 'l')
    ROWS.append(row)


def halves_and_few(g, name, D, rng):
    """(c) moments from one random half, observed gain on the other half; (d) moments from n OOD images (all ID), sign of the full observed gain"""
    nI, nO = len(D[0][0]), len(D[0][2]); hi = rng.permutation(nI); ho = rng.permutation(nO); A = (hi[:nI // 2], ho[:nO // 2]); B = (hi[nI // 2:], ho[nO // 2:])
    pa = np.mean([np.subtract(*predict(*moments(D[s][0][A[0]], D[s][1][A[0]], D[s][2][A[1]], D[s][3][A[1]]))) for s in SEEDS])
    ob = np.mean([auc(D[s][0][B[0]] + D[s][1][B[0]], D[s][2][B[1]] + D[s][3][B[1]]) - auc(D[s][0][B[0]], D[s][2][B[1]]) for s in SEEDS])
    few = {}
    for n in (10, 20, 50, 100):
        if n >= nO: continue
        sg = []
        for _ in range(200):
            j = rng.choice(nO, n, replace=False); sg.append(np.mean([np.subtract(*predict(*moments(D[s][0], D[s][1], D[s][2][j], D[s][3][j]))) for s in SEEDS]))
        few[n] = np.asarray(sg)
    return float(pa), float(ob), few


rng = np.random.RandomState(5)
for row, (g, name, D) in zip(ROWS, PAIRS):
    pa, ob, few = halves_and_few(g, name, D, rng); row['half_pred_gain'] = pa; row['half_obs_gain'] = ob
    row['few_correct'] = {str(n): float(np.mean(np.sign(v) == np.sign(row['obs_gain']))) for n, v in few.items()}


def summary(rows, sigkey='sig'):
    if not rows: return None
    S = [r for r in rows if r[sigkey]]; agree = [np.sign(r['pred_gain']) == np.sign(r['obs_gain']) for r in S]
    hs = [np.sign(r['half_pred_gain']) == np.sign(r['half_obs_gain']) for r in S]
    return dict(n=len(rows), n_sig=len(S), sign_agreement_sig=float(np.mean(agree)) if S else None, n_disagree=int(len(S) - sum(agree)),
                spearman_gain=float(spearmanr([r['pred_gain'] for r in rows], [r['obs_gain'] for r in rows]).correlation) if len(rows) > 2 else None,
                pearson_gain=float(pearsonr([r['pred_gain'] for r in rows], [r['obs_gain'] for r in rows])[0]) if len(rows) > 2 else None,
                mae_trd=float(np.mean([abs(r['pred_trd'] - r['obs_trd']) for r in rows])), mae_nounit=float(np.mean([abs(r['pred_nounit'] - r['obs_nounit']) for r in rows])),
                half_sign_agreement_sig=float(np.mean(hs)) if S else None,
                few_correct_sig={n: float(np.mean([r['few_correct'][n] for r in S if n in r['few_correct']])) for n in ('10', '20', '50', '100') if any(n in r['few_correct'] for r in S)},
                disagree=[(r['group'], r['pair'], round(r['pred_gain'], 2), round(r['obs_gain'], 2)) for r in S if np.sign(r['pred_gain']) != np.sign(r['obs_gain'])])


main = [r for r in ROWS if r['group'] in REG]; SUM = dict(main=summary(main), by_group={g: summary([r for r in ROWS if r['group'] == g]) for g in sorted({r['group'] for r in ROWS})},
                                                         testd_bootstrap=summary([r for r in ROWS if r['group'] == 'testd'], 'sig_boot'))
s = SUM['main']; rd = 'predicts' if (s['sign_agreement_sig'] >= 0.9 and s['spearman_gain'] >= 0.8) else ('fails' if s['sign_agreement_sig'] < 0.75 else 'partly')
OUT = dict(registered_groups=REG, summary=SUM, reading=rd, rows=ROWS, testd_check_max_abs=max(CHK.values()))
json.dump(OUT, open(FOUT, 'w'), indent=1)
for g, q in SUM['by_group'].items(): log(f'{g:18s} n {q["n"]:3d} sig {q["n_sig"]:3d} sign agreement {q["sign_agreement_sig"]} spearman {q["spearman_gain"]} MAE B/N {q["mae_trd"]:.2f}/{q["mae_nounit"]:.2f} half {q["half_sign_agreement_sig"]} few {q["few_correct_sig"]}')
log('MAIN', json.dumps({k: v for k, v in s.items() if k != 'disagree'}), '| disagree', s['disagree'], '| reading:', rd)
log('SX_Y4_DONE', f'{time.time() - t0:.0f}s')
