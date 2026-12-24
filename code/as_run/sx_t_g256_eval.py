# sx_t_g256_eval.py -- PROTOCOL_T.md, part 2: the ONE evaluation of the 256x256 LSUN tier (ADM LSUN bedroom; ID = 300 bedroom val images, OOD = 300 val images of each of six other LSUN
#   categories).  It refuses to run twice.  Conditions: orig (stored features of addendum G, runs/sx/g/feat, upright and transposed views; stored CFS scores runs/cfs_l7) and the three
#   image-history controls half, quarter, grey (runs/sx/t/g256: bank, ID and OOD images all processed; U and X not re-selected; tau, d_g, the standardisation of z and CFS recomputed).
#   Rows: TRD (code/sx_m_trd_score.py), no unit (tau removed), f only, z only, CFS (diagonal head), CFS-kNN.  AUROC of the ID images against every OOD set (natural = mean of six),
#   against the upside-down and the mirrored ID images; FPR95; noise seeds 0-2 averaged; paired bootstrap (ID and OOD images resampled, 2,000 draws, the same draws for every row and condition).
#   Before any new number: on the original images 'no unit' must reproduce the stored row 'no orbit' of runs/sx/p/g.json (addendum J: same bank, same weights, no unit), and CFS its stored rows.
#   usage: python code/sx_t_g256_eval.py <gpu>   -> runs/sx/t/g256.json
import os, sys, json, time, hashlib
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
from decimal import Decimal, ROUND_HALF_UP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_m_trd_score import build_bank, term
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; OUT = f'{R}/sx/t'; assert not os.path.exists(f'{OUT}/g256.json') and not os.path.exists(f'{OUT}/g256.started'), 'the evaluation of the 256x256 tier ran already'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); t0 = time.time(); log = lambda *s: print(*s, flush=True)
TAG = 'lsb256'; SEEDS = [0, 1, 2]; NB = 2000; CONDS = ['orig', 'half', 'quarter', 'grey']; ROWS = ['TRD', 'no unit', 'f only', 'z only', 'CFS', 'CFS-kNN']; C = 1024; NBLK = 24
SETS = [r for r in json.load(open(f'{R}/tc3/sets_{TAG}.json')) if r[0].startswith('te-')]; NAMES = [r[0] for r in SETS]; IDN, VF, HF = 'te-id', 'te-id__vflip', 'te-id__hflip'; OOD = [n for n in NAMES if n.startswith('te-ood-')]
assert NAMES[:3] == [IDN, VF, HF] and len(OOD) == 6 and len(NAMES) == 9, NAMES
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
r2 = lambda v: float(Decimal(repr(float(v))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(t_(a), dim=-1); npd = lambda v: v.cpu().numpy().astype(np.float64)
fdir = lambda c, sd: f'{R}/sx/g/feat/s{sd}/{TAG}' if c == 'orig' else f'{OUT}/g256/feat/{c}/s{sd}'
def cfs(c, sd, name, idx):
    if c == 'orig': q = {IDN: 'bedroom', VF: 'bedroom__vflip', HF: 'bedroom__hflip'}.get(name, name[len('te-ood-'):]); z = np.load(f'{R}/cfs_l7/s{sd}/{TAG}/lt-{q}__scores.npz')
    else: z = np.load(f'{OUT}/g256/cfs/{c}/s{sd}/{TAG}/{name}__scores.npz')
    assert np.array_equal(np.asarray(z['idx'], np.int64), np.asarray(idx, np.int64)) and len(z['diag']) == len(z['knn']) == len(idx), (c, sd, name)     # same images in the same order: paired with the other rows
    return z['diag'].astype(np.float64), z['knn'].astype(np.float64)
def scores(c, sd):
    FD = fdir(c, sd); n0 = len([f for f in os.listdir(FD) if f.startswith('bank_f_p')]); Fb = np.concatenate([np.load(f'{FD}/bank_f_p{i}of{n0}.npy') for i in range(n0)]); Zb = np.concatenate([np.load(f'{FD}/bank_z_p{i}of{n0}.npy') for i in range(n0)])
    if c == 'orig': Fb, Zb = Fb[:, [0, 6]], Zb[:, [0, 6]]                    # views of addendum G: 0 = upright, 6 = transposed
    else: assert json.load(open(f'{FD}/meta.json'))['sets'] == NAMES
    assert Fb.shape == (10000, 2, 2 * C) and Zb.shape == (10000, 2, NBLK), (Fb.shape, Zb.shape)
    bf = build_bank(un(Fb.astype(np.float32)), unit=True); mu, sg = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6; bz = build_bank(t_((Zb - mu) / sg)); o = lambda b: torch.zeros_like(b[1]); S = {}
    for name, data, idx, pre in SETS:
        qf = un(np.load(f'{FD}/{name}_f.npy').astype(np.float32)); qz = t_((np.load(f'{FD}/{name}_z.npy') - mu) / sg); assert len(qf) == len(qz) == len(idx) and qf.shape[1] == 2 * C and qz.shape[1] == NBLK
        tf, tz = bf[2] * term(qf, bf[0], bf[1], True), bz[2] * term(qz, bz[0], bz[1], False); nf, nz = bf[2] * term(qf, bf[0], o(bf), True), bz[2] * term(qz, bz[0], o(bz), False); dg, kn = cfs(c, sd, name, idx)
        S[name] = {'TRD': npd(tf + tz), 'no unit': npd(nf + nz), 'f only': npd(tf), 'z only': npd(tz), 'CFS': dg, 'CFS-kNN': kn}
    D = dict(d_f=float(bf[2]), d_z=float(bz[2]), log_tau_f=[float(bf[1].mean()), float(bf[1].std())], log_tau_z=[float(bz[1].mean()), float(bz[1].std())]); del bf, bz; torch.cuda.empty_cache(); return S, D
for c in CONDS[1:]:
    for sd in SEEDS:
        for f in ['bank_f_p0of1.npy', 'bank_z_p0of1.npy', 'meta.json'] + [f'{n}_{k}.npy' for n in NAMES for k in 'fz']: assert os.path.exists(f'{fdir(c, sd)}/{f}'), (c, sd, f)
        for n in NAMES: assert os.path.exists(f'{OUT}/g256/cfs/{c}/s{sd}/{TAG}/{n}__scores.npz'), (c, sd, n)
SC = {}; A = lambda c, r, n: float(np.mean([auc(SC[(c, sd)][0][IDN][r], SC[(c, sd)][0][n][r]) for sd in SEEDS]))
for sd in SEEDS: SC[('orig', sd)] = scores('orig', sd)
# ---- the code path against the stored rows of addendum J (original images; rows that do not involve the transposition)
G0 = json.load(open(f'{R}/sx/p/g.json'))[TAG]; chk = {}
for mine, ref in (('no unit', 'no orbit'), ('CFS', 'CFS (diag)'), ('CFS-kNN', 'CFS (kNN head)')):
    chk[mine] = max([abs(A('orig', mine, o) - G0['rows'][ref]['pairs'][o[len('te-ood-'):]]) for o in OOD] + [abs(A('orig', mine, VF) - G0['rows'][ref]['vflip']), abs(A('orig', mine, HF) - G0['rows'][ref]['hflip'])])
chk['d'] = max(max(abs(SC[('orig', sd)][1]['d_f'] - G0['meta'][str(sd)]['d']['f']), abs(SC[('orig', sd)][1]['d_z'] - G0['meta'][str(sd)]['d']['zX'])) for sd in SEEDS)
log('code path against the stored rows of addendum J (max abs difference of the AUROC over six OOD sets and the two flips; of d_f, d_z):', chk); assert max(chk.values()) < 1e-2, chk
open(f'{OUT}/g256.started', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
for c in CONDS[1:]:
    for sd in SEEDS: SC[(c, sd)] = scores(c, sd)
    log(c, 'scores', f'{time.time() - t0:.0f}s')
g = torch.Generator(device=dev); g.manual_seed(20261128)
def counts(n): ix = torch.randint(0, n, (NB, n), device=dev, generator=g); cnt = torch.zeros(NB, n, device=dev); cnt.scatter_add_(1, ix, torch.ones(NB, n, device=dev)); return cnt
nid = len(SC[('orig', 0)][0][IDN]['TRD']); W = counts(nid); V = {n: counts(len(SC[('orig', 0)][0][n]['TRD'])) for n in NAMES[1:]}; P = {}; FP = {}; AB = {}
for c in CONDS:
    for r in ROWS:
        for n in NAMES[1:]:
            P[(c, r, n)] = A(c, r, n); FP[(c, r, n)] = float(np.mean([fpr95(SC[(c, sd)][0][IDN][r], SC[(c, sd)][0][n][r]) for sd in SEEDS])); acc = torch.zeros(NB, device=dev, dtype=torch.float64)
            for sd in SEEDS:
                x = torch.from_numpy(SC[(c, sd)][0][IDN][r]).to(dev); y = torch.from_numpy(SC[(c, sd)][0][n][r]).to(dev); Gm = (x[:, None] > y[None, :]).float() + 0.5 * (x[:, None] == y[None, :]).float(); acc += ((W @ Gm) * V[n]).sum(1).double() / (nid * len(y))
            AB[(c, r, n)] = (100 * acc / len(SEEDS)).cpu().numpy()
ci = lambda v: [r2(np.percentile(v, 2.5)), r2(np.percentile(v, 97.5))]; natb = lambda c, r: np.mean([AB[(c, r, o)] for o in OOD], 0); nat = lambda c, r: float(np.mean([P[(c, r, o)] for o in OOD])); short = lambda n: n[len('te-ood-'):]
def verdict(c, r, n): dv = AB[(c, 'TRD', n)] - AB[(c, r, n)]; lo, hi = np.percentile(dv, [2.5, 97.5]); df = P[(c, 'TRD', n)] - P[(c, r, n)]; return 'w' if lo > 0 and df >= 0.05 else ('l' if hi < 0 and df <= -0.05 else 't')
RES = dict(tag=TAG, seeds=SEEDS, bootstrap=NB, n_id=nid, n_ood={short(o): len(SC[('orig', 0)][0][o]['TRD']) for o in OOD}, code_path_check=chk, cond={})
for c in CONDS:
    rows = {}
    for r in ROWS:
        e = dict(pairs={short(o): r2(P[(c, r, o)]) for o in OOD}, nat=r2(nat(c, r)), nat_full=nat(c, r), ci=ci(natb(c, r)), vflip=r2(P[(c, r, VF)]), vflip_ci=ci(AB[(c, r, VF)]), hflip=r2(P[(c, r, HF)]), fpr=r2(np.mean([FP[(c, r, o)] for o in OOD])),
                 fpr_vflip=r2(FP[(c, r, VF)]), seeds=[r2(np.mean([auc(SC[(c, sd)][0][IDN][r], SC[(c, sd)][0][o][r]) for o in OOD])) for sd in SEEDS], full={n: P[(c, r, n)] for n in NAMES[1:]})
        if r != 'TRD':
            e['d'] = [r2(nat(c, 'TRD') - nat(c, r))] + ci(natb(c, 'TRD') - natb(c, r)); e['d_vflip'] = [r2(P[(c, 'TRD', VF)] - P[(c, r, VF)])] + ci(AB[(c, 'TRD', VF)] - AB[(c, r, VF)])
            v = {short(o): verdict(c, r, o) for o in OOD}; v['vflip'] = verdict(c, r, VF); e['verdict'] = v; e['wtl'] = [list(v.values()).count(k) for k in 'wtl']
        if c != 'orig': e['drop'] = [r2(nat('orig', r) - nat(c, r))] + ci(natb('orig', r) - natb(c, r))
        rows[r] = e
    RES['cond'][c] = dict(rows=rows, d={str(sd): SC[(c, sd)][1] for sd in SEEDS})
s = json.dumps(RES, separators=(',', ':'), ensure_ascii=True); open(f'{OUT}/g256.json', 'w').write(s); log('MD5 g256', hashlib.md5(s.encode()).hexdigest(), len(s))
for c in CONDS:
    log(f'\n== {c} | d_f, d_z per seed: ' + ', '.join(f'{RES["cond"][c]["d"][str(sd)]["d_f"]:.1f} {RES["cond"][c]["d"][str(sd)]["d_z"]:.1f}' for sd in SEEDS)); log(f'{"":10s}{"natural":>8s}{"95% CI":>15s}{"up-down":>8s}{"mirror":>8s}{"FPR95":>7s}   ' + ' '.join(f'{short(o)[:10]:>10s}' for o in OOD) + '   TRD - row (natural) | (up-down) | W/T/L of 7 | drop from orig')
    for r in ROWS:
        e = RES['cond'][c]['rows'][r]; log(f'{r:10s}{e["nat"]:8.1f}{str(e["ci"]):>15s}{e["vflip"]:8.1f}{e["hflip"]:8.1f}{e["fpr"]:7.1f}   ' + ' '.join(f'{e["pairs"][short(o)]:10.1f}' for o in OOD) + '   ' + (f'{e["d"]} | {e["d_vflip"]} | {e["wtl"]}' if r != 'TRD' else f'seeds {e["seeds"]}') + (f' | {e["drop"]}' if c != 'orig' else ''))
log('SX_T_G256_EVAL_DONE', f'{time.time() - t0:.0f}s')
