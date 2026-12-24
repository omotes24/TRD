# sx_r_sum.py -- PROTOCOL_SX.md, addendum L: the stored test numbers re-tabulated with the transposed unit as the reference row ("ours" = the row o:transp of addendum I / J).
#   NO image is read and NO new configuration is scored: every row is a per-image score vector stored by the single test evaluation of addendum I (runs/sx/n_final/terms_*.npz),
#   the CFS re-run (runs/sx/cfs_l7), the trained detector A, or a stored AUROC (runs/sx/e_paper/vs_<split>.json).  Rows: the ten prior methods, RotCls4, A trained, and the other units
#   of length of addendum I (all7 = the seven copies, no orbit, o:hflip, o:vflip, o:rot180, o:C4, o:swap, o:flips, nn10, nnh).
#   Paired bootstrap exactly as code/sx_p_sum.py (2,000 draws, same generator seed).   usage: python code/sx_r_sum.py <gpu>   -> runs/sx/r/sum_tra.json, sum_tra_pairs2.json, sum_tra_pairsc.json
#   (this file is code/sx_p_sum.py with the reference row and the list of rows replaced; written by a patch script, addendum L)
import os, sys, json, time, hashlib
import numpy as np, torch
from scipy.stats import rankdata
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; OD = f'{R}/sx/p'; OUTD = f'{R}/sx/r'; os.makedirs(OUTD, exist_ok=True); dev = torch.device(f'cuda:{int(sys.argv[1])}'); t0 = time.time(); log = lambda *s: print(*s, flush=True)
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; SEEDS = [0, 1, 2]; NB = 2000
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
PRIOR = ['NLL', 'IC-png', 'IC-j2k', 'TT', 'MSMA*', 'DiffPath', 'GEPC', 'EigenScore', 'CFS', 'CFS-kNN']; STORED = PRIOR[:8] + ['RotCls4']
VAR = ['all7', 'no orbit', 'o:hflip', 'o:vflip', 'o:rot180', 'o:C4', 'o:swap', 'o:flips', 'nn10', 'nnh']
IMG = ['CFS', 'CFS-kNN', 'A trained'] + VAR                     # rows with per-image scores
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())
from decimal import Decimal, ROUND_HALF_UP
r2 = lambda v: None if v is None else float(Decimal(repr(float(v))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))      # one decimal, rounded half up from the full value (the form printed in the paper)
def scores(split, t, sd, sets):
    idn = IDD[t]; Nn = np.load(f'{R}/sx/n_final/terms_{t}_s{sd}.npz'); d = json.load(open(f'{R}/sx/n_final/meta_{t}_s{sd}.json'))['d']
    AX = np.load(f'{R}/ax/r/scores_{split}.npz'); H = np.load(f'{R}/e11/s3/heads_{t}_s{sd}.npz') if split == 'test2' else None; T = np.load(f'{R}/orbc/terms_s{sd}.npz') if split == 'testc' else None
    rows = {r[0]: np.asarray(r[2], np.int64) for r in json.load(open(f'{R}/e11/sets_{t}.json' if split == 'test2' else f'{R}/orbc/sets_{t}.json'))}; col = {f'{split}-{idn}__vflip': 6, f'{split}-{idn}__hflip': 4}; out = {}
    for o in sets:
        s = f'{split}-{o}'; n = lambda k, g: Nn[f'{k}|{g}|{s}'].astype(np.float64); dw = lambda k: d['f'] * n(k, 'f') + d['z'] * n(k, 'z')
        S = {'ours': dw('hb|transp'), 'all7': dw('hb'), 'no orbit': dw('hlu'), 'nn10': dw('hb|nn10'), 'nnh': dw('hb|nnh')}
        for k in ('hflip', 'vflip', 'rot180', 'C4', 'swap', 'flips'): S[f'o:{k}'] = dw(f'hb|{k}')
        K = AX[f'{t}|s{sd}|{s}|K|cmin'].astype(np.float64)
        if split == 'test2': C_, M_ = H[f'c4__{s}'].astype(np.float64), H[f'm__{s}'].astype(np.float64)
        else: key = f"{t}|{split}-{idn if s in col else o}|"; C_, M_ = T[key + 'C'][:, col.get(s, 0)].astype(np.float64), T[key + 'M'][:, col.get(s, 0)].astype(np.float64)
        S['A trained'] = K + C_ + M_
        z = np.load(f'{R}/sx/cfs_l7/s{sd}/{t}/{s}__scores.npz'); ref = rows[s] if s in rows else rows[f'{split}-{idn}']; assert np.array_equal(z['idx'], ref) and len(z['knn']) == len(S['ours']), (t, sd, s)
        S['CFS'] = z['diag'].astype(np.float64); S['CFS-kNN'] = z['knn'].astype(np.float64); assert all(len(v) == len(S['ours']) for v in S.values()); out[o] = S
    return out
MAIN = {}; PAIRS = {}; g = torch.Generator(device=dev); g.manual_seed(20261125)
def counts(n): ix = torch.randint(0, n, (NB, n), device=dev, generator=g); c = torch.zeros(NB, n, device=dev); c.scatter_add_(1, ix, torch.ones(NB, n, device=dev)); return c
for split in ('test2', 'testc'):
    J = json.load(open(f'{R}/sx/e_paper/vs_{split}.json')); P = {r: {} for r in ['ours'] + IMG}; FP = {r: {} for r in ['ours'] + IMG}; AB = {r: {} for r in ['ours'] + IMG}; NAT = {}; ALLP = []; SEEDM = np.zeros((len(TAGS), len(SEEDS)))
    for it, t in enumerate(TAGS):
        idn = IDD[t]; pairs = list(J['pairs'][t]); hf = idn + '__hflip'; NAT[t] = [o for o in pairs if '__' not in o and 'synth' not in o]; ALLP += [(t, o) for o in pairs]
        SC = {sd: scores(split, t, sd, pairs + [hf, idn]) for sd in SEEDS}; n = len(SC[0][idn]['ours']); W = counts(n)
        for o in pairs + [hf]:
            m = len(SC[0][o]['ours']); V = counts(m)
            for r in ['ours'] + IMG:
                P[r][(t, o)] = float(np.mean([auc(SC[sd][idn][r], SC[sd][o][r]) for sd in SEEDS])); FP[r][(t, o)] = float(np.mean([fpr95(SC[sd][idn][r], SC[sd][o][r]) for sd in SEEDS])); acc = torch.zeros(NB, device=dev, dtype=torch.float64)
                for sd in SEEDS:
                    x = torch.from_numpy(SC[sd][idn][r]).to(dev); y = torch.from_numpy(SC[sd][o][r]).to(dev); G = ((x[:, None] > y[None, :]).float() + 0.5 * (x[:, None] == y[None, :]).float()); acc += ((W @ G) * V).sum(1).double() / (n * m)
                AB[r][(t, o)] = (100 * acc / len(SEEDS)).cpu().numpy()
        SEEDM[it] = [np.mean([auc(SC[sd][idn]['ours'], SC[sd][o]['ours']) for o in NAT[t]]) for sd in SEEDS]; log(split, t, f'{len(pairs)} pairs', f'{time.time() - t0:.0f}s')
    stored = lambda r, t, o: (J['pairs'][t][o]['rows'][r]['auroc'] if r in J['pairs'][t][o]['rows'] else None)
    chk = max(abs(P[r][(t, o)] - stored(r, t, o)) for r in ('CFS', 'CFS-kNN') for t, o in ALLP); chk_a = max(abs(P['A trained'][(t, o)] - stored('A trained', t, o)) for t, o in ALLP)
    log(split, f'CFS re-run against the stored AUROC per pair: largest difference {chk:.3f};  trained detector A: {chk_a:.4f}')
    five = lambda r: np.mean([np.mean([AB[r][(t, o)] for o in NAT[t]], 0) for t in TAGS], 0); ci = lambda v: [r2(np.percentile(v, 2.5)), r2(np.percentile(v, 97.5))]; F0 = five('ours')
    def verdict(r, k): dv = AB['ours'][k] - AB[r][k]; lo, hi = np.percentile(dv, [2.5, 97.5]); df = P['ours'][k] - P[r][k]; return 'w' if lo > 0 and df >= 0.05 else ('l' if hi < 0 and df <= -0.05 else 't')
    def summary(get, fpr, mir, img=None):
        ids = [float(np.mean([get(t, o) for o in NAT[t]])) for t in TAGS]; vf = [get(t, IDD[t] + '__vflip') for t in TAGS]; hfv = [mir(t) for t in TAGS]; fp = [fpr(t) for t in TAGS]
        o = dict(ids=[r2(v) for v in ids], mean=r2(np.mean(ids)), vflip_mean=r2(np.mean(vf)), hflip_mean=(r2(np.mean(hfv)) if all(v is not None for v in hfv) else None), fpr_mean=r2(np.mean(fp)), _ids=ids, _mean=float(np.mean(ids)))
        if img: o.update(vflip=[r2(v) for v in vf], hflip=[r2(v) for v in hfv], fpr=[r2(v) for v in fp])
        return o
    ours = summary(lambda t, o: P['ours'][(t, o)], lambda t: np.mean([FP['ours'][(t, o)] for o in NAT[t]]), lambda t: P['ours'][(t, IDD[t] + '__hflip')], True); ours['ci'] = ci(F0); ours['seeds'] = [r2(v) for v in SEEDM.mean(0)]
    ROWS = {}
    for r in IMG:
        o = summary(lambda t, q: P[r][(t, q)], lambda t: np.mean([FP[r][(t, q)] for q in NAT[t]]), lambda t: P[r][(t, IDD[t] + '__hflip')]); v = [verdict(r, k) for k in ALLP]; o['wtl'] = [v.count('w'), v.count('t'), v.count('l')]
        o['d5'] = [r2(ours['_mean'] - o['_mean'])] + ci(F0 - five(r)); ROWS[r] = o
    for r in STORED:
        if not all(stored(r, t, o) is not None for t, o in ALLP): continue
        o = summary(lambda t, q: stored(r, t, q), lambda t: J['ids'][t]['fpr'][r], lambda t: (J['mirror'][t]['rows'][r]['auroc'] if r in J['mirror'][t]['rows'] else None)); ROWS[r] = o
    for r, o in ROWS.items():
        df = [P['ours'][k] - (P[r][k] if r in P else stored(r, *k)) for k in ALLP]; o['cmp'] = [sum(d >= 0.05 for d in df), sum(abs(d) < 0.05 for d in df), sum(d <= -0.05 for d in df)]
    for o in [ours] + list(ROWS.values()): o.pop('_ids'); o.pop('_mean')
    MAIN[split] = dict(ours=ours, rows=ROWS, cfs_check=round(float(chk), 3), n_pairs=len(ALLP)); PR = {}
    for t in TAGS:
        PR[t] = {}
        for o in list(J['pairs'][t]) + [IDD[t] + '__hflip']:
            k = (t, o); e = dict(o=r2(P['ours'][k]), s=[r2(P['all7'][k]), verdict('all7', k)], n=[r2(P['no orbit'][k]), verdict('no orbit', k)], k=[r2(P['CFS-kNN'][k]), verdict('CFS-kNN', k)], a=[r2(P['A trained'][k]), verdict('A trained', k)])
            if o in J['pairs'][t]:
                pr = [((P[r][k] if r in P else stored(r, t, o)), r) for r in PRIOR if (r in P or stored(r, t, o) is not None)]; b = max(pr); df = P['ours'][k] - b[0]
                e['b'] = [r2(b[0]), b[1], (verdict(b[1], k) if b[1] in P else ('h' if df >= 0.05 else ('e' if df > -0.05 else 'x')))]
            PR[t]['__hflip' if o.endswith('__hflip') else o] = e
    PAIRS[split] = PR; log(split, 'ours (transposed unit)', ours['ids'], ours['mean'], ours['ci'], '| all7', ROWS['all7']['mean'], ROWS['all7']['wtl'], ROWS['all7']['d5'], '| CFS-kNN', ROWS['CFS-kNN']['mean'], ROWS['CFS-kNN']['wtl'], ROWS['CFS-kNN']['d5'], '| A trained', ROWS['A trained']['mean'], ROWS['A trained']['wtl'], ROWS['A trained']['d5'], f'{time.time() - t0:.0f}s')
MAIN['dims'] = {t: {k: round(v, 1) for k, v in json.load(open(f'{R}/sx/n_final/meta_{t}_s0.json'))['d'].items()} for t in TAGS}
MAIN['blocks'] = {t: [json.load(open(f'{OD}/meta_{t}_s0.json'))[k] for k in ('i_upright', 'i_A', 'i_exit')] for t in TAGS}; MAIN['N'] = {t: json.load(open(f'{R}/sx/n_final/meta_{t}_s0.json'))['N'] for t in TAGS}
for nm, obj in (('tra', MAIN), ('tra_pairs2', PAIRS['test2']), ('tra_pairsc', PAIRS['testc'])):
    s = json.dumps(obj, separators=(',', ':'), ensure_ascii=True); open(f'{OUTD}/sum_{nm}.json', 'w').write(s); log('MD5', nm, hashlib.md5(s.encode()).hexdigest(), len(s))
log('SX_R_SUM_DONE', f'{time.time() - t0:.0f}s')
