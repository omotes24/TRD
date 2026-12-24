# sx_m_sum.py -- addendum M: compact summary of the development numbers of this addendum (val1 / val2 only; no test image) for the write-up.  -> runs/sx/m/summary_m.json (printed)
import os, json, glob, hashlib, numpy as np
from scipy.stats import rankdata
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; VS = ['s002', 's005', 's010', 's020', 's050']; r2 = lambda v: round(float(v), 2); r1 = lambda v: round(float(v), 1)
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
J = lambda n: json.load(open(f'{ROOT}/runs/sx/m/{n}.json')); m5 = lambda f: [r2(np.mean([f(t)[i] for t in TAGS])) for i in (0, 1)]; O = {}
SIG = {t: {} for t in TAGS}
for t in TAGS:
    for f in glob.glob(f'{ROOT}/runs/sx/m/sig_{t}*.json'): SIG[t].update(json.load(open(f))['res'])
RULE = J('rule')
O['sig'] = {t: {v: [r2(SIG[t][v]['val1']), r2(SIG[t][v]['val2']), r1(SIG[t][v]['fpr2']), r1(RULE[t][v]['f'])] for v in VS} for t in TAGS}                      # val1, val2, FPR95 (val2), transposed copies told apart (f, train only)
O['sig5'] = {v: [r2(np.mean([SIG[t][v]['val1'] for t in TAGS])), r2(np.mean([SIG[t][v]['val2'] for t in TAGS])), r1(np.mean([SIG[t][v]['fpr2'] for t in TAGS]))] for v in VS}
O['sig_extra'] = {'in64': {v: [r2(SIG['in64'][v]['val1']), r2(SIG['in64'][v]['val2'])] for v in ('s0005', 's001', 's100', 's200')}, 'edmc10': {v: [r2(SIG['edmc10'][v]['val1']), r2(SIG['edmc10'][v]['val2'])] for v in ('s001', 's100', 's200')}}
O['pairs'] = {t: {k[6:]: [r1(SIG[t][v]['v2'][k]) for v in VS] for k in SIG[t]['s010']['v2']} for t in ('in64', 'edmc10')}
TWO = J('two'); O['two5'] = {k: m5(lambda t: (TWO[t][k]['v1'], TWO[t][k]['v2'])) for k in ('s002+s010', 's005+s010', 's002+s020', 's010+s050', 'oracle level per pair', 'oracle level per ID (val2)')}
P = J('prof'); O['prof5'] = {k: m5(lambda t: (P[t][k + '|v1'], P[t][k + '|v2'])) for k in ('trd|one', 'trd|two', 'uz|knn20', 'uz|maha', 'b|sum', 'b|min', 'rt|knn20', 'rt|maha')}
G = J('gls'); O['gls5'] = {k: m5(lambda t: (G[t][k + '|v1'], G[t][k + '|v2'])) for k in ('X|b|0.0', 'X|b|0.5', 'X|rt|0.5')}
W = J('wb'); O['wb5'] = {k: m5(lambda t: W[t][k]) for k in ('p1', 'p4', 'top3', 'top8', 'U', 'z only')}
E = J('enc'); O['enc5'] = {k: m5(lambda t: E[t][k]) for k in ('U + z', 'U + z + E', 'U + z + dist E', 'E + z')}
C = {t: J(f'col_{t}')['res'] for t in TAGS}; O['col5'] = {k: m5(lambda t: (C[t][k]['val1'], C[t][k]['val2'])) for k in ('none|fz', 'tr|fz', 'gbr|fz', 'col|fz', 'h180|fz', 'none|f', 'tr|f', 'col|f', 'none|z', 'tr|z', 'col|z')}
O['blk'] = {}
for t, bl in (('in64', [12, 18, 22]), ('edmc10', [14, 20, 22])):
    Z = np.load(f'{ROOT}/runs/sx/q/pb_{t}.npz'); M = json.load(open(f'{ROOT}/runs/up/feat/s0/{t}/meta.json')); names = list(Z.keys()); idf = f'fresh-{IDN[t]}'; zi = Z[idf].shape[1] - 1
    nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]; lab = M.get('labels', M.get('blocks'))
    O['blk'][t] = dict(sets=[n[6:] for n in nat], rows={('z' if b == zi else str(lab[b])): [[r1(auc(Z[idf][:, b, 0] + Z[idf][:, b, 2], Z[n][:, b, 0] + Z[n][:, b, 2])) for n in nat], [r1(auc(Z[idf][:, b, 0], Z[n][:, b, 0])) for n in nat]] for b in bl + [zi]})
s = json.dumps(O, separators=(',', ':')); open(f'{ROOT}/runs/sx/m/summary_m.json', 'w').write(s); print(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s))
