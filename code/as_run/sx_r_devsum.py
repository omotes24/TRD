# sx_r_devsum.py -- addendum L: five-data-set summary of runs/sx/r/dev_<tag>.json (development: val1 / val2 only).   -> runs/sx/r/devsum.json (compact, md5 printed)
#   per key: val1 / val2 five-means, FPR95 (val2), vflip, per-ID values;  per unit (fz): the two-part reading of the score s = A + T (A: distance part, T: unit part) on val2 --
#   gap of the means between ID and OOD (dA, dT), variance of A and of A + T (ID plus OOD), correlation of A and T on the ID images, and the AUROC a normal model predicts from them.
import os, json, hashlib, math
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; D = {t: json.load(open(f'{ROOT}/runs/sx/r/dev_{t}.json')) for t in TAGS}
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))); r2 = lambda v: None if v is None else round(float(v), 2); r3 = lambda v: round(float(v), 3)
keys = [k for k in D[TAGS[0]]['res'] if all(k in D[t]['res'] for t in TAGS)]; OUT = dict(res={}, two={}, d={t: [r2(D[t]['d']['f']), r2(D[t]['d']['z'])] for t in TAGS}, N={t: D[t]['N'] for t in TAGS}, nsel={t: len(D[t]['sel']) for t in TAGS}, nnat={t: len(D[t]['nat']) for t in TAGS})
for k in keys:
    R = [D[t]['res'][k] for t in TAGS]; ud = [r['ud'] for r in R]
    OUT['res'][k] = dict(v1=r2(np.mean([r['val1'] for r in R])), v2=r2(np.mean([r['val2'] for r in R])), f1=r2(np.mean([r['fpr1'] for r in R])), f2=r2(np.mean([r['fpr2'] for r in R])), ud=(r2(np.mean(ud)) if all(u is not None for u in ud) else None), id1=[r2(r['val1']) for r in R], id2=[r2(r['val2']) for r in R])
for u in D[TAGS[0]]['mom']:
    rows = []
    for t in TAGS:
        M = D[t]['mom'][u]; i = M[D[t]['idf']]; acc = []
        for n in D[t]['nat']:
            o = M[n]; dA, dT = i[0] - o[0], i[2] - o[2]; vA = i[1] + o[1]; vS = (i[1] + i[3] + 2 * i[4]) + (o[1] + o[3] + 2 * o[4])
            acc.append([dA / math.sqrt(vA), (dA + dT) / math.sqrt(vS), dT / math.sqrt(vA), vS / vA, 100 * Phi(dA / math.sqrt(vA)), 100 * Phi((dA + dT) / math.sqrt(vS)), D[t]['res']['none|fz']['v2'][n], D[t]['res'][u + '|fz']['v2'][n]])
        rows.append(list(np.mean(acc, 0)) + [i[4] / math.sqrt(i[1] * i[3] + 1e-30)])
    m = np.mean(rows, 0); OUT['two'][u] = dict(zA=r3(m[0]), zS=r3(m[1]), zT=r3(m[2]), vr=r3(m[3]), bnA=r2(m[4]), bnS=r2(m[5]), aA=r2(m[6]), aS=r2(m[7]), corr=r3(m[8]), per=[[r3(v) for v in r] for r in rows])
s = json.dumps(OUT, separators=(',', ':')); open(f'{ROOT}/runs/sx/r/devsum.json', 'w').write(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s))
for k in keys:
    if k.endswith('|fz') and not k.startswith('shuf') or k == 'shuf|fz': o = OUT['res'][k]; print(f"{k:16s} {o['v1']:6.2f}|{o['v2']:6.2f}  fpr2 {o['f2']:5.1f}  ud {o['ud']}   " + ' '.join(f'{a:5.1f}|{b:5.1f}' for a, b in zip(o['id1'], o['id2'])))
print('two-part reading (val2, five-mean): unit   zA  zT  zS  var-ratio  corr(A,T|ID)  normal-model AUROC none -> unit   measured none -> unit')
for u, o in OUT['two'].items(): print(f"{u:12s} {o['zA']:6.2f} {o['zT']:6.2f} {o['zS']:6.2f}  {o['vr']:6.2f}  {o['corr']:6.2f}   {o['bnA']:6.2f} -> {o['bnS']:6.2f}   {o['aA']:6.2f} -> {o['aS']:6.2f}")
