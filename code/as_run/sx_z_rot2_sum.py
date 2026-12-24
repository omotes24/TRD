# sx_z_rot2_sum.py -- PROTOCOL_SX.md, addendum Z2: five-data-set means of runs/sx/z/rot2_<tag>.json and the blur of every view (runs/sx/z/rot2/<tag>.json).
#   Checks that the rows of addendum Z are reproduced (runs/sx/z/rot_<tag>.json).   usage: python code/sx_z_rot2_sum.py   -> runs/sx/z/rot2_sum.json
import os, json
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; OD = f'{ROOT}/runs/sx/z'
R = {t: json.load(open(f'{OD}/rot2_{t}.json')) for t in TAGS}; Z = {t: json.load(open(f'{OD}/rot_{t}.json'))['res'] for t in TAGS}; BL = {t: json.load(open(f'{OD}/rot2/{t}.json'))['blur'] for t in TAGS}
chk = max(abs(R[t]['res'][k][c] - Z[t][k][c]) for t in TAGS for k in Z[t] for c in ('val1', 'val2')); assert chk < 1e-6, chk
units = [k[:-3] for k in R[TAGS[0]]['res'] if k.endswith('|fz')]; S = {}
for u in units:
    row = {}
    for gs in ('fz', 'f', 'z'):
        rr = [R[t]['res'][f'{u}|{gs}'] for t in TAGS]
        row[gs] = dict(val1=float(np.mean([r['val1'] for r in rr])), val2=float(np.mean([r['val2'] for r in rr])), fpr2=float(np.mean([r['fpr2'] for r in rr])),
                       ud=float(np.mean([r['ud'] for r in rr])), per_id_val1=[r['val1'] for r in rr], per_id_val2=[r['val2'] for r in rr])
    d = [R[t]['info']['f']['disc'].get(u, {}).get('max') for t in TAGS]; row['disc'] = d if None not in d else None
    b = [BL[t].get(u) for t in TAGS]; row['blur'] = b if None not in b else None
    S[u] = row
json.dump(dict(tags=TAGS, check_vs_addendum_Z=chk, units=S), open(f'{OD}/rot2_sum.json', 'w'))
ref = S['e:transp']['fz']
print('rows of addendum Z reproduced (largest difference):', chk)
print(f"{'unit':10s} {'val1':>6s} {'val2':>6s} {'d1':>6s} {'d2':>6s} {'fpr2':>5s} {'ud':>5s}  {'blur (5 IDs)':29s} {'disc (5 IDs)':29s} val2 per ID")
for u in units:
    r = S[u]['fz']; ds = ' '.join(f'{x:5.1f}' for x in S[u]['disc']) if S[u]['disc'] else '-'; bs = ' '.join(f'{x:5.2f}' for x in S[u]['blur']) if S[u]['blur'] else '-'
    print(f"{u:10s} {r['val1']:6.2f} {r['val2']:6.2f} {r['val1'] - ref['val1']:+6.2f} {r['val2'] - ref['val2']:+6.2f} {r['fpr2']:5.1f} {r['ud']:5.1f}  {bs:29s} {ds:29s} " + ' '.join(f'{x:6.2f}' for x in r['per_id_val2']))
print('SX_Z_ROT2_SUM_DONE')
