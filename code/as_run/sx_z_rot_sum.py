# sx_z_rot_sum.py -- PROTOCOL_SX.md, addendum Z: five-data-set means of runs/sx/z/rot_<tag>.json (development: val1 | val2, noise seed 0, 5,000-image bank).
#   Checks that the stored rows are reproduced (runs/sx/r/dev_<tag>.json: none, e:transp, D4, the three rotations).   usage: python code/sx_z_rot_sum.py   -> runs/sx/z/rot_sum.json
import os, json
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; OD = f'{ROOT}/runs/sx/z'
R = {t: json.load(open(f'{OD}/rot_{t}.json')) for t in TAGS}; DV = {t: json.load(open(f'{ROOT}/runs/sx/r/dev_{t}.json'))['res'] for t in TAGS}
chk = {}
for a, b in (('none', 'none'), ('e:transp', 'e:transp'), ('D4', 'D4'), ('C4', 'rot'), ('e:rot90', 'e:rot90'), ('e:hflip', 'e:hflip')):
    chk[a] = max(abs(R[t]['res'][f'{a}|fz'][c] - DV[t][f'{b}|fz'][c]) for t in TAGS for c in ('val1', 'val2'))
assert max(chk.values()) < 0.02, chk
units = [k[:-3] for k in R[TAGS[0]]['res'] if k.endswith('|fz')]; S = {}
for u in units:
    row = {}
    for gs in ('fz', 'f', 'z'):
        rr = [R[t]['res'][f'{u}|{gs}'] for t in TAGS]
        row[gs] = dict(val1=float(np.mean([r['val1'] for r in rr])), val2=float(np.mean([r['val2'] for r in rr])), fpr2=float(np.mean([r['fpr2'] for r in rr])),
                       ud=float(np.mean([r['ud'] for r in rr])), per_id_val1=[r['val1'] for r in rr], per_id_val2=[r['val2'] for r in rr])
    d = [R[t]['info']['f']['disc'].get(u, {}).get('max') for t in TAGS]
    row['disc'] = d if None not in d else None
    row['mean_log_unit'] = {g: [R[t]['info'][g]['mean_log_unit'][u] for t in TAGS] for g in ('f', 'z')}
    row['rho_transp'] = {g: ([R[t]['info'][g]['rho_transp'][u] for t in TAGS] if u != 'none' else None) for g in ('f', 'z')}
    S[u] = row
json.dump(dict(tags=TAGS, check=chk, units=S), open(f'{OD}/rot_sum.json', 'w'))
ref = S['e:transp']['fz']
print('reproduction of the stored rows (largest difference):', {k: round(v, 4) for k, v in chk.items()})
print(f"{'unit':10s} {'val1':>6s} {'val2':>6s} {'d1':>6s} {'d2':>6s} {'fpr2':>5s} {'ud':>5s}  disc(5 IDs)            val2 per ID")
for u in units:
    r = S[u]['fz']; ds = ' '.join(f'{x:4.1f}' for x in S[u]['disc']) if S[u]['disc'] else '-'
    print(f"{u:10s} {r['val1']:6.2f} {r['val2']:6.2f} {r['val1'] - ref['val1']:+6.2f} {r['val2'] - ref['val2']:+6.2f} {r['fpr2']:5.1f} {r['ud']:5.1f}  {ds:24s} " + ' '.join(f'{x:6.2f}' for x in r['per_id_val2']))
print('SX_Z_ROT_SUM_DONE')
