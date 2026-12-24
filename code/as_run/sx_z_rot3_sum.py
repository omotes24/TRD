# sx_z_rot3_sum.py -- PROTOCOL_SX.md, addendum Z3: five-data-set means of runs/sx/z/rot3_<tag>.json; checks the reference rows against addendum Z.   -> runs/sx/z/rot3_sum.json
import os, json
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; OD = f'{ROOT}/runs/sx/z'
R = {t: json.load(open(f'{OD}/rot3_{t}.json')) for t in TAGS}; Z = {t: json.load(open(f'{OD}/rot_{t}.json'))['res'] for t in TAGS}
chk = max(abs(R[t]['res'][f'{k}|fz'][c] - Z[t][f'{k}|fz'][c]) for t in TAGS for k in ('none', 'e:transp', 'e:rot90', 'e:hflip') for c in ('val1', 'val2')); assert chk < 1e-6, chk
units = [k[:-3] for k in R[TAGS[0]]['res'] if k.endswith('|fz')]; S = {}
for u in units:
    rr = [R[t]['res'][f'{u}|fz'] for t in TAGS]; d = [R[t]['info']['f'].get('disc', {}).get(u, {}).get('max') for t in TAGS]
    S[u] = dict(fz=dict(val1=float(np.mean([r['val1'] for r in rr])), val2=float(np.mean([r['val2'] for r in rr])), fpr2=float(np.mean([r['fpr2'] for r in rr])), ud=float(np.mean([r['ud'] for r in rr])),
                        per_id_val1=[r['val1'] for r in rr], per_id_val2=[r['val2'] for r in rr]), disc=(d if None not in d else None),
                mean_log_unit={g: [R[t]['info'][g]['mean_log_unit'][u] for t in TAGS] for g in ('f', 'z')})
json.dump(dict(tags=TAGS, check_vs_addendum_Z=chk, units=S), open(f'{OD}/rot3_sum.json', 'w'))
ref = S['e:transp']['fz']; print('reference rows of addendum Z reproduced (largest difference):', chk)
for u in units:
    r = S[u]['fz']; ds = ' '.join(f'{x:5.1f}' for x in S[u]['disc']) if S[u]['disc'] else '-'
    print(f"{u:8s} {r['val1']:6.2f} {r['val2']:6.2f} {r['val1'] - ref['val1']:+6.2f} {r['val2'] - ref['val2']:+6.2f} {r['fpr2']:5.1f} {r['ud']:5.1f}  {ds:29s} " + ' '.join(f'{x:6.2f}' for x in r['per_id_val2']))
print('SX_Z_ROT3_SUM_DONE')
