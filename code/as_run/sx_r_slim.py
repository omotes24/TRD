# sx_r_slim.py -- addendum L: the part of runs/sx/r/devsum.json that the write-ups use (development, val1 / val2).   -> runs/sx/r/devslim.json (compact; printed)
import os, json, hashlib, numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); D = json.load(open(f'{ROOT}/runs/sx/r/devsum.json')); R = D['res']; O = dict(res={}, two={}, d=D['d'], N=D['N'], nsel=D['nsel'], nnat=D['nnat'])
for k, v in R.items():
    u, gs = k.rsplit('|', 1)
    if u.startswith('shuf') and u != 'shuf': continue
    if gs != 'fz' and u not in ('none', 'e:transp', 'D4'): continue
    O['res'][k] = {a: v[a] for a in ('v1', 'v2', 'f2', 'ud', 'id1', 'id2')}
sh = [D['two'][f'shuf{j}'] for j in range(5)]
for u, v in D['two'].items():
    if u.startswith('shuf'): continue
    O['two'][u] = {a: v[a] for a in ('zA', 'zT', 'zS', 'vr', 'corr', 'bnA', 'bnS')}
O['two']['shuf'] = {a: round(float(np.mean([s[a] for s in sh])), 3) for a in ('zA', 'zT', 'zS', 'vr', 'corr', 'bnA', 'bnS')}
s = json.dumps(O, separators=(',', ':')); open(f'{ROOT}/runs/sx/r/devslim.json', 'w').write(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s)); print(s)
