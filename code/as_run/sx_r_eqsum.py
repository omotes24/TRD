# sx_r_eqsum.py -- addendum L: compact summary of runs/sx/r/eq_<tag>.json (train images only).   -> runs/sx/r/eqsum.json (compact; printed)
import os, json, hashlib
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); T = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; O = {}; P = [(1, 4), (0, 6), (2, 5), (0, 5), (0, 2), (1, 5), (3, 5)]
for t in T:
    p = f'{ROOT}/runs/sx/r/eq_{t}.json'
    if not os.path.exists(p): continue
    D = json.load(open(p)); O[t] = dict(n=D['n'], sig={k: dict(rel=v['rel_med'], q25=v['rel_q25'], q75=v['rel_q75'], pair=[v['pair_med'][a][b] for a, b in P], tf=v['rho_tau']['f'], tz=v['rho_tau']['z'], rho=[v['rho'][a][b] for a, b in P]) for k, v in D['sig'].items()})
s = json.dumps(dict(ori=['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp'], pairs=['rot180-vflip', 'rot90-atransp', 'rot270-transp', 'rot90-transp', 'rot90-rot270', 'rot180-transp', 'hflip-transp'], res=O), separators=(',', ':'))
open(f'{ROOT}/runs/sx/r/eqsum.json', 'w').write(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s)); print(s)
