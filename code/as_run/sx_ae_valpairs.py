# sx_ae_valpairs.py -- PROTOCOL_SX.md, addendum AF (record of val1): the per-pair values of the development runs, reformatted.  No image, no model, no new score:
#   reads runs/sx/r/dev_<tag>.json (code/sx_r_dev.py: val1 / val2, 5,000-image bank, noise seed 0) and writes, for the score without the unit ('none|fz') and with the
#   transposition unit ('e:transp|fz' = TRD), the AUROC of every pair and the moments of the distance part and of the unit part (mean, variance, mean, variance, covariance).
#   usage: python code/sx_ae_valpairs.py   -> runs/sx/ae/valpairs.json
import os, json, hashlib
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); OUT = f'{ROOT}/runs/sx/ae'; os.makedirs(OUT, exist_ok=True); RES = {}
for t in ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']:
    d = json.load(open(f'{ROOT}/runs/sx/r/dev_{t}.json')); m = d['mom']['e:transp']
    RES[t] = dict(N=d['N'], idv=d['idv'], idf=d['idf'], sel=d['sel'], nat=d['nat'], none=d['res']['none|fz'], trd=d['res']['e:transp|fz'], mom={k: m[k] for k in [d['idv'], d['idf']] + d['sel'] + d['nat']})
s = json.dumps(RES, separators=(',', ':'), ensure_ascii=True); open(f'{OUT}/valpairs.json', 'w').write(s); print('MD5 valpairs', hashlib.md5(s.encode()).hexdigest(), len(s), {t: list(RES[t]['none'].keys()) for t in RES}, flush=True)
