# sx_m_enc.py -- addendum M, DEVELOPMENT (val1 / val2, noise seed 0; no test image): a third term from the ENCODER.  E = the first block at the resolution of U (the block that enters the
#   lowest resolution of the path to U); terms from runs/sx/q/pb_<tag>.npz (5,000-image bank).  Rows: U + z (reference); + term of E; + distance part of E only; E + z; E_last = the last
#   encoder block at that resolution.
import os, json, numpy as np
from scipy.stats import rankdata
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
OUT = {}
for t in TAGS:
    Z = np.load(f'{ROOT}/runs/sx/q/pb_{t}.npz'); M = json.load(open(f'{ROOT}/runs/up/feat/s0/{t}/meta.json')); MA = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{t}/ap/meta.json')); bu, bx = MA['i_upright'], MA['i_exit']
    res, part = M['res'], M['part']; enc = [b for b in range(len(res)) if res[b] == res[bu] and str(part[b]).startswith('e')]; names = list(Z.keys()); zi = Z[names[0]].shape[1] - 1
    idv, idf = f'devall-{IDN[t]}', f'fresh-{IDN[t]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]
    if not enc: enc = [bu]
    e0, e1 = enc[0], enc[-1]; tm = lambda n, b: Z[n][:, b, 0].astype(np.float64) + Z[n][:, b, 2]; ds = lambda n, b: Z[n][:, b, 0].astype(np.float64)
    ROWS = {'U + z': lambda n: tm(n, bu) + tm(n, zi), 'U + z + E': lambda n: tm(n, bu) + tm(n, zi) + tm(n, e0), 'U + z + dist E': lambda n: tm(n, bu) + tm(n, zi) + ds(n, e0), 'E + z': lambda n: tm(n, e0) + tm(n, zi),
            'U + z + Elast': lambda n: tm(n, bu) + tm(n, zi) + tm(n, e1), 'E only': lambda n: tm(n, e0), 'dist E only': lambda n: ds(n, e0)}
    OUT[t] = {k: (float(np.mean([auc(f(idv), f(n)) for n in sel])), float(np.mean([auc(f(idf), f(n)) for n in nat]))) for k, f in ROWS.items()}; OUT[t]['_blocks'] = (e0, e1, bu, str(part[bu]))
print('FIVE-MEAN val1 | val2       c10         svhn        in64        fmnist     blocks E, Elast, U:', {t: OUT[t]['_blocks'] for t in TAGS})
for k in [k for k in OUT['edmc10'] if k != '_blocks']: print(f'  {k:16s} {np.mean([OUT[t][k][0] for t in TAGS]):.2f} | {np.mean([OUT[t][k][1] for t in TAGS]):.2f}   ' + '   '.join(f'{OUT[t][k][0]:.1f} | {OUT[t][k][1]:.1f}' for t in ('edmc10', 'l6svhn', 'in64', 'fmnist')))
json.dump(OUT, open(f'{ROOT}/runs/sx/m/enc.json', 'w'))
