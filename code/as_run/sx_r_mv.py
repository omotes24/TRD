# sx_r_mv.py -- addendum L (train images only, noise seed 0): the structure of the displacements under the seven non-identity symmetries of the square.
#   Full stored bank (runs/sx/nt/feat/s0).  Per ID data set and descriptor: Spearman correlation between the log displacements of every two symmetries (7 x 7), the median over the
#   train images of the ratio of displacements for chosen pairs, and the mean log displacement per symmetry.  From runs/knorm/depth/rules_s0_<tag>.json (5,000 train images, their
#   copies told from the upright ones by the R-th nearest-neighbour distance at the upright block): the AUROC per symmetry at the R of the rule.   -> runs/sx/r/mv2.json (compact, md5)
import os, json, hashlib
import numpy as np
from scipy.stats import spearmanr
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); T = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; ORI = ['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']; O = {}
PAIRS = [('rot180', 'vflip'), ('rot90', 'rot270'), ('transp', 'atransp'), ('rot90', 'transp'), ('rot270', 'transp'), ('hflip', 'transp'), ('rot180', 'transp'), ('vflip', 'transp')]
for t in T:
    FD = f'{ROOT}/runs/sx/nt/feat/s0/{t}'; U = np.load(f'{FD}/union.npy').astype(np.float32); U /= np.linalg.norm(U, axis=-1, keepdims=True); A = np.load(f'{FD}/ap/bank.npy'); A = (A - A[:, 0].mean(0)) / (A[:, 0].std(0) + 1e-6); O[t] = {}
    for g, B in (('f', U), ('z', A)):
        d = np.sqrt(((B[:, :1] - B[:, 1:]) ** 2).sum(-1)).astype(np.float64) + 1e-12; L = np.log(d); rho = spearmanr(L).correlation
        O[t][g] = dict(rho=[[round(float(v), 3) for v in r] for r in rho], mlog=[round(float(v), 4) for v in L.mean(0)], sdlog=[round(float(v), 4) for v in L.std(0)],
                       pair={f'{a}/{b}': [round(float(np.median(d[:, ORI.index(a)] / d[:, ORI.index(b)])), 3), round(float(np.mean(np.abs(L[:, ORI.index(a)] - L[:, ORI.index(b)]))), 3)] for a, b in PAIRS})
    Rj = json.load(open(f'{ROOT}/runs/knorm/depth/rules_s0_{t}.json')); Rj = Rj.get(t, Rj); iu = json.load(open(f'{FD}/ap/meta.json'))['i_upright']; oa = np.asarray(Rj['ori_all'][iu]); j = int(oa.mean(1).argmax())
    O[t]['ori'] = dict(block=Rj['labels'][iu], R=Rj['RS'][j], auroc=[round(float(v), 1) for v in oa[j]], mean=round(float(oa[j].mean()), 1), N=int(len(U)))
s = json.dumps(dict(ori=ORI, res=O), separators=(',', ':')); open(f'{ROOT}/runs/sx/r/mv2.json', 'w').write(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s))
for t in T:
    print(t, O[t]['ori'])
    for g in 'fz': print('   ', g, 'pairs', O[t][g]['pair']); print('   ', g, 'rho rows:', O[t][g]['rho'])
