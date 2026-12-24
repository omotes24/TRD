# sx_r_blk.py -- addendum L (train images only): per block, how well the copies of 5,000 train images under a symmetry of the square are told from the upright images by the
#   R-th nearest-neighbour distance of the block's [channel mean, channel std] (runs/knorm/depth/rules_s0_<tag>.json, 'ori_all': block x R x symmetry; AUROC, %).
#   Per block: the maximum over R, for each of the seven symmetries.   -> runs/sx/r/blk.json (compact; printed)
import os, json, hashlib, numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); T = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; O = {}
for t in T:
    R = json.load(open(f'{ROOT}/runs/knorm/depth/rules_s0_{t}.json')); R = R.get(t, R); A = np.asarray(R['ori_all']); M = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{t}/ap/meta.json'))
    O[t] = dict(labels=R['labels'], iu=M['i_upright'], ix=M['i_exit'], auc=[[round(float(v), 1) for v in A[b].max(0)] for b in range(A.shape[0])], rule=[round(float(A[b].mean(1).max()), 1) for b in range(A.shape[0])])
s = json.dumps(dict(ori=['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp'], res=O), separators=(',', ':')); open(f'{ROOT}/runs/sx/r/blk.json', 'w').write(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s)); print(s)
