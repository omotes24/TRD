# sx_r_blkslim.py -- addendum L: the part of runs/sx/r/blk.json used by one figure (per block: resolution label, AUROC for transp / rot180 / hflip).   -> runs/sx/r/blkslim.json
import os, json, hashlib
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); D = json.load(open(f'{ROOT}/runs/sx/r/blk.json'))['res']; O = {}
for t, v in D.items(): O[t] = dict(lab=[l.split('_')[1] for l in v['labels']], iu=v['iu'], ix=v['ix'], tr=[a[5] for a in v['auc']], r2=[a[1] for a in v['auc']], hf=[a[3] for a in v['auc']])
s = json.dumps(O, separators=(',', ':')); open(f'{ROOT}/runs/sx/r/blkslim.json', 'w').write(s); print('MD5', hashlib.md5(s.encode()).hexdigest(), len(s)); print(s)
