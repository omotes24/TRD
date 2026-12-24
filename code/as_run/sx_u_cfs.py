# sx_u_cfs.py -- PROTOCOL_U.md (CFS): code/cfs_extract_x.py unchanged, run as code/sx_h_cfs.py runs it (batch 8, CFS_PROBE_CHUNK 4, lambda 7,
#   fp32 via DG_FP16=0), on part <i>/<n> of the E1 rows of runs/sx/u/sets_u.json.  Redirections only: the set list is read from
#   runs/sx/u/sets_cfs_s<seed>_p<i>of<n>.json instead of runs/ok/sets_adm256c.json, the arrays from runs/sx/u/npy (links to the u256 arrays and
#   to the bank array), and the bank descriptors of addendum H (runs/sx/h/cfs_l7/s<seed>/adm256c/bank__*) are linked into the output directory,
#   so they are not recomputed.  output: runs/sx/u/cfs/s<seed>/adm256c/<row>__p<i>of<n>__{z,idx}.npy, meta.json
#   usage: DG_FP16=0 python code/sx_u_cfs.py <gpu> <seed> <i>/<n>
import os, sys, json, runpy, builtins
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dgcore, ct_extract_defs
assert os.environ.get('DG_FP16') == '0', 'run with DG_FP16=0 (fp32, as addendum H)'
gpu, seed = sys.argv[1], int(sys.argv[2]); i0, n0 = [int(v) for v in sys.argv[3].split('/')]
R = dgcore.ROOT; U = f'{R}/runs/sx/u'; OD = f'{U}/cfs/s{seed}/adm256c'; os.makedirs(OD, exist_ok=True); os.makedirs(f'{U}/npy', exist_ok=True)
for f in ('bank__z.npy', 'bank__idx.npy'):
    if not os.path.lexists(f'{OD}/{f}'): os.symlink(f'{R}/runs/sx/h/cfs_l7/s{seed}/adm256c/{f}', f'{OD}/{f}')
S = json.load(open(f'{U}/sets_u.json'))['stages']['e1']; links = {'j256_imagenet_train10': f'{R}/data/npy/j256_imagenet_train10.npy'}; rows = []
for name, data, idx, pre in S:
    links[os.path.basename(data)[:-4]] = f'{R}/{data}'; n = len(np.load(f'{R}/{data}', mmap_mode='r'))
    ix = np.arange(n) if idx == 'all' else np.asarray(idx, np.int64); rows.append([f'{name}__p{i0}of{n0}', os.path.basename(data)[:-4], np.array_split(ix, n0)[i0].tolist(), pre])
for n, t in links.items():
    if not os.path.lexists(f'{U}/npy/{n}.npy'): os.symlink(t, f'{U}/npy/{n}.npy')
SF = f'{U}/sets_cfs_s{seed}_p{i0}of{n0}.json'; json.dump(rows, open(SF, 'w'))
dgcore.NPY = f'{U}/npy'
spec, bank, _ = ct_extract_defs.SPEC['adm256c']; ct_extract_defs.SPEC['adm256c'] = (spec, bank, 8); os.environ.setdefault('CFS_PROBE_CHUNK', '4')
_open = builtins.open
def open_(f, *a, **k):
    if isinstance(f, str) and f == f'{R}/runs/ok/sets_adm256c.json': f = SF
    return _open(f, *a, **k)
builtins.open = open_
sys.argv = ['cfs_extract_x.py', '--tag', 'adm256c', '--gpu', gpu, '--seed', str(seed), '--lam', '7', '--out', 'runs/sx/u/cfs', '--prefix', 'u-']
runpy.run_path(os.path.join(HERE, 'cfs_extract_x.py'), run_name='__main__')
