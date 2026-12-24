# sx_af_run.py -- PROTOCOL_SX.md, addendum AF: the frozen extraction scripts on the sets of runs/sx/af (only their inputs / outputs are redirected; nothing outside runs/sx is written).
#   trd:       code/sx_t_extract.py (f at U and the amplitude profile, one truncated pass, sigma_1 = 0.01, shared noise)     usage: python code/sx_af_run.py trd <gpu> <tag> <seed>
#   cfs_extract: code/e11_cfs_extract.py with the stored bank and hooks of the test evaluation (as code/sx_t_cfs.py)         usage: DG_FP16=0 python code/sx_af_run.py cfs_extract --tag <tag> --gpu <g> --seed <s> --lam 7 --out runs/sx/af/cfs_l7 --prefix af-
#   cfs_score:   code/cfs_score.py                                                                                           usage: python code/sx_af_run.py cfs_score --tag <tag> --gpu <g> --seed <s> --run runs/sx/af/cfs_l7
import os, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT_ = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); what = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]
arg = lambda k: sys.argv[sys.argv.index(k) + 1]
if what == 'trd':
    P = os.path.join(HERE, 'sx_t_extract.py')
    R = [("OD = f'{ROOT}/runs/sx/t/feat/s{seed}/{tag}'", "OD = f'{ROOT}/runs/sx/af/feat/s{seed}/{tag}'"),
         ("rows = json.load(open(f'{ROOT}/runs/sx/t/sets_{tag}.json'))", "rows = json.load(open(f'{ROOT}/runs/sx/af/sets_{tag}.json'))"),
         ("assert name.startswith('testd-'); f, z = run(np.load(f'{NPY}/{data}.npy', mmap_mode='r'), idx, pre)", "assert name.startswith('af-'); f, z = run(np.load(f'{ROOT}/runs/sx/af/npy/{data}.npy', mmap_mode='r'), idx, pre)")]
elif what == 'cfs_extract':
    assert 'runs/sx/af/cfs_l7' in sys.argv and arg('--prefix') == 'af-' and arg('--lam') == '7'
    tag, seed = arg('--tag'), arg('--seed'); src_ = f'{ROOT_}/runs/sx/cfs_l7/s{seed}/{tag}'; od_ = f'{ROOT_}/runs/sx/af/cfs_l7/s{seed}/{tag}'; os.makedirs(od_, exist_ok=True)
    for f_ in ('bank__z.npy', 'bank__idx.npy'):
        if not os.path.exists(f'{od_}/{f_}'): os.symlink(f'{src_}/{f_}', f'{od_}/{f_}')
    if not os.path.exists(f'{od_}/meta.json'): shutil.copy(f'{src_}/meta.json', f'{od_}/meta.json')
    P = os.path.join(HERE, 'e11_cfs_extract.py')
    R = [("json.load(open(f'{ROOT}/runs/e11/sets_{a.tag}.json'))", "json.load(open(f'{ROOT}/runs/sx/af/sets_{a.tag}.json'))"),
         ("x = np.load(f'{NPY}/{data}.npy', mmap_mode='r')[np.asarray(idx, dtype=np.int64)]", "x = np.load(f'{ROOT}/runs/sx/af/npy/{data}.npy', mmap_mode='r')[np.asarray(idx, dtype=np.int64)]")]
else:
    assert what == 'cfs_score' and 'runs/sx/af/cfs_l7' in sys.argv
    P = os.path.join(HERE, 'cfs_score.py'); R = []                 # cfs_score.py scores every stored set of the run directory
src = open(P).read()
for a_, b_ in R: assert src.count(a_) == 1, a_; src = src.replace(a_, b_)
exec(compile(src, P, 'exec'), {'__file__': P, '__name__': '__main__'})
