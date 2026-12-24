# sx_t_cfs.py -- PROTOCOL_T.md, part 1: CFS (lambda = 7, both heads) on the testd sets with the frozen scripts, only their inputs / outputs redirected (nothing outside runs/sx is written).
#   The bank descriptors and the hooks are those of the test evaluation (runs/sx/cfs_l7/s<seed>/<tag>: bank__z.npy, bank__idx.npy, meta.json), linked into runs/sx/t/cfs_l7.
#   usage: DG_FP16=0 python code/sx_t_cfs.py extract --tag <tag> --gpu <g> --seed <s> --lam 7 --out runs/sx/t/cfs_l7 --prefix testd-
#          python code/sx_t_cfs.py score --tag <tag> --gpu <g> --seed <s> --run runs/sx/t/cfs_l7
import os, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT_ = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); what = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]
arg = lambda k: sys.argv[sys.argv.index(k) + 1]
assert 'runs/sx/t/cfs_l7' in sys.argv
if what == 'extract':
    tag, seed = arg('--tag'), arg('--seed'); src_ = f'{ROOT_}/runs/sx/cfs_l7/s{seed}/{tag}'; od_ = f'{ROOT_}/runs/sx/t/cfs_l7/s{seed}/{tag}'; os.makedirs(od_, exist_ok=True)
    for f_ in ('bank__z.npy', 'bank__idx.npy'):
        if not os.path.exists(f'{od_}/{f_}'): os.symlink(f'{src_}/{f_}', f'{od_}/{f_}')
    if not os.path.exists(f'{od_}/meta.json'): shutil.copy(f'{src_}/meta.json', f'{od_}/meta.json')
    P = os.path.join(HERE, 'e11_cfs_extract.py'); R = [("json.load(open(f'{ROOT}/runs/e11/sets_{a.tag}.json'))", "json.load(open(f'{ROOT}/runs/sx/t/sets_{a.tag}.json'))")]
else:
    P = os.path.join(HERE, 'cfs_score.py'); R = []            # cfs_score.py scores every stored set of the run directory
src = open(P).read()
for a_, b_ in R: assert src.count(a_) == 1, a_; src = src.replace(a_, b_)
exec(compile(src, P, 'exec'), {'__file__': P, '__name__': '__main__'})
