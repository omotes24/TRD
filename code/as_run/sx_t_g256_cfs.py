# sx_t_g256_cfs.py -- PROTOCOL_T.md, part 2: CFS (lambda = 7, both heads) on the 256x256 LSUN tier under an image-history control, with the frozen scripts
#   (code/cfs_extract_x.py = cfs_extract.py with the probe batch in chunks, code/cfs_score.py).  As code/run_lsb.py: the tag 'lsb256' and the ADM LSUN bedroom model are registered;
#   the read of runs/ok/sets_lsb256.json is redirected to runs/tc3/sets_lsb256.json (use --prefix te-), and every read of data/npy/l256_*.npy to the processed arrays
#   runs/sx/t/g256/data/<ctl>.  Nothing outside runs/sx is written.
#   usage: DG_FP16=0 python code/sx_t_g256_cfs.py <ctl> extract --tag lsb256 --gpu <g> --seed <s> --lam 7 --out runs/sx/t/g256/cfs/<ctl> --prefix te-
#          python code/sx_t_g256_cfs.py <ctl> score --tag lsb256 --gpu <g> --seed <s> --run runs/sx/t/g256/cfs/<ctl>
import os, sys, runpy, builtins
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ctl, what = sys.argv[1], sys.argv[2]; assert ctl in ('half', 'quarter', 'grey') and f'runs/sx/t/g256/cfs/{ctl}' in sys.argv
import numpy as np, dgcore, ct_extract_defs, admwrap
if what == 'extract':
    ct_extract_defs.SPEC['lsb256'] = ('adm:lsun_bedroom.pt', 'l256_bedroom_bank', 8); _load_model = dgcore.load_model; os.environ.setdefault('CFS_PROBE_CHUNK', '4')
    def load_model(spec, device):
        if spec == 'adm:lsun_bedroom.pt':
            old = admwrap.CKPT; admwrap.CKPT = f'{dgcore.ROOT}/ckpt/lsun_bedroom.pt'
            try: return admwrap.load_adm(device, fp16=os.environ.get('DG_FP16', '1') != '0')
            finally: admwrap.CKPT = old
        return _load_model(spec, device)
    dgcore.load_model = load_model; _open = builtins.open; _np_load = np.load; CD = f'{dgcore.ROOT}/runs/sx/t/g256/data/{ctl}'; seen = []
    def open_(f, *a, **k):
        if isinstance(f, str) and f == f'{dgcore.ROOT}/runs/ok/sets_lsb256.json': f = f'{dgcore.ROOT}/runs/tc3/sets_lsb256.json'
        return _open(f, *a, **k)
    def np_load(f, *a, **k):
        if isinstance(f, str) and os.path.dirname(f) == dgcore.NPY and os.path.basename(f).startswith('l256_'): f = f'{CD}/{os.path.basename(f)}'; assert os.path.exists(f), f; seen.append(f)
        return _np_load(f, *a, **k)
    builtins.open = open_; np.load = np_load
    sys.argv = ['cfs_extract_x.py'] + sys.argv[3:]; runpy.run_path(os.path.join(HERE, 'cfs_extract_x.py'), run_name='__main__'); print('SX_T_G256_CFS redirected reads:', sorted(set(os.path.basename(f) for f in seen)), flush=True)
else:
    sys.argv = ['cfs_score.py'] + sys.argv[3:]; runpy.run_path(os.path.join(HERE, 'cfs_score.py'), run_name='__main__')
