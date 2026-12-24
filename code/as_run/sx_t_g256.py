# sx_t_g256.py -- PROTOCOL_T.md, part 2: the features of the frozen detector on the 256x256 LSUN tier under an image-history control (half | quarter | grey).
#   The pass of addendum G (code/sx_g_extract.py): sigma_1 = 0.01, shared noise image of the seed (the image is transformed, the noise is not), fp16 model, stopped at X; U and X as
#   stored in runs/sx/g/feat/s<seed>/lsb256/meta.json (NOT re-selected).  Bank: the 10,000 processed bank images, upright and transposed.  Sets: the te- rows of runs/tc3/sets_lsb256.json.
#   'check' (no control): the first 48 bank images of the ORIGINAL arrays against the stored features of addendum G.
#   output: runs/sx/t/g256/feat/<ctl>/s<seed>/{bank_f_p<i>of<n>.npy [n_i, 2, 2C] float16, bank_z_p<i>of<n>.npy [n_i, 2, nb], <set>_f.npy, <set>_z.npy, meta.json}
#   usage: python code/sx_t_g256.py <gpu> <ctl> <seed> bank <i>/<n>  |  ... sets  |  python code/sx_t_g256.py <gpu> none <seed> check
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore, admwrap
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); ctl = sys.argv[2]; seed = int(sys.argv[3]); what = sys.argv[4]; tag = 'lsb256'; bs = 8; sig = 0.01; log = lambda *s: print(*s, flush=True); t0 = time.time()
assert ctl in ('half', 'quarter', 'grey') or (ctl == 'none' and what == 'check')
SRC = NPY if ctl == 'none' else f'{ROOT}/runs/sx/t/g256/data/{ctl}'; G = f'{ROOT}/runs/sx/g/feat/s{seed}/{tag}'; MG = json.load(open(f'{G}/meta.json'))
M = json.load(open(f'{ROOT}/runs/tc3/feat/s0/{tag}/meta.json')); BL = M['blocks']; bu, bx = MG['i_upright'], MG['i_exit']; assert BL[bu] == MG['upright'] == 'output_blocks.1' and BL[bx] == MG['exit'] == 'output_blocks.4'; nb = bx + 1; C = MG['C']
OD = f'{ROOT}/runs/sx/t/g256/feat/{ctl}/s{seed}'; ORI = ['id', 'transp']
admwrap.CKPT = f'{ROOT}/ckpt/lsun_bedroom.pt'; den, net = admwrap.load_adm(dev, fp16=True); mods = dict(net.named_modules()); store = {}
class Stop(Exception): pass
def mk(i):
    def f(m, inp, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float()
        store[i] = (o - o.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
        if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
        if i == bx: raise Stop()
    return f
for i in range(nb): mods[BL[i]].register_forward_hook(mk(i))
@torch.no_grad()
def one(x):
    eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
    try: den(x + sig * eps, sig)
    except Stop: pass
    assert len(store) == nb + 1, len(store)
    return store['f'].half().cpu().numpy(), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy()
full = np.load(f'{SRC}/l256_bedroom_bank.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); ids = bidx[small]; N = len(ids); assert N == 10000
def bank(sel):
    Fo = np.empty((len(sel), 2, 2 * C), np.float16); Zo = np.empty((len(sel), 2, nb), np.float32)
    for i in range(0, len(sel), bs):
        x = to_t(np.ascontiguousarray(np.stack([full[j] for j in ids[sel[i:i + bs]]])), dev)
        for v, pre in enumerate(ORI): f, z = one(x if pre == 'id' else TF[pre][0](x)); Fo[i:i + len(x), v] = f; Zo[i:i + len(x), v] = z
        if i % (bs * 100) == 0: log('  bank', i, len(sel), f'{time.time() - t0:.0f}s')
    return Fo, Zo
meta = dict(tag=tag, ctl=ctl, seed=seed, sigma=sig, upright=BL[bu], i_upright=bu, exit=BL[bx], i_exit=bx, n_profile=nb, C=C, ori=ORI)
if what == 'check':
    k = 48; Fo, Zo = bank(np.arange(k)); n0 = len([f for f in os.listdir(G) if f.startswith('bank_f_p')]); rf = np.load(f'{G}/bank_f_p0of{n0}.npy')[:k][:, [0, 6]].astype(np.float32); rz = np.load(f'{G}/bank_z_p0of{n0}.npy')[:k][:, [0, 6]]
    un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True); d = dict(f_unit_max_abs=float(np.abs(un(Fo.astype(np.float32)) - un(rf)).max()), z_max_abs=float(np.abs(Zo - rz).max()))
    log('SX_T_G256_CHECK', seed, 'first 48 bank images (upright, transposed) against the stored features of addendum G:', d); assert d['f_unit_max_abs'] < 5e-3 and d['z_max_abs'] < 5e-3
elif what == 'bank':
    os.makedirs(OD, exist_ok=True); i0, n0 = [int(v) for v in sys.argv[5].split('/')]; sel = np.array_split(np.arange(N), n0)[i0]; Fo, Zo = bank(sel)
    for nm, arr in (('f', Fo), ('z', Zo)): np.save(f'{OD}/bank_{nm}_p{i0}of{n0}.tmp.npy', arr); os.replace(f'{OD}/bank_{nm}_p{i0}of{n0}.tmp.npy', f'{OD}/bank_{nm}_p{i0}of{n0}.npy')
    log('SX_T_G256_DONE', ctl, seed, 'bank', sys.argv[5], Fo.shape, Zo.shape, f'{time.time() - t0:.0f}s')
else:
    os.makedirs(OD, exist_ok=True); rows = [r for r in json.load(open(f'{ROOT}/runs/tc3/sets_{tag}.json')) if r[0].startswith('te-')]
    for name, data, idx, pre in rows:
        assert pre == 'none' or name.endswith('__' + pre); idx = np.asarray(idx, np.int64); xs = np.load(f'{SRC}/{data}.npy', mmap_mode='r'); Fo = np.empty((len(idx), 2 * C), np.float16); Zo = np.empty((len(idx), nb), np.float32)
        for i in range(0, len(idx), bs):
            x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev); f, z = one(x if pre in ('none', 'id') else TF[pre][0](x)); Fo[i:i + len(x)] = f; Zo[i:i + len(x)] = z
        np.save(f'{OD}/{name}_f.npy', Fo); np.save(f'{OD}/{name}_z.npy', Zo); log('  set', name, len(idx), f'{time.time() - t0:.0f}s')
    json.dump(dict(meta, sets=[r[0] for r in rows]), open(f'{OD}/meta.json', 'w'), indent=1); log('SX_T_G256_DONE', ctl, seed, 'sets', len(rows), f'{time.time() - t0:.0f}s')
