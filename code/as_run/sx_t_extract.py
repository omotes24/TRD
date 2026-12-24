# sx_t_extract.py -- PROTOCOL_T.md, part 1: f at U and the amplitude profile 1..X of the testd sets, ONE truncated pass per image (sigma_1 = 0.01, shared noise image of the
#   seed; the image is transformed, the noise is not), as the stored features of the test evaluation (runs/sx/nt/feat).  No AUROC here.
#   Before the sets: the first 64 bank images (upright and transposed) against the stored bank features.
#   output: runs/sx/t/feat/s<seed>/<tag>/{tv/<set>.npy [n, 1, 2C] float16, ap/<set>.npy [n, nb] float32, meta.json}     usage: python code/sx_t_extract.py <gpu> <tag> <seed>
import os, sys, re, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, PATS, bank_indices, part
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; seed = int(sys.argv[3]); spec, bankset, bs = SPEC[tag]; bs = min(bs, 250); t0 = time.time(); log = lambda *s: print(*s, flush=True)
CA = f'{ROOT}/runs/sx/nt/feat/s{seed}/{tag}'; MC = json.load(open(f'{CA}/ap/meta.json')); OD = f'{ROOT}/runs/sx/t/feat/s{seed}/{tag}'; assert not os.path.exists(f'{OD}/meta.json'), 'done already'
os.makedirs(f'{OD}/tv', exist_ok=True); os.makedirs(f'{OD}/ap', exist_ok=True)
den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); order, shape, hs = [], {}, []
def disc(name):
    def h(m, i, o):
        o = o[0] if isinstance(o, (list, tuple)) else o
        if torch.is_tensor(o) and o.ndim == 4: order.append(name); shape[name] = tuple(o.shape[1:])
    return h
for name in mods:
    if any(re.search(p, name) for p in PATS): hs.append(mods[name].register_forward_hook(disc(name)))
full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r')
with torch.no_grad(): den(to_t(np.array(full[:2], copy=True, order='C'), dev), 0.2)
for h in hs: h.remove()
assert len(order) == len(set(order)) == MC['n_blocks'], (len(order), MC['n_blocks'])
bu = order.index(MC['upright']); bx = order.index(MC['exit']); assert bu == MC['i_upright'] and bx == MC['i_exit'] and part(order[bx]) == 'dec' and shape[order[bx]][-1] == 2 * shape[order[bu]][-1]
assert order[bu] == json.load(open(f'{ROOT}/runs/knorm/up/s{seed}/{tag}/meta.json'))['name']; C = shape[order[bu]][0]; nb = bx + 1; store = {}
class Stop(Exception): pass
def rd(i):
    def h(m, inp, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mean = o.mean((2, 3))
        store[i] = (o - mean[:, :, None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
        if i == bu: store['f'] = torch.cat([mean, o.std((2, 3), correction=0)], 1)
        if i == bx: raise Stop()
    return h
for i in range(nb): mods[order[i]].register_forward_hook(rd(i))
@torch.no_grad()
def feats(x):
    store.clear(); eps = shared_noise(x.shape[1:], seed, 0, 0, dev)
    try: den(x + 0.01 * eps, 0.01)
    except Stop: pass
    assert len(store) == nb + 1, len(store)
    return store['f'].half().cpu().numpy(), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy()
def run(data, idx, pre):
    idx = np.asarray(idx, np.int64); Fo = np.empty((len(idx), 2 * C), np.float16); Zo = np.empty((len(idx), nb), np.float32)
    for i in range(0, len(idx), bs):
        x = to_t(np.ascontiguousarray(np.stack([data[j] for j in idx[i:i + bs]])), dev); f, z = feats(x if pre in ('none', 'id') else TF[pre][0](x)); Fo[i:i + len(x)] = f; Zo[i:i + len(x)] = z
    return Fo, Zo
bidx, _ = bank_indices(len(full)); k = 64; chk = {}; un = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
cf = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:k], np.float32); cz = np.asarray(np.load(f'{CA}/ap/bank.npy', mmap_mode='r')[:k], np.float32)
for v, pre in ((0, 'id'), (6, 'transp')):
    f, z = run(full, bidx[:k], pre); chk[pre] = dict(f_unit_max_abs=float(np.abs(un(f.astype(np.float32)) - un(cf[:, v])).max()), z_max_abs=float(np.abs(z - cz[:, v]).max()))
log(tag, seed, 'check against the stored bank (64 images, upright and transposed):', chk); assert all(c['f_unit_max_abs'] < 5e-3 and c['z_max_abs'] < 5e-3 for c in chk.values()), chk
rows = json.load(open(f'{ROOT}/runs/sx/t/sets_{tag}.json')); n_img = 0
for name, data, idx, pre in rows:
    assert name.startswith('testd-'); f, z = run(np.load(f'{NPY}/{data}.npy', mmap_mode='r'), idx, pre)
    np.save(f'{OD}/tv/{name}.npy', f[:, None]); np.save(f'{OD}/ap/{name}.npy', z); n_img += len(idx)
json.dump(dict(tag=tag, seed=seed, upright=order[bu], i_upright=bu, exit=order[bx], i_exit=bx, n_profile=nb, n_blocks=len(order), C=C, sets=[r[0] for r in rows], check=chk, batch=bs, seconds=time.time() - t0), open(f'{OD}/meta.json', 'w'), indent=1)
log('SX_T_EXTRACT_DONE', tag, seed, len(rows), 'sets', n_img, 'images', f'{time.time() - t0:.0f}s')
