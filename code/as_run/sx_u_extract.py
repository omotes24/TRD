# sx_u_extract.py -- PROTOCOL_U.md: the frozen pass of addendum G (code/sx_g_extract.py, copied unchanged: sigma_1 = 0.01, the shared noise image
#   of the seed (the image is transformed, the noise is not), fp16 model, batch 8, STOPPED at X; U and X as stored in
#   runs/sx/g/feat/s<seed>/adm256c/meta.json, not re-selected) on the rows of runs/sx/u/sets_u.json.
#   Row = [name, array (path under $TRD_ROOT), positions or 'all', view]; this process takes part <i>/<n> of the positions of every row of the stage.
#   output: runs/sx/u/feat/s<seed>/<name>_{f,z}_p<i>of<n>.npy  (f float16 [m, 2C] = [channel mean, channel std] of U; z float32 [m, X] amplitudes)
#   'check': the first 16 bank images of part 0/4 (views id, transp) and the first 16 te-id images of addendum G (read from the stored
#            arrays and from the new arrays) against the stored features of addendum G; the chain stops if they differ.
#   usage: python code/sx_u_extract.py <gpu> <seed> <i>/<n> <stage>        stage: check | e1 | atlas | ctl | bank100
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore, admwrap
from dgcore import ROOT, to_t, TF, shared_noise
from ct_extract_defs import bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); seed = int(sys.argv[2]); i0, n0 = [int(v) for v in sys.argv[3].split('/')]; stage = sys.argv[4]
tag = 'adm256c'; bs = 8; sig = 0.01; log = lambda *s: print(*s, flush=True); t0 = time.time()
G = f'{ROOT}/runs/sx/g/feat/s{seed}/{tag}'; MG = json.load(open(f'{G}/meta.json'))
M = json.load(open(f'{ROOT}/runs/tc3/feat/s0/{tag}/meta.json')); BL = M['blocks']; bu, bx = MG['i_upright'], MG['i_exit']
assert BL[bu] == MG['upright'] and BL[bx] == MG['exit'] and (bu, bx) == (21, 26), (bu, bx, MG['upright'], MG['exit'])
nb = bx + 1; C = MG['C']; OD = f'{ROOT}/runs/sx/u/feat/s{seed}'; os.makedirs(OD, exist_ok=True)
admwrap.CKPT = f'{ROOT}/ckpt/256x256_diffusion_uncond.pt'; den, net = admwrap.load_adm(dev, fp16=True); mods = dict(net.named_modules()); store = {}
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
def feats(xs, idx, pre):
    Fo = np.empty((len(idx), 2 * C), np.float16); Zo = np.empty((len(idx), nb), np.float32)
    for i in range(0, len(idx), bs):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev); f, z = one(x if pre in ('none', 'id') else TF[pre][0](x)); Fo[i:i + len(x)] = f; Zo[i:i + len(x)] = z
        if i % (bs * 250) == 0 and len(idx) > 4000: log('   ', i, len(idx), f'{time.time() - t0:.0f}s')
    return Fo, Zo
dif = lambda a, b: float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).max())
if stage == 'check':
    full = np.load(f'{ROOT}/data/npy/j256_imagenet_train10.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); ids = bidx[small]
    sel = np.array_split(np.arange(len(ids)), 4)[0][:16]; RF = np.load(f'{G}/bank_f_p0of4.npy', mmap_mode='r'); RZ = np.load(f'{G}/bank_z_p0of4.npy', mmap_mode='r'); out = {}
    for v, pre in ((0, 'none'), (6, 'transp')): f, z = feats(full, ids[sel], pre); out[f'bank_{pre}'] = [dif(f, RF[:16, v]), dif(z, RZ[:16, v])]
    row = [r for r in json.load(open(f'{ROOT}/runs/tc3/sets_{tag}.json')) if r[0] == 'te-id'][0]; idx = np.asarray(row[2], np.int64)[:16]
    TFf = np.load(f'{G}/te-id_f.npy', mmap_mode='r'); TZ = np.load(f'{G}/te-id_z.npy', mmap_mode='r')
    f, z = feats(np.load(f'{ROOT}/data/npy/j256_imagenet_val.npy', mmap_mode='r'), idx, 'none'); out['te-id'] = [dif(f, TFf[:16]), dif(z, TZ[:16])]
    Pj = [l.strip() for l in open(f'{ROOT}/data/npy/j256_imagenet_val_paths.txt') if l.strip()]
    Pu = {l.strip(): k for k, l in enumerate(open(f'{ROOT}/runs/sx/u/data/u256_imagenet_paths.txt')) if l.strip()}; pos = np.asarray([Pu[Pj[j]] for j in idx], np.int64)
    f, z = feats(np.load(f'{ROOT}/runs/sx/u/data/u256_imagenet.npy', mmap_mode='r'), pos, 'none'); out['te-id_from_u256'] = [dif(f, TFf[:16]), dif(z, TZ[:16])]
    ok = all(a < 0.25 and b < 0.1 for a, b in out.values()); json.dump(dict(seed=seed, max_abs_diff_f_z=out, ok=ok), open(f'{ROOT}/runs/sx/u/check_s{seed}.json', 'w'), indent=1)
    log('SX_U_CHECK', seed, out, 'OK' if ok else 'FAILED'); sys.exit(0 if ok else 1)
S = json.load(open(f'{ROOT}/runs/sx/u/sets_u.json'))['stages'][stage]
for name, data, idx, pre in S:
    fo, zo = f'{OD}/{name}_f_p{i0}of{n0}.npy', f'{OD}/{name}_z_p{i0}of{n0}.npy'
    if os.path.exists(fo) and os.path.exists(zo): log('  exists', name); continue
    xs = np.load(f'{ROOT}/{data}', mmap_mode='r'); idx = np.arange(len(xs)) if idx == 'all' else np.asarray(idx, np.int64); part = np.array_split(idx, n0)[i0]
    Fo, Zo = feats(xs, part, pre); np.save(fo + '.tmp.npy', Fo); os.replace(fo + '.tmp.npy', fo); np.save(zo + '.tmp.npy', Zo); os.replace(zo + '.tmp.npy', zo)
    log('  row', name, len(part), f'{time.time() - t0:.0f}s')
json.dump(dict(stage=stage, seed=seed, part=sys.argv[3], tag=tag, sigma=sig, upright=BL[bu], exit=BL[bx], i_upright=bu, i_exit=bx, C=C, n_profile=nb, rows=[r[0] for r in S]),
          open(f'{OD}/meta_{stage}_p{i0}of{n0}.json', 'w'), indent=1)
log('SX_U_EXTRACT_DONE', stage, seed, sys.argv[3], f'{time.time() - t0:.0f}s')
