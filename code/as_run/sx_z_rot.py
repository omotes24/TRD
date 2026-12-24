# sx_z_rot.py -- PROTOCOL_SX.md, addendum Z (rotations by angles that are not multiples of 90 degrees as the unit of length).  DEVELOPMENT: this script reads TRAIN images only.
#   The 5,000 bank images of runs/sx/q/gx (positions runs/up/feat/s0/<tag>/views__idx.npy), each passed once per view, exactly as code/sx_m_col.py:
#   f = [channel mean, channel std] of the block U, z = amplitude (channel mean of log max |o - mean|) of the blocks 1..X; sigma_1 = 0.01; the shared noise image of seed 0;
#   the image is transformed, the noise is not.
#   Views (bilinear resampling, F.grid_sample, align_corners=False, about the centre of the image):
#     r<d>   rotation by d degrees counter-clockwise as displayed, d = 15, 30, ..., 345, reflection padding of the corners
#     q<d>   round trip: rotated by d and back by -d (same resampling): the orientation of the image is unchanged, the blur and the corners of the resampling remain
#     z<d>, zq<d>   the same with zero padding (mid-grey corners), d = 45, 60, 120
#     m<a>, mm<a>   mirror about the axis through the centre at a degrees from the horizontal (counter-clockwise as displayed), a = 15, 30, 60, 75, 105, 120, 150, 165;
#                   mm = the same mirror applied twice (orientation unchanged, resampling twice)
#     c90 c180 c270 cm135 cid   checks: the same resampling where it is exact (must equal x.rot90(k), x.transpose and x in pixels, and reproduce the stored bank features)
#   usage: python code/sx_z_rot.py <gpu> <tag>   -> runs/sx/z/rot/<tag>.npz (f [N, V, 2C], z [N, V, nb]), runs/sx/z/rot/<tag>.json (views, checks, seconds)
import os, sys, json, time, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, SIGS, bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; spec, bankset, bs = SPEC[tag]; sig = SIGS[0]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
assert abs(sig - 0.01) < 1e-9
fd = f'{ROOT}/runs/up/feat/s0/{tag}'; M = json.load(open(f'{fd}/meta.json')); BL = M['blocks']; MA = json.load(open(f'{ROOT}/runs/sx/nt/feat/s0/{tag}/ap/meta.json')); bu, bx = MA['i_upright'], MA['i_exit']; nb = bx + 1
OD = f'{ROOT}/runs/sx/z/rot'; os.makedirs(OD, exist_ok=True); QD = f'{ROOT}/runs/sx/q/gx/{tag}'
if os.path.exists(f'{OD}/{tag}.npz'): sys.exit(f'{OD}/{tag}.npz exists')

def resample(x, A, pad):                 # out(p) = in(A p), p in normalised coordinates (x to the right, y downwards); square images
    g = F.affine_grid(torch.tensor(A, dtype=torch.float32, device=x.device)[None].repeat(x.shape[0], 1, 1), list(x.shape), align_corners=False)
    return F.grid_sample(x, g, mode='bilinear', padding_mode=pad, align_corners=False)
def rot(d, pad='reflection'):            # counter-clockwise by d degrees as displayed
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return lambda x: resample(x, [[c, -s, 0.0], [s, c, 0.0]], pad)
def mirror(a, pad='reflection'):         # about the line at a degrees from the horizontal, counter-clockwise as displayed: direction (cos a, -sin a) in (x, y-down)
    dx, dy = math.cos(math.radians(a)), -math.sin(math.radians(a)); return lambda x: resample(x, [[2 * dx * dx - 1, 2 * dx * dy, 0.0], [2 * dx * dy, 2 * dy * dy - 1, 0.0]], pad)
two = lambda f, g: (lambda x: g(f(x)))
V = {}
for d in range(15, 360, 15):
    if d % 90: V[f'r{d}'] = rot(d)
for d in range(15, 360, 15):
    if d % 90: V[f'q{d}'] = two(rot(d), rot(-d))
for d in (45, 60, 120): V[f'z{d}'] = rot(d, 'zeros'); V[f'zq{d}'] = two(rot(d, 'zeros'), rot(-d, 'zeros'))
for a in (15, 30, 60, 75, 105, 120, 150, 165): V[f'm{a}'] = mirror(a); V[f'mm{a}'] = two(mirror(a), mirror(a))
V.update(c90=rot(90), c180=rot(180), c270=rot(270), cm135=mirror(135), cid=rot(0))
CHK = {'c90': (TF['rot90'][0], 1), 'c180': (TF['rot180'][0], 2), 'c270': (TF['rot270'][0], 3), 'cm135': (TF['transp'][0], 6), 'cid': (lambda x: x, 0)}   # exact form, index in the bank (ORI of sx_q_gx.py)
VN = list(V)

den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); store = {}
class Stop(Exception): pass
def mk(i):
    def f(m, inp, o):
        o = (o[0] if isinstance(o, (tuple, list)) else o).float(); mu = o.mean((2, 3)); store[i] = (o - mu[..., None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
        if i == bu: store['u'] = torch.cat([mu, o.std((2, 3), correction=0)], 1)
        if i == bx: raise Stop()
    return f
for i in range(nb): mods[BL[i]].register_forward_hook(mk(i))
@torch.no_grad()
def both(x, seed=0):
    eps = shared_noise(x.shape[1:], seed, 0, 0, dev); store.clear()
    try: den(x + sig * eps, sig)
    except Stop: pass
    return store['u'].cpu().numpy().astype(np.float32), torch.stack([store[i] for i in range(nb)], 1).cpu().numpy().astype(np.float32)
full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); pos = np.load(f'{fd}/views__idx.npy'); N = len(pos); Fo, Zo = [], []; pixchk = {}
for i in range(0, N, bs):
    x = to_t(np.stack([full[j] for j in bidx[pos[i:i + bs]]]), dev)
    if i == 0:
        assert x.shape[-1] == x.shape[-2]
        for k, (ex, _) in CHK.items(): pixchk[k] = float((V[k](x) - ex(x)).abs().max())
        assert max(pixchk.values()) < 1e-4, pixchk
        log(tag, 'pixel check (max abs difference to the exact form):', pixchk, f'range of x {float(x.min()):.2f} .. {float(x.max()):.2f}')
    r = [both(V[k](x)) for k in VN]; Fo.append(np.stack([a for a, _ in r], 1)); Zo.append(np.stack([b for _, b in r], 1))
Fo = np.concatenate(Fo); Zo = np.concatenate(Zo); B = np.load(f'{QD}/bank.npz'); C = B['f'].shape[-1] // 5; assert Fo.shape[-1] == 2 * C and len(B['f']) == N
featchk = {k: dict(f=float(np.abs(Fo[:, VN.index(k)] - B['f'][:, j, :2 * C]).max()), z=float(np.abs(Zo[:, VN.index(k)] - B['z'][:, j, :, 0]).max())) for k, (_, j) in CHK.items()}
np.savez(f'{OD}/{tag}.npz', f=Fo, z=Zo)
json.dump(dict(tag=tag, views=VN, N=N, C=C, nb=nb, bu=bu, bx=bx, pixel_check=pixchk, feature_check=featchk, seconds=time.time() - t0), open(f'{OD}/{tag}.json', 'w'))
log('SX_Z_ROT_DONE', tag, f'{N} images x {len(VN)} views', 'feature check (max abs difference to the stored bank):', json.dumps(featchk), f'{time.time() - t0:.0f}s')
