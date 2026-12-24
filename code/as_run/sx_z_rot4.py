# sx_z_rot4.py -- PROTOCOL_SX.md, addendum Z4 (rotations that are EXACT: isotropic band limit + disc).  DEVELOPMENT: this script reads TRAIN images only.
#   The three-shear Fourier rotation of a full-band image is not exact (the corners of the square spectrum, |k| > 0.5, alias: 45 + 45 degrees differs from the exact quarter turn).
#   Here every view is: reflection padding to twice the size -> isotropic low-pass (raised cosine, pass |k| <= 0.40, zero from 0.46 cycles per pixel: inside the bound 0.462 under
#   which no step of the three shears aliases for |phi| <= 45) -> [rotation] -> crop -> the disc of addendum Z3.  No clamping, no rounding.  All views share the band limit and the disc,
#   so a rotated view differs from the reference only by the rotation, whatever the angle.
#     LM       the band-limited masked upright image (reference of every unit of this addendum)
#     LMT, LMR90, LMR180, LMR270, LMH   the same with the exact transposition / quarter turns / mirror
#     LMf<d>   the same with the band-limited Fourier rotation by d = 15, 30, ..., 345 (not multiples of 90)
#   (the rest of the header of code/sx_z_rot2.py follows; only the views differ)
#   Same bank images, pass, hooks, noise and descriptors as code/sx_z_rot.py (= code/sx_m_col.py); only the resampling of the view changes:
#     f<d>   rotation by d = 15, 30, ..., 345 degrees (not multiples of 90), counter-clockwise as displayed, by Fourier (sinc) interpolation: the exact quarter turn nearest to d
#            (a permutation of the pixels) and the remainder |phi| <= 45 by three shears (Paeth / Unser), each a phase shift of the rows or columns in the Fourier domain; the image
#            is reflection-padded to twice its size first (periodic boundary far from the crop) and cropped back; the result is clamped to the pixel range and rounded to 8 bits.
#     fq<d>  round trip of f<d> (by d, then by -d, each step a full view of its own): orientation unchanged; corners, ringing and rounding remain -- the control.
#     n<d>, nq<d>   nearest-neighbour rotation (every output pixel is one input pixel: no blur, jagged edges), reflection padding, and its round trip.
#     fm<a>  mirror about the axis at a = 15, 30, 60, 75, 105, 120, 150, 165 degrees by the Fourier route: vflip (exact) followed by the Fourier rotation by 2a.
#     b8_<d> bilinear rotation of addendum Z rounded to 8 bits, d = 45, 60, 120 (separates the rounding from the blur).
#   Pixel checks (asserted): the Fourier route and the nearest route at 90, 180, 270 degrees equal x.rot90(k).  Blur of every view (and of the bilinear views of addendum Z):
#   ratio of the energy of the discrete Laplacian of the view to that of the upright image, central quarter of the image (no corners), geometric mean over the bank images.
#   usage: python code/sx_z_rot4.py <gpu> <tag>   -> runs/sx/z/rot4/<tag>.npz (f [N, V, 2C], z [N, V, nb]), runs/sx/z/rot4/<tag>.json (views, checks, seconds)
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
OD = f'{ROOT}/runs/sx/z/rot4'; os.makedirs(OD, exist_ok=True)
if os.path.exists(f'{OD}/{tag}.npz'): sys.exit(f'{OD}/{tag}.npz exists')

def resample(x, A, pad, mode='bilinear'):
    g = F.affine_grid(torch.tensor(A, dtype=torch.float32, device=x.device)[None].repeat(x.shape[0], 1, 1), list(x.shape), align_corners=False)
    return F.grid_sample(x, g, mode=mode, padding_mode=pad, align_corners=False)
def rot(d, pad='reflection', mode='bilinear'):               # as code/sx_z_rot.py (counter-clockwise as displayed)
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return lambda x: resample(x, [[c, -s, 0.0], [s, c, 0.0]], pad, mode)
q8 = lambda y: torch.round((y.clamp(-1, 1) + 1) * 127.5) / 127.5 - 1      # an 8-bit image again (to_t: u / 127.5 - 1)
def _shear(x, a, dim):                       # line i (along the other axis) shifted by a * (i - centre) pixels along dim, by a phase in the Fourier domain (sinc interpolation)
    n = x.shape[dim]; m = x.shape[-2] if dim == -1 else x.shape[-1]
    k = torch.fft.fftfreq(n, device=x.device, dtype=torch.float64); i = torch.arange(m, device=x.device, dtype=torch.float64) - (m - 1) / 2
    ph = torch.exp(-2j * math.pi * (a * i)[:, None] * k[None, :])
    if dim == -2: ph = ph.T
    return torch.fft.ifft(torch.fft.fft(x.double(), dim=dim) * ph, dim=dim).real
def frot(d):
    k = int(round(d / 90.0)); phi = d - 90 * k; t = math.tan(math.radians(phi) / 2); s = math.sin(math.radians(phi))
    def f(x):
        H, W = x.shape[-2:]; P = H // 2; y = F.pad(x, (P, P, P, P), mode='reflect')
        if phi != 0: y = _shear(_shear(_shear(y, t, -1), -s, -2), t, -1)        # Sx(t) Sy(-s) Sx(t): counter-clockwise by phi as displayed (x right, y down)
        y = q8(y[..., P:P + H, P:P + W].float())
        return y.rot90(k % 4, (2, 3)) if k % 4 else y
    return f
two = lambda f, g: (lambda x: g(f(x)))
ANG = [d for d in range(15, 360, 15) if d % 90]
def disc_mask(H, device):
    i = torch.arange(H, device=device, dtype=torch.float64) - (H - 1) / 2; return ((i[:, None] ** 2 + i[None, :] ** 2) <= (H / 2) ** 2)[None, None]
MK = {}
def MASK(v):
    H = v.shape[-1]
    if H not in MK: MK[H] = disc_mask(H, v.device)
    return torch.where(MK[H], v, torch.zeros_like(v))
def filt(n, device, r1=0.40, r2=0.46):
    k = torch.fft.fftfreq(n, device=device, dtype=torch.float64); kr = (k[:, None] ** 2 + k[None, :] ** 2).sqrt()
    return torch.where(kr <= r1, torch.ones_like(kr), torch.where(kr >= r2, torch.zeros_like(kr), 0.5 * (1 + torch.cos(math.pi * (kr - r1) / (r2 - r1)))))
FK = {}
def BLIM(x):                                   # padded, band-limited image (double)
    H = x.shape[-1]; P = H // 2; y = F.pad(x, (P, P, P, P), mode='reflect'); n = y.shape[-1]
    if n not in FK: FK[n] = filt(n, x.device)
    return torch.fft.ifft2(torch.fft.fft2(y.double()) * FK[n]).real
def shear3(y, phi): t = math.tan(math.radians(phi) / 2); s = math.sin(math.radians(phi)); return _shear(_shear(_shear(y, t, -1), -s, -2), t, -1)
def crop(y, H): P = H // 2; return y[..., P:P + H, P:P + H].float()
def lmrot(d):
    k = int(round(d / 90.0)); phi = d - 90 * k
    def f(x):
        H = x.shape[-1]; y = BLIM(x)
        if phi != 0: y = shear3(y, phi)
        y = crop(y, H); return MASK(y.rot90(k % 4, (2, 3)) if k % 4 else y)
    return f
LM = lambda x: MASK(crop(BLIM(x), x.shape[-1]))
V = {'LM': LM, 'LMT': lambda x: LM(TF['transp'][0](x)), 'LMR90': lambda x: LM(TF['rot90'][0](x)), 'LMR180': lambda x: LM(TF['rot180'][0](x)), 'LMR270': lambda x: LM(TF['rot270'][0](x)), 'LMH': lambda x: LM(TF['hflip'][0](x))}
for d in ANG: V[f'LMf{d}'] = lmrot(d)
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

with torch.no_grad():
    for i in range(0, N, bs):
        x = to_t(np.stack([full[j] for j in bidx[pos[i:i + bs]]]), dev)
        if i == 0:
            assert x.shape[-1] == x.shape[-2]
            m = MK.setdefault(x.shape[-1], disc_mask(x.shape[-1], x.device)).float()
            for k in ('rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp'): pixchk[k] = float((TF[k][0](m) - m).abs().max())
            for d in (90, 180, 270): pixchk[f'LMf{d}'] = float((lmrot(d)(x) - LM(TF[f'rot{d}'][0](x))).abs().max())
            pixchk['LMT=T(LM)'] = float((V['LMT'](x) - TF['transp'][0](LM(x))).abs().max())
            assert max(pixchk.values()) < 1e-4, pixchk
            y = BLIM(x); H = x.shape[-1]; c = slice(H // 2 + H // 4, H // 2 + 3 * H // 4)
            pixchk['exactness: 45+45 vs 90, mean abs in the centre'] = float((shear3(shear3(y, 45), 45) - y.rot90(1, (2, 3)))[..., c, c].abs().mean())
            pixchk['same without the band limit'] = float((shear3(shear3(F.pad(x, (H // 2,) * 4, mode='reflect').double(), 45), 45) - F.pad(x, (H // 2,) * 4, mode='reflect').double().rot90(1, (2, 3)))[..., c, c].abs().mean())
            pixchk['kept'] = float(m.mean())
            log(tag, 'checks (mask invariance, quarter turns, exactness of the band-limited rotation):', pixchk, f'range of x {float(x.min()):.2f} .. {float(x.max()):.2f}')
        r = [both(V[k](x)) for k in VN]
        Fo.append(np.stack([a for a, _ in r], 1)); Zo.append(np.stack([b for _, b in r], 1))
Fo = np.concatenate(Fo); Zo = np.concatenate(Zo)
np.savez(f'{OD}/{tag}.npz', f=Fo, z=Zo)
json.dump(dict(tag=tag, views=VN, N=N, nb=nb, bu=bu, bx=bx, pixel_check=pixchk, seconds=time.time() - t0), open(f'{OD}/{tag}.json', 'w'))
log('SX_Z_ROT4_DONE', tag, f'{N} images x {len(VN)} views', f'{time.time() - t0:.0f}s')
