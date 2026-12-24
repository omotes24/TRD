# descriptors.py -- the two descriptors of an image from ONE truncated forward pass of the frozen denoiser (Section 5.2).
#
#   y = x + sigma_1 * eps,  sigma_1 = 0.01,  eps = one standard normal draw of the shape of the network input, the same for every image
#   (training images, their transposed copies and test images; the noise seed selects the draw).  D(y, sigma_1) runs up to the exit
#   block b_2 and stops there.
#     f_1(x): [per-channel spatial mean, per-channel spatial standard deviation] of the output of the readout block b_1 (2C numbers; the
#             score normalizes f_1 to unit length)
#     f_2(x): the amplitude of every block b = 1..b_2, a_b(x) = mean over channels of log max_{h,w} |o_bc(h, w) - mean_{h,w} o_bc|, the
#             maximum bounded below by 1e-20 (the score standardizes each component with the upright training images)
#   f_1 is returned in float16 and f_2 in float32, as stored for the numbers on the test images; half=False keeps f_1 in float32, as in the
#   experiments on the development images (analyses/).
import numpy as np
import torch
from .blocks import list_blocks, exit_block, part

SIGMA_1 = 0.01


def to_tensor(x_uint8, device):
    """uint8 images [B, H, W, C] or [B, H, W] -> float [B, C, H, W] in [-1, 1]"""
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(device)
    if x.ndim == 3: x = x[..., None]
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1.0


def shared_noise(shape, seed, device):
    """The noise image of a noise seed (one draw for every image)."""
    g = torch.Generator(device='cpu').manual_seed(int(seed) * 1000003)
    return torch.randn([1] + list(shape), generator=g).to(device)


TRANSFORMS = {'none': lambda x: x, 'id': lambda x: x,
              'transp': lambda x: x.transpose(2, 3),                       # rows and columns swapped (gives the reference distance)
              'hflip': lambda x: x.flip(3),                                # mirrored left to right
              'vflip': lambda x: x.flip(2),                                # upside down
              'rot90': lambda x: x.rot90(1, (2, 3)), 'rot180': lambda x: x.rot90(2, (2, 3)), 'rot270': lambda x: x.rot90(3, (2, 3)),
              'atransp': lambda x: x.transpose(2, 3).flip(2).flip(3)}      # mirrored in the other diagonal
SYMMETRIES = ['id', 'rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']      # the eight symmetries of the square


class _Stop(Exception):
    pass


class Extractor:
    """f_1 at the readout block b_1 and f_2 (the amplitudes of blocks 1..b_2), from one pass that stops at the exit block b_2.

    ex = Extractor(den, net, readout, x_probe, seed);  f1, f2 = ex(x)     x: float images [B, C, H, W] in [-1, 1]
    The exit block b_2 follows from b_1 (blocks.exit_block); x_probe: two training images for listing the blocks.
    half: f_1 in float16 (default) or in float32."""
    def __init__(self, den, net, readout, x_probe, seed, sigma=SIGMA_1, half=True):
        self.den, self.seed, self.sigma, self.half, self.enabled = den, seed, sigma, half, True      # enabled = False: the hooks do nothing (complete passes)
        order, shape = list_blocks(den, net, x_probe)
        self.readout, self.exit = readout, exit_block(order, shape, readout)
        self.i_readout, self.i_exit = order.index(self.readout), order.index(self.exit)
        self.blocks = order[:self.i_exit + 1]; self.C = shape[readout][0]; self.store = {}
        mods = dict(net.named_modules())
        for i, name in enumerate(self.blocks): mods[name].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def h(m, inp, out):
            if not self.enabled: return
            o = (out[0] if isinstance(out, (tuple, list)) else out).float(); mean = o.mean((2, 3))
            self.store[i] = (o - mean[:, :, None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
            if i == self.i_readout: self.store['f1'] = torch.cat([mean, o.std((2, 3), correction=0)], 1)
            if i == self.i_exit: raise _Stop()
        return h

    @torch.no_grad()
    def __call__(self, x):
        self.store.clear(); eps = shared_noise(x.shape[1:], self.seed, x.device)
        try: self.den(x + self.sigma * eps, self.sigma)
        except _Stop: pass
        assert len(self.store) == len(self.blocks) + 1
        f1 = (self.store['f1'].half() if self.half else self.store['f1']).cpu().numpy(); f2 = torch.stack([self.store[i] for i in range(len(self.blocks))], 1).cpu().numpy()
        return f1, f2

    def run(self, images, idx, transform='none', batch=250, device='cuda'):
        """Descriptors of images[idx] (uint8 array, possibly memory-mapped) after the transform (a name in TRANSFORMS or a function of the image
        tensor): f_1 [n, 2C] float16 or float32, f_2 [n, b_2] float32."""
        t = TRANSFORMS[transform] if isinstance(transform, str) else transform
        idx = np.asarray(idx, np.int64); F1 = np.empty((len(idx), 2 * self.C), np.float16 if self.half else np.float32); F2 = np.empty((len(idx), len(self.blocks)), np.float32)
        for i in range(0, len(idx), batch):
            x = to_tensor(np.stack([images[j] for j in idx[i:i + batch]]), device); f1, f2 = self(t(x))
            F1[i:i + len(x)] = f1; F2[i:i + len(x)] = f2
        return F1, F2


def bank_indices(n_train, n_bank=50000):
    """The training images of the bank: all of them if there are at most 50,000, otherwise 50,000 drawn without replacement (seed 0), sorted."""
    return np.sort(np.random.RandomState(0).choice(n_train, n_bank, replace=False)) if n_bank < n_train else np.arange(n_train)


def dev_bank_indices(n_train):
    """The 5,000 training images that make up the bank of the experiments on the development images (val1, val2), in the order used.  The
    readout rule uses the same images, transformed, as its queries."""
    bank = bank_indices(n_train); perm = np.random.RandomState(0).permutation(len(bank)); return bank[np.concatenate([perm[:1000], perm[5000:9000]])]


def rule_bank_indices(n_train, n=10000):
    """The 10,000 upright training images against which the readout rule measures the discriminability (a subset of the bank, sorted)."""
    bank = bank_indices(n_train); return bank[np.sort(np.random.RandomState(1).permutation(len(bank))[:min(n, len(bank))])]
