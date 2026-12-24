# readout.py -- the discriminability of the symmetries at every block, and the readout rule (Section 5.2; Appendix B, paragraph "Readout rule").
#
#   Descriptor of a block: [per-channel spatial mean, per-channel spatial standard deviation] of its output, scaled to unit length.
#   For M training images as they are and transformed by each symmetry H of the square, eta_R = -log of the distance to the R-th nearest
#   upright image of a bank (the image itself excluded).  A[b][R][H] = AUROC (%) with which eta_R tells the images as they are from the
#   transformed ones at block b.
#   Readout block b_1: the block with the largest max_R mean_H A[b][R][H].
#   Discriminability of one symmetry at b_1: max_R A[b_1][R][H].
import numpy as np
import torch
import torch.nn.functional as F
from .blocks import list_blocks
from .descriptors import SIGMA_1, SYMMETRIES, TRANSFORMS, shared_noise, to_tensor
from .score import auroc

RANKS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]


class AllBlocks:
    """The channel means and standard deviations of the output of every candidate block, from one full forward pass."""
    def __init__(self, den, net, x_probe, seed=0, sigma=SIGMA_1):
        self.den, self.seed, self.sigma = den, seed, sigma
        self.order, self.shape = list_blocks(den, net, x_probe); self.store = {}; mods = dict(net.named_modules())
        self.handles = [mods[n].register_forward_hook(self._hook(n)) for n in self.order]

    def _hook(self, name):
        def h(m, inp, out):
            o = (out[0] if isinstance(out, (tuple, list)) else out).float(); self.store[name] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
        return h

    @torch.no_grad()
    def __call__(self, x):
        """images in [-1, 1] -> one array [n, 2 C_b] (float16) per block"""
        self.store.clear(); self.den(x + self.sigma * shared_noise(x.shape[1:], self.seed, x.device), self.sigma)
        return [self.store[n].cpu().numpy().astype(np.float16) for n in self.order]

    def close(self):
        for h in self.handles: h.remove()


def neighbor_distances(Q, B, own):
    """Distances between unit vectors: from every row of Q to its R-th nearest row of B, R in RANKS; own: row of B that holds the image itself (-1: none)."""
    out = []; k = min(max(RANKS), len(B) - 1)
    for i in range(0, len(Q), 1024):
        g = Q[i:i + 1024] @ B.T; o = own[i:i + 1024]; m = torch.nonzero(o >= 0).squeeze(1); g[m, o[m]] = -2.0
        out.append((2 * (1 - g.topk(k, dim=1).values)).clamp_min(2e-9).sqrt()[:, [R - 1 for R in RANKS]])
    return torch.cat(out).cpu().numpy().astype(np.float64)


def discriminability(den, net, images, bank_idx, query_idx, device, batch=250, seed=0):
    """images: uint8 array of the training images; bank_idx: rows of the upright bank; query_idx: rows of the images that are transformed.
    Returns the blocks in forward order, their output shapes and A [block, R, symmetry] (symmetries: SYMMETRIES[1:])."""
    get = lambda idx: to_tensor(np.stack([images[int(j)] for j in idx]), device)
    ex = AllBlocks(den, net, get(np.asarray(bank_idx)[:2]), seed); nb = len(ex.order)
    B = [[] for _ in range(nb)]; Q = [[[] for _ in SYMMETRIES] for _ in range(nb)]
    for i in range(0, len(bank_idx), batch):
        for b, v in enumerate(ex(get(bank_idx[i:i + batch]))): B[b].append(v)
    for i in range(0, len(query_idx), batch):
        x = get(query_idx[i:i + batch])
        for s, name in enumerate(SYMMETRIES):
            for b, v in enumerate(ex(TRANSFORMS[name](x))): Q[b][s].append(v)
    ex.close(); where = {int(v): i for i, v in enumerate(bank_idx)}; own = torch.tensor([where.get(int(q), -1) for q in query_idx], device=device)
    unit = lambda parts: F.normalize(torch.from_numpy(np.concatenate(parts).astype(np.float32)).to(device), dim=1)
    A = np.zeros((nb, len(RANKS), len(SYMMETRIES) - 1))
    for b in range(nb):
        U = unit(B[b]); eta = [-np.log(neighbor_distances(unit(Q[b][s]), U, own)) for s in range(len(SYMMETRIES))]
        A[b] = [[auroc(eta[0][:, r], eta[s][:, r]) for s in range(1, len(SYMMETRIES))] for r in range(len(RANKS))]
    return ex.order, ex.shape, A


def readout_block(A):
    """index of the readout block b_1 (from 0) and the position in RANKS at which its mean discriminability is largest"""
    m = np.asarray(A).mean(2); b = int(m.max(1).argmax()); return b, int(m[b].argmax())
