# self_test.py -- runs the whole pipeline without checkpoints or data (CPU, a few seconds): a small random U-Net with the block names of the EDM code and
#   made-up images whose distribution breaks the transposition symmetry (horizontal bands).
#
#   python scripts/self_test.py
#
#   1. The eight symmetries: closed under composition; the transposition is its own inverse.
#   2. The descriptors: one pass that stops at the exit block b_2 gives the same numbers as hooks on a complete pass.
#   3. The score of trd/score.py equals the equations of Section 5.3 written out in NumPy (float64), with and without the reference distance.
#   4. The readout rule and the whole pipeline run on the network; AUROC and FPR95 equal their definitions.
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trd.descriptors import Extractor, SYMMETRIES, TRANSFORMS, shared_noise, to_tensor
from trd.readout import discriminability, readout_block
from trd.score import TRD, auroc, fpr95

rng = np.random.RandomState(0); torch.manual_seed(0); dev = torch.device('cpu')


class Block(torch.nn.Module):
    def __init__(self, c_in, c_out, scale=1.0):
        super().__init__(); self.conv = torch.nn.Conv2d(c_in, c_out, 3, padding=1); self.scale = scale

    def forward(self, x):
        if self.scale == 2: x = torch.nn.functional.interpolate(x, scale_factor=2)
        x = torch.nn.functional.silu(self.conv(x)); return torch.nn.functional.avg_pool2d(x, 2) if self.scale == 0.5 else x


class ToyUNet(torch.nn.Module):
    """16 x 16 -> 8 x 8 -> 16 x 16; no skip connections"""
    def __init__(self, c=12):
        super().__init__()
        self.enc = torch.nn.ModuleDict({'16x16_conv': Block(3, c), '16x16_block0': Block(c, c), '8x8_down': Block(c, c, 0.5), '8x8_block0': Block(c, c)})
        self.dec = torch.nn.ModuleDict({'8x8_in0': Block(c, c), '8x8_block0': Block(c, c), '16x16_up': Block(c, c, 2), '16x16_block0': Block(c, c), '16x16_block1': Block(c, c)})
        self.out = torch.nn.Conv2d(c, 3, 3, padding=1); self.complete = 0

    def forward(self, x):
        for part in (self.enc, self.dec):
            for m in part.values(): x = m(x)
        self.complete += 1; return self.out(x)


def images(n, kind):
    """uint8 images [n, 16, 16, 3]: horizontal bands (ID) or blobs (OOD), with noise"""
    if kind == 'id': a = np.repeat(rng.randn(n, 16, 1, 3), 16, 2)
    else: a = np.repeat(np.repeat(rng.randn(n, 4, 4, 3), 4, 1), 4, 2)
    return np.clip(127.5 + 45 * a + 8 * rng.randn(n, 16, 16, 3), 0, 255).astype(np.uint8)


def check(name, ok): print(f"{'ok  ' if ok else 'FAIL'} {name}"); assert ok, name


# 1
x = torch.randn(1, 3, 6, 6); V = [TRANSFORMS[g](x) for g in SYMMETRIES]; same = lambda a, b: bool(torch.equal(a, b))
check('the eight symmetries are different and closed under composition', all(not same(V[i], V[j]) for i in range(8) for j in range(i)) and all(any(same(TRANSFORMS[g](v), w) for w in V) for g in SYMMETRIES for v in V))
check('transposing twice gives the image back', same(TRANSFORMS['transp'](TRANSFORMS['transp'](x)), x))

# 2
net = ToyUNet().eval().requires_grad_(False); den = lambda y, sigma: y - sigma * net(y)
train, inputs, ood = images(1300, 'id'), images(80, 'id'), images(80, 'ood'); ex = Extractor(den, net, 'dec.8x8_block0', to_tensor(train[:2], dev), seed=0, half=False)
check(f'readout block {ex.readout} -> exit block {ex.exit}', ex.exit == 'dec.16x16_block1' and ex.i_exit == 8)
net.complete = 0; F1q, F2q = ex.run(inputs, np.arange(80), 'none', 40, dev); check('the pass stops at the exit block', net.complete == 0)
ex.enabled = False; y = to_tensor(inputs, dev); y = y + 0.01 * shared_noise(y.shape[1:], 0, dev); a2 = []          # hooks off: a complete pass, block by block
for part in (net.enc, net.dec):
    for name, m in part.items():
        y = m(y); mean = y.mean((2, 3)); a2.append((y - mean[:, :, None, None]).abs().amax((2, 3)).log().mean(1))
        if part is net.dec and name == '8x8_block0': a1 = torch.cat([mean, y.std((2, 3), correction=0)], 1)
check('f_1 and f_2 equal those of a complete pass', np.allclose(F1q, a1, atol=1e-6) and np.allclose(F2q, torch.stack(a2, 1), atol=1e-5))

# 3
G1, G2 = rng.randn(600, 1, 24).repeat(2, 1), rng.randn(600, 1, 9).repeat(2, 1); G1[:, 1] += (0.2 + rng.rand(600, 1)) * rng.randn(600, 24); G2[:, 1] += (0.2 + rng.rand(600, 1)) * rng.randn(600, 9)          # a bank with varied reference distances
q1, q2 = 1.3 * rng.randn(100, 24), 1.3 * rng.randn(100, 9); bank = TRD(G1.astype(np.float32), G2.astype(np.float32), dev)


def written_out(reference):
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); mu, sd = G2[:, 0].mean(0), G2[:, 0].std(0) + 1e-6; s = 0
    for phi, q, d in ((unit(G1), unit(q1), bank.d_1), ((G2 - mu) / sd, (q2 - mu) / sd, bank.d_2)):
        tau = np.linalg.norm(phi[:, 1] - phi[:, 0], axis=1) if reference else np.ones(len(phi)); w = 1 / np.arange(1, len(phi) + 1); w = w / w.sum(); B = []
        for v in q: r = np.linalg.norm(v - phi[:, 0], axis=1); i = np.argsort(r); B.append(-(w * np.log(r[i] / tau[i])).sum())
        s = s + d * np.array(B)
    return s


for reference in (True, False):
    e = np.abs(bank(q1, q2, reference=reference) - written_out(reference)).max(); check(f"score {'with the reference distance' if reference else 'without reference'}: largest difference from the equations {e:.1e}", e < 1e-3)

# 4
ex.enabled = False; order, shape, A = discriminability(den, net, train, np.arange(1100), np.arange(1100, 1300), dev, 50, 0); b, _ = readout_block(A)
check(f'readout rule: {order[b]}, transposition told apart with AUROC {A[b, :, SYMMETRIES.index("transp") - 1].max():.1f}%', len(order) == len(A) == 9)
ex.enabled = True; F1b, F2b = (np.stack(p, 1) for p in zip(ex.run(train, np.arange(600), 'none', 40, dev), ex.run(train, np.arange(600), 'transp', 40, dev))); F1o, F2o = ex.run(ood, np.arange(80), 'none', 40, dev)
bank = TRD(F1b, F2b, dev); S = {k: (bank(F1q, F2q, reference=k), bank(F1o, F2o, reference=k)) for k in (True, False)}; p, q = S[True]
check('AUROC and FPR95 as defined', abs(auroc(p, q) - 100 * np.mean((p[:, None] > q) + 0.5 * (p[:, None] == q))) < 1e-9 and fpr95(p, q) == 100 * np.mean(q >= np.quantile(p, 0.05)))
print(f'the whole pipeline on the made-up images: AUROC {auroc(*S[True]):.1f} (no reference: {auroc(*S[False]):.1f}); the network is random, so the value means nothing')
