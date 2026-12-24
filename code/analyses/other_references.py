"""other_references.py -- reference distances made by other transformations of the training images (Table 1; Appendix O, "References Made by Other Maps").

  python analyses/other_references.py --model edmc10 --data DIR --ckpt DIR --out runs/reference   -> maps_<key>.json

Maps: the seven symmetries of the square other than the identity ('st_<name>'), and orthogonal maps of the pixel values that are not symmetries of
the square: quad (the four quadrants exchanged across the diagonals), patch (4 x 4 patches shuffled, the same way for every image), pix (pixels
shuffled, the same way for every image), inv (brightness inverted), chan (color channels exchanged; color images only).
Development images, bank of 5,000 training images, noise seed 0.  For every map: AUROC of each pair with the reference distance made by it, the
median average relative distance of every set, and its discriminability in the sense of the readout rule (readout block, nearest neighbor)."""
import os
import numpy as np, torch
from common import SYMMETRIES, TRANSFORMS, Bank, Setting, arguments, auroc, log, neg_log_dist, pair_aurocs, save
from trd.descriptors import rule_bank_indices

a = arguments(__doc__); st = Setting(a.model, a); _, C, H, W = st.tensor(st.train, [0]).shape
patches = torch.randperm(16, generator=torch.Generator().manual_seed(0)).tolist(); pixels = torch.randperm(H * W, generator=torch.Generator().manual_seed(0)).to(st.dev)


def patch(x):
    p, q = H // 4, W // 4; y = x.clone()
    for i, j in enumerate(patches): y[:, :, (i // 4) * p:(i // 4 + 1) * p, (i % 4) * q:(i % 4 + 1) * q] = x[:, :, (j // 4) * p:(j // 4 + 1) * p, (j % 4) * q:(j % 4 + 1) * q]
    return y


MAPS = {'transp': TRANSFORMS['transp'], 'inv': lambda x: -x, 'quad': lambda x: x.roll((H // 2, W // 2), (2, 3)), 'patch': patch, 'pix': lambda x: x.flatten(2)[:, :, pixels].reshape(x.shape)}
if C == 3: MAPS['chan'] = lambda x: x[:, [1, 2, 0]]
MAPS.update({f'st_{s}': TRANSFORMS[s] for s in SYMMETRIES[1:]})

bank = Bank(*st.bank_describe(), st.dev); copies = {k: st.bank_describe(m) for k, m in MAPS.items()}; LT = {k: bank.log_tau(*v) for k, v in copies.items()}; log(a.model, 'bank', len(MAPS), 'maps')
S, rel = {}, {}
for name, data, idx, pre in st.rows:
    A, U = bank.parts(bank.ready(*st.describe(st.array(data), idx, pre)), LT); base = bank.d[0] * A[0] + bank.d[1] * A[1]
    S[name] = {'none': base, **{k: base + bank.d[0] * u[0] + bank.d[1] * u[1] for k, u in U.items()}}; rel[name] = {k: float(np.median(np.exp(-(A[0] + u[0])))) for k, u in U.items()}
R = pair_aurocs(S, st, ['none'] + list(MAPS))

# discriminability at the readout block, as in the readout rule with R = 1: 10,000 upright training images, the image itself excluded
rows = rule_bank_indices(len(st.train)); B = bank.ready(*st.describe(st.train, rows))[0]; where = {int(v): i for i, v in enumerate(rows)}; own = torch.tensor([where.get(int(i), -1) for i in st.bank_idx], device=st.dev)


def nearest(Q):
    out = []
    for i in range(0, len(Q), 1024): g = Q[i:i + 1024] @ B.T; o = own[i:i + 1024]; m = torch.nonzero(o >= 0).squeeze(1); g[m, o[m]] = -2.0; out.append(-0.5 * (2 * (1 - g.max(1).values)).clamp_min(2e-9).log())
    return torch.cat(out).cpu().numpy()


e0 = nearest(bank.U[0]); disc = {k: auroc(e0, nearest(bank.ready(*v)[0])) for k, v in copies.items()}
save(os.path.join(a.out, f'maps_{a.model}.json'), dict(tag=a.model, N=bank.N, res=R, disc=disc, rel=rel, patches=patches))
log(' '.join(f"{k} {v['val1']:.2f}|{v['val2']:.2f}" for k, v in R.items())); log('discriminability', {k: round(v, 1) for k, v in disc.items()})
