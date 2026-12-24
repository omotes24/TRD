"""cfs_knn_reference.py -- the reference distance inside another detector: CFS-kNN with every neighbor distance divided by the transposition distance
of that neighbor (Table 2; Appendix P, "The Strongest Prior Detector").

  python analyses/cfs_knn_reference.py --model edmc10 --data DIR --ckpt DIR --out runs/reference   -> cfs_knn_<key>.json

CFS-kNN (Rouzoumka et al., 2026): mean and standard deviation of every channel at the hooks selected by its official code (configs/cfs_hooks.json) at
log-SNR 7, standardized with the bank; score = minus the mean distance to the ten nearest bank images.  Development images, bank of 5,000 training
images, a fresh noise draw per image, fp32.  'transp', 'hflip': the distances divided by the distance of the neighbor to its transposed / mirrored copy."""
import os, json
import numpy as np, torch
from common import REPO, TRANSFORMS, Setting, arguments, log, pair_aurocs, save

a = arguments(__doc__); st = Setting(a.model, a, fp16=False, extractor=False); SIGMA, EPS = float(np.exp(-7 / 2)), 1e-6; batch = min(st.batch, 125)
HOOKS = json.load(open(os.path.join(REPO, 'configs', 'cfs_hooks.json')))[a.model]; mods = dict(st.net.named_modules()); out = {}
for n in HOOKS: mods[n].register_forward_hook(lambda m, i, o, n=n: out.__setitem__(n, o[0] if isinstance(o, (tuple, list)) else o))
pool = lambda o: torch.cat([o.float().mean((2, 3)), o.float().var((2, 3), unbiased=False).clamp_min(EPS).sqrt()], 1); g = torch.Generator(device=st.dev); g.manual_seed(20261222)
noise = lambda x: torch.randn(x.shape, generator=g, device=st.dev)


@torch.no_grad()
def features(x, eps): st.den(x + SIGMA * eps, SIGMA); return torch.cat([pool(out[n]) for n in HOOKS], 1).double()


B = {k: [] for k in ('id', 'transp', 'hflip')}
for x in st.batches(st.train, st.bank_idx, batch=batch):
    e = noise(x)                                                                                   # the same draw for the image and its copies
    for k in B: B[k].append(features(TRANSFORMS[k](x), e))
B = {k: torch.cat(v) for k, v in B.items()}; mu, sd = B['id'].mean(0), B['id'].std(0, unbiased=False).clamp_min(EPS); U = {k: ((v - mu) / sd).float() for k, v in B.items()}
tau = {k: (U['id'] - U[k]).norm(dim=1) for k in ('transp', 'hflip')}; S = {}
for name, data, idx, pre in st.rows:
    o = {k: [] for k in ('none', 'transp', 'hflip')}
    for x in st.batches(st.array(data), idx, pre, batch):
        d, i = torch.cdist(((features(x, noise(x)) - mu) / sd).float(), U['id']).topk(10, dim=1, largest=False); o['none'].append(-d.mean(1))
        for k in tau: o[k].append(-(d / tau[k][i]).mean(1))
    S[name] = {k: torch.cat(v).cpu().numpy() for k, v in o.items()}
R = pair_aurocs(S, st, ['none', 'transp', 'hflip']); save(os.path.join(a.out, f'cfs_knn_{a.model}.json'), dict(tag=a.model, hooks=HOOKS, res=R))
log({k: (round(v['val1'], 2), round(v['val2'], 2)) for k, v in R.items()})
