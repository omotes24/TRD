"""nearest_transposed.py -- the nearest transposed training image as the reference instead of the image's own copy (Appendix A.4).

  python analyses/nearest_transposed.py --model edmc10 --data DIR --ckpt DIR --out runs/reference   -> nearest_transposed_<key>.json

share: how often the nearest transposed training image is the copy of the nearest training image, for the ID images of val2 ('test') and for the
bank itself ('bank'); between pixels (bank of 5,000; 'pix_full': all training images of the method) and in the two descriptors.
auroc: means without a reference ('none'), with the image's own copy ('own'), and with the nearest transposed bank image ('nearest')."""
import os
import numpy as np, torch
from common import T, Bank, Setting, arguments, bank_indices, log, pair_aurocs, save

a = arguments(__doc__); st = Setting(a.model, a); up, copies = st.bank_describe(), st.bank_describe(T); bank = Bank(*up, st.dev); V = bank.ready(*copies); same = torch.arange(bank.N, device=st.dev)
near = lambda Q, U: torch.cat([torch.cdist(Q[i:i + 256], U).argmin(1) for i in range(0, len(Q), 256)]); share = lambda i, j: float((i == j).float().mean())
pixels = lambda images, idx, m: torch.cat([m(x).flatten(1) for x in st.batches(images, idx, batch=500)]); identity = lambda x: x

_, data, idx, _ = next(r for r in st.rows if r[0] == st.id2); Q = pixels(st.array(data), idx, identity); X, XT = pixels(st.train, st.bank_idx, identity), pixels(st.train, st.bank_idx, T)
R = dict(pix=dict(test=share(near(Q, X), near(Q, XT)), bank=share(near(X, XT), same)))
full = bank_indices(len(st.train)); X, XT = pixels(st.train, full, identity), pixels(st.train, full, T); R['pix_full'] = dict(test=share(near(Q, X), near(Q, XT)), n=len(full)); del X, XT; torch.cuda.empty_cache()
q = bank.ready(*st.describe(st.array(data), idx))
for j, g in ((0, 'f'), (1, 'z')): R[g] = dict(test=share(near(q[j], bank.U[j]), near(q[j], V[j])), bank=share(near(bank.U[j], V[j]), same))
nearest = [torch.cat([torch.cdist(bank.U[j][i:i + 256], V[j]).min(1).values for i in range(0, bank.N, 256)]).clamp_min(1e-6).log().double() for j in (0, 1)]
S = {r[0]: bank.scores(bank.ready(*st.describe(st.array(r[1]), r[2], r[3])), {'own': bank.log_tau(*copies), 'nearest': nearest}) for r in st.rows}
A = {k: {v: r[v] for v in ('val1', 'val2')} for k, r in pair_aurocs(S, st, ['none', 'own', 'nearest']).items()}
save(os.path.join(a.out, f'nearest_transposed_{a.model}.json'), dict(tag=a.model, share=R, auroc=A, N=bank.N)); log(R); log({k: (round(v['val1'], 2), round(v['val2'], 2)) for k, v in A.items()})
