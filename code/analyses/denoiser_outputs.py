"""denoiser_outputs.py -- scores made from the outputs of the denoiser alone, without training images and without descriptors (Appendix M).

  python analyses/denoiser_outputs.py --model edmc10 --data DIR --ckpt DIR --out runs/denoiser_outputs    one ID dataset (GPU) -> outputs_<key>.npz
  python analyses/denoiser_outputs.py --summary --out runs/denoiser_outputs                                after all five (CPU) -> denoiser_outputs.json

Noise levels sigma_k = 0.0125 * 2^k (k = 0..9), one noise image shared by all images (seed 0), complete passes in half precision.  Two inputs per
level: noisy (y = x + sigma eps) and clean (y = x, only sigma is given to the network).  With a = D(y) - y, Delta = T D(T y) - D(y) and e = D(y) - x,
the file of a model holds g[image, level, input, :] = (|a|^2, |Delta|^2, a.Delta, |e|^2, e.Delta).
Scores (larger = more in-distribution), summed over the levels unless one level is named:
  ratio  log(|Delta| / |a|), minus the logarithm of the ratio rho_theta        err  log(|e^T| / |e|), e^T = T D(T y) - x
  lam    log 2 * (|e^T|^2 - |e|^2) / sigma^2, the estimate of log p(x) - log p(Tx)
Development images (val1, val2).  95% intervals of the mean of the five ID datasets: bootstrap of the ID images and of every OOD set (2,000 draws)."""
import os
import numpy as np, torch
from common import KEYS, T, Setting, arguments, auroc, log, natural, save, shared_noise, split_rows

a = arguments(__doc__, ('--summary', dict(action='store_true')), ('--draws', dict(type=int, default=2000))); SIGMAS = [0.0125 * 2 ** k for k in range(10)]; ALL = list(range(10))


@torch.no_grad()
def statistics(st, x):
    eps = shared_noise(x.shape[1:], 0, st.dev); dot = lambda u, v: (u * v).flatten(1).sum(1); G = torch.empty((len(x), len(SIGMAS), 2, 5), device=st.dev)
    for k, s in enumerate(SIGMAS):
        for m, y in enumerate((x + s * eps, x)):
            D = st.den(y, s).float(); d = T(st.den(T(y), s).float()) - D; r = D - y; e = r + s * eps if m == 0 else r; G[:, k, m] = torch.stack([dot(r, r), dot(d, d), dot(r, d), dot(e, e), dot(e, d)], 1)
    return G.cpu().numpy()


def run(key):
    st = Setting(key, a, extractor=False); R = {}
    for name, data, idx, pre in st.rows: R[name] = np.concatenate([statistics(st, x) for x in st.batches(st.array(data), idx, pre)]); log(key, name, len(idx))
    np.savez(os.path.join(a.out, f'outputs_{key}.npz'), **R)


L = lambda v: 0.5 * np.log(np.maximum(v, 1e-30))
ratio = lambda m, ks: lambda g: sum(L(g[:, k, m, 1]) - L(g[:, k, m, 0]) for k in ks)
err = lambda m, ks: lambda g: sum(L(g[:, k, m, 3] + 2 * g[:, k, m, 4] + g[:, k, m, 1]) - L(g[:, k, m, 3]) for k in ks)
lam = lambda ks: lambda g: np.log(2) * sum((2 * g[:, k, 0, 4] + g[:, k, 0, 1]) / SIGMAS[k] ** 2 for k in ks)


def summary():
    G, SET = {}, {}
    for key in KEYS:
        z = np.load(os.path.join(a.out, f'outputs_{key}.npz')); G[key] = {n: z[n].astype(np.float64) for n in z.files}; v1, v2 = ([r[0] for r in split_rows(s, key)] for s in ('val1', 'val2'))
        SET[key] = dict(val1=(v1[0], [n for n in v1[1:] if natural(n)]), val2=(v2[0], [n for n in v2[1:] if natural(n)]))
    FORMS = {}
    for m, name in ((0, 'noisy'), (1, 'clean')):
        FORMS[f'ratio {name} sum'] = ratio(m, ALL); FORMS[f'err {name} sum'] = err(m, ALL); FORMS.update({f'ratio {name} s={SIGMAS[k]:.4g}': ratio(m, [k]) for k in ALL})
    FORMS['lam noisy sum'] = lam(ALL); OUT = dict(sig=SIGMAS, forms={}, boot={}, n={key: {n: len(g) for n, g in G[key].items()} for key in KEYS})
    for form, fn in FORMS.items():
        r = OUT['forms'][form] = {}
        for key in KEYS:
            s = {n: fn(g) for n, g in G[key].items()}; r[key] = {}
            for split, (i, ood) in SET[key].items(): p = {n: auroc(s[i], s[n]) for n in ood}; r[key].update({split: float(np.mean(list(p.values()))), f'{split}_pairs': p})
            r[key]['ud'] = auroc(s[SET[key]['val2'][0]], s[SET[key]['val2'][0] + '__vflip'])
        log(f'{form:22s}', *(f"{split} {np.mean([r[key][split] for key in KEYS]):.2f}" for split in ('val1', 'val2')))
    rng = np.random.RandomState(20261221)
    for form in ('ratio noisy sum', 'ratio clean sum', 'err noisy sum', 'err clean sum', 'lam noisy sum'):
        OUT['boot'][form] = {}
        for split in ('val1', 'val2'):
            D = np.zeros((a.draws, len(KEYS)))
            for j, key in enumerate(KEYS):
                i, ood = SET[key][split]; s0, so = FORMS[form](G[key][i]), [FORMS[form](G[key][n]) for n in ood]
                for b in range(a.draws): x = s0[rng.randint(0, len(s0), len(s0))]; D[b, j] = np.mean([auroc(x, s[rng.randint(0, len(s), len(s))]) for s in so])
            OUT['boot'][form][split] = [float(np.percentile(D.mean(1), q)) for q in (2.5, 97.5)]
        log('interval', form, OUT['boot'][form])
    save(os.path.join(a.out, 'denoiser_outputs.json'), OUT)


if __name__ == '__main__': summary() if a.summary else run(a.model)
