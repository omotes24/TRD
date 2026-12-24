"""orientation.py -- the geometry of orientation in the space of the descriptor f_1 (Appendix N).

  python analyses/orientation.py --model edmc10 --data DIR --ckpt DIR --out runs/orientation     one ID dataset, trained and permuted weights (GPU)
  python analyses/orientation.py --summary --out runs/orientation                                 after all five (CPU) -> orientation.json, orientation_images.npz

phi = f_1 at unit length; e, o = (phi(x) +- phi(Tx)) / 2; axis u = mean of phi(Tx) - mean of phi(x) over the bank (5,000 training images).
  O = <o, u> / |u|^2,  C = <e - mean of e, u> / |u|^2,  pi = <phi(x) - mean of phi, u> / |u|^2 = 1/2 + O + C,  tau = 2 |o|
  Lambda = log 2 * sum_k (|e^T_k|^2 - |e_k|^2) / sigma_k^2,  sigma_k = 0.0125 * 2^k (k = 0..9): estimate of log p(x) - log p(Tx) with the trained denoiser
The descriptors are averaged over noise seeds 1 and 2 (each with its own axis); Lambda uses noise seeds 3 and 4 (ID test images: the mean of both).
Images: the test split ('test2'), a second disjoint draw from the same datasets ('testc', splits/second_test), and 5,000 training images outside
the bank in the eight orientations ('bank2'; Lambda with noise seed 3).  'rshuf': the denoiser with permuted weights (fp32), Lambda of the trained one."""
import os, json
import numpy as np, torch
from scipy.stats import spearmanr
from common import KEYS, SYMMETRIES, T, TRANSFORMS, Setting, arguments, auroc, log, natural, save, shared_noise, split_rows

a = arguments(__doc__, ('--summary', dict(action='store_true'))); SIGMAS = [0.0125 * 2 ** k for k in range(10)]; SPLITS = {'test2': 'test', 'testc': 'second_test'}
unit = lambda v: v.astype(np.float64) / np.linalg.norm(v.astype(np.float64), axis=-1, keepdims=True); rho = lambda x, y: float(spearmanr(x, y)[0])


@torch.no_grad()
def log_ratio(st, images, idx, seed):
    """Lambda for every image, from two complete passes at each of the ten noise levels"""
    st.ex.enabled = False; out = []
    for x in st.batches(images, idx):
        eps = shared_noise(x.shape[1:], seed, st.dev); s = 0
        for k in SIGMAS:
            y = x + k * eps; D = st.den(y, k).float(); d = T(st.den(T(y), k).float()) - D
            s = s + (2 * ((D - x) * d).flatten(1).sum(1).double() + (d * d).flatten(1).sum(1).double()) / k ** 2
        out.append(np.log(2) * s)
    st.ex.enabled = True; return torch.cat(out).cpu().numpy()


def coordinates(p, pt, axis):
    m, u, me = axis; uu = u @ u; e, o = (p + pt) / 2, (p - pt) / 2; return dict(O=(o @ u) / uu, C=((e - me) @ u) / uu, tau=2 * np.linalg.norm(o, axis=1), pi=((p - m) @ u) / uu)


def network(key, permute):
    """O, C, tau, pi of every set (mean over the two noise seeds) and the positions of the transformed training images, for one network"""
    st = Setting(key, a, fp16=not permute, permute=permute); outside = np.setdiff1d(np.arange(len(st.train)), st.bank_idx); outside = np.sort(np.random.RandomState(20261219).choice(outside, 5000, replace=False))
    P, B2, chk = {}, [], []; L = {}
    for seed in (1, 2):
        st.ex.seed = seed; f1 = lambda images, idx, pre='none', then=None: unit(st.describe(images, idx, pre, then)[0]); b, bt = f1(st.train, st.bank_idx), f1(st.train, st.bank_idx, 'none', T)
        axis = b.mean(0), bt.mean(0) - b.mean(0), ((b + bt) / 2).mean(0); own = {o: f1(st.train, outside, o) for o in SYMMETRIES}
        B2.append(dict(O=coordinates(own['id'], own['transp'], axis)['O'], pos={o: float(coordinates(v, v, axis)['pi'].mean()) for o, v in own.items()}))
        for split, folder in SPLITS.items():
            for name, data, idx, pre in split_rows(folder, key):
                if (split, name) not in P: P[split, name] = []
                q = coordinates(f1(st.array(data), idx, pre), f1(st.array(data), idx, pre, T), axis); P[split, name].append(q); chk.append(abs(float(q['pi'].mean() - 0.5 - q['O'].mean() - q['C'].mean())))
        log(key, 'permuted' if permute else 'trained', 'noise seed', seed)
    if not permute:
        for split, folder in SPLITS.items(): _, data, idx, _ = split_rows(folder, key)[0]; L[split] = [log_ratio(st, st.array(data), idx, s) for s in (3, 4)]
        L['bank2'] = log_ratio(st, st.train, outside, 3); log(key, 'Lambda')
    return {k: {c: (v[0][c] + v[1][c]) / 2 for c in v[0]} for k, v in P.items()}, dict(O=(B2[0]['O'] + B2[1]['O']) / 2, pos={o: (B2[0]['pos'][o] + B2[1]['pos'][o]) / 2 for o in SYMMETRIES}), L, max(chk)


def run(key):
    NET = {'trained': network(key, False), 'rshuf': network(key, True)}; L = NET['trained'][2]; R, IMG = {}, {}
    for split, folder in SPLITS.items():
        names = [r[0] for r in split_rows(folder, key)]; i = names[0]; ood = [n for n in names[1:] if natural(n)]; lam = (L[split][0] + L[split][1]) / 2; r = R[split] = dict(nat=ood, lam_agree=rho(*L[split])); IMG[f'{split}_{key}_lam'] = lam
        for v, (P, _, _, chk) in NET.items():
            I = P[split, i]; IMG[f'{split}_{key}_{v}_O'] = I['O']
            r[v] = dict(rho_O_L=rho(I['O'], lam), rho_C_L=rho(I['C'], lam), rho_tau_L=rho(I['tau'], lam), rho_pi_L=rho(I['pi'], lam), chk=chk,
                        sets={n: dict(O=float(P[split, n]['O'].mean()), C=float(P[split, n]['C'].mean()), pi=float(P[split, n]['pi'].mean()), tau_med=float(np.median(P[split, n]['tau'])),
                                      auc_tau=auroc(I['tau'], P[split, n]['tau']) if n in ood else None) for n in names})
            r[v]['med_absO_nat'] = float(np.median([abs(r[v]['sets'][n]['O']) for n in ood]))
    R['bank2'] = {v: dict(rho_O_L=rho(b['O'], L['bank2']), pos=b['pos']) for v, (_, b, _, _) in NET.items()}
    save(os.path.join(a.out, f'orientation_{key}.json'), R); np.savez(os.path.join(a.out, f'orientation_{key}.npz'), **IMG)
    log({s: (round(R[s]['trained']['rho_O_L'], 3), round(R[s]['rshuf']['rho_O_L'], 3)) for s in SPLITS})


def summary():
    J = {key: json.load(open(os.path.join(a.out, f'orientation_{key}.json'))) for key in KEYS}
    save(os.path.join(a.out, 'orientation.json'), dict(splits={s: dict(per_tag={key: J[key][s] for key in KEYS}) for s in SPLITS}, bank2=dict(per_tag={key: J[key]['bank2'] for key in KEYS})))
    np.savez(os.path.join(a.out, 'orientation_images.npz'), **{k: v for key in KEYS for k, v in np.load(os.path.join(a.out, f'orientation_{key}.npz')).items()})


if __name__ == '__main__': summary() if a.summary else run(a.model)
