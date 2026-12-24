"""relative_distance.py -- where images lie in units of the reference distance, and what the reference does (Sections 6.2 and 6.3; Appendix O).

  python analyses/relative_distance.py --model edmc10 --data DIR --ckpt DIR --out runs/reference      one ID dataset (GPU)
  python analyses/relative_distance.py --summary --out runs/reference                                  after all five (CPU)

Per ID dataset (development images, bank of 5,000 training images, noise seed 0):
  own_<key>.npz          for every image and descriptor: the two parts of the score, how far the image itself moves when it is transposed, and
                         the distances at the nearest training image
  transformed_<key>.npz  average relative distance exp(-B_j) of the ID images of val2 as they are and transformed
  bank_size_<key>.json   quartiles of the average relative distance of every set of val2 for banks of 500, 5,000 and all training images
--summary writes the files of results/reference: per_pair.json, per_image.npz, score_parts.npz, transformed_id.npz, bank_size.json."""
import os, json
import numpy as np, torch
from scipy.stats import spearmanr
from common import (CONFIG, KEYS, T, Bank, Setting, arguments, auroc, bank_indices, log, natural, neg_log_dist, save, split_rows)

a = arguments(__doc__, ('--summary', dict(action='store_true')))
PER_IMAGE = ('lown', 'A', 'U', 'AT', 'nn', 'q', 'lr1', 'lrT1', 'lt1')
#   lown  log tau(x) = log |phi(Tx) - phi(x)|, the image's own transposition distance        A, U  weighted means of -log r and of log tau over the bank
#   AT    A with the transposed copies as the bank                                           nn    the ten nearest training images
#   lr1, lt1, lrT1   at the nearest training image x_i: log r, log tau(i), log distance to its transposed copy
#   q     |phi(Tx) - phi(T x_i)| / r at the nearest training image


def per_image(st, bank, copies, lt):
    """every development image, passed as it is and transposed"""
    Z = {}; V = bank.ready(*copies)
    for name, data, idx, pre in st.rows:
        images = st.array(data); q0 = bank.ready(*st.describe(images, idx, pre)); q1 = bank.ready(*st.describe(images, idx, pre, T))
        for j, (g, unit) in enumerate((('f', True), ('z', False))):
            o = {k: [] for k in PER_IMAGE}
            for i in range(0, len(q0[j]), 256):
                x, xt = q0[j][i:i + 256], q1[j][i:i + 256]; l, ix = neg_log_dist(x, bank.U[j], unit).sort(1, descending=True); n1 = ix[:, 0]; lT = neg_log_dist(x, V[j], unit)
                o['lown'].append(0.5 * ((x - xt) ** 2).sum(1).clamp_min(1e-12).log().double()); o['nn'].append(ix[:, :10])
                o['A'].append((l * bank.w[None]).sum(1)); o['U'].append((lt[j][ix] * bank.w[None]).sum(1)); o['AT'].append((lT.sort(1, descending=True).values * bank.w[None]).sum(1))
                o['lr1'].append(-l[:, 0]); o['lrT1'].append(-lT.gather(1, n1[:, None])[:, 0]); o['lt1'].append(lt[j][n1])
                o['q'].append(((xt - V[j][n1]) ** 2).sum(1).clamp_min(1e-12).sqrt() / l[:, 0].neg().exp())
            Z.update({f'{name}|{k}_{g}': torch.cat(v).cpu().numpy() for k, v in o.items()})
        log(st.key, name, len(idx))
    return Z


def average_relative_distance(bank, q, lt):
    A, U = bank.parts(q, {'T': lt}, batch=64); return [np.exp(-(A[j] + U['T'][j])) for j in (0, 1)]


def run(key):
    st = Setting(key, a); up, copies = st.bank_describe(), st.bank_describe(T); bank = Bank(*up, st.dev); lt = bank.log_tau(*copies)
    Z = per_image(st, bank, copies, lt); np.savez(os.path.join(a.out, f'own_{key}.npz'), d=np.array(bank.d), **Z)
    name, data, idx, pre = next(r for r in st.rows if r[0] == st.id2); R = {}                        # the ID images of val2, as they are and transformed
    for o in ('id', 'transp', 'rot180', 'vflip', 'hflip'):
        e = average_relative_distance(bank, bank.ready(*st.describe(st.array(data), idx, o)), lt); R[f'{key}|{o}|f'], R[f'{key}|{o}|z'] = (v.astype(np.float32) for v in e)
    np.savez(os.path.join(a.out, f'transformed_{key}.npz'), **R)
    st.ex.half = True; full = bank_indices(len(st.train)); F0, FT = st.describe(st.train, full), st.describe(st.train, full, 'none', T)   # all training images of the bank
    sets = {r[0]: st.describe(st.array(r[1]), r[2], r[3]) for r in split_rows('val2', key)}; order = np.random.RandomState(20261216).permutation(len(full)); R = {}
    for n in (500, 5000, len(full)):
        i = np.sort(order[:n]); b = Bank(F0[0][i], F0[1][i], st.dev); l = b.log_tau(FT[0][i], FT[1][i])
        R[str(n)] = {s: [np.percentile(e, [50, 25, 75]).tolist() for e in average_relative_distance(b, b.ready(*v), l)] for s, v in sets.items()}
    save(os.path.join(a.out, f'bank_size_{key}.json'), R)


def summary():
    sep = lambda x, y: float((x.mean() - y.mean()) / np.sqrt(x.var() + y.var())); OUT = dict(pairs=[], tag={}); IMG, PARTS = {}, {}
    for key in KEYS:
        Z = np.load(os.path.join(a.out, f'own_{key}.npz')); d1, d2 = Z['d']; rows = split_rows('val1', key), split_rows('val2', key); S = {}; PARTS[f'{key}|d'] = np.array([d1, d2])
        id1, id2 = rows[0][0][0], rows[1][0][0]; ood1, ood2 = ([r[0] for r in v[1:] if natural(r[0])] for v in rows)
        for n in [r[0] for v in rows for r in v]:
            g = lambda k: Z[f'{n}|{k}']; e = lambda k: np.exp(g(k)); both = lambda k: d1 * g(f'{k}_f') + d2 * g(f'{k}_z')
            s = S[n] = dict(t=both('lown'), sr=both('A'), st=both('U'), sT=both('AT'))                      # own transposition distance; distance part, reference part, distance to the copies
            for c in 'fz':
                s.update({f'rho_{c}': np.exp(g(f'lr1_{c}') - g(f'lt1_{c}')), f'mar_{c}': (e(f'lrT1_{c}') - e(f'lr1_{c}')) / e(f'lt1_{c}'), f'q_{c}': g(f'q_{c}'), f'lown_{c}': g(f'lown_{c}'), f'U_{c}': g(f'U_{c}')})
                IMG.update({f'{key}|{n}|r_{c}': e(f'lr1_{c}'), f'{key}|{n}|tau_{c}': e(f'lt1_{c}'), f'{key}|{n}|rT_{c}': e(f'lrT1_{c}'), f'{key}|{n}|own_{c}': e(f'lown_{c}')})
                PARTS.update({f'{key}|{n}|{k}_{c}': g(f'{k}_{c}') for k in ('A', 'U', 'AT')})
            IMG.update({f'{key}|{n}|sr': s['sr'], f'{key}|{n}|st': s['st'], f'{key}|{n}|t': s['t']})
        FORMS = dict(none=lambda s: s['sr'], trd=lambda s: s['sr'] + s['st'], ref_only=lambda s: s['st'], own_only=lambda s: s['t'],
                     **{'dist+own': lambda s: s['sr'] + s['t'], 'llr': lambda s: s['sr'] - s['sT'], 'none+llr': lambda s: 2 * s['sr'] - s['sT']})
        med = lambda k, n: float(np.median(S[n][k])); pool = lambda k, ns: float(np.median(np.concatenate([S[n][k] for n in ns]))); rho = lambda x, y: float(spearmanr(x, y)[0])
        cat = lambda k, i, ns: np.concatenate([S[i][k]] + [S[n][k] for n in ns])
        OUT['tag'][key] = dict(
            forms={k: [float(np.mean([auroc(h(S[i]), h(S[n])) for n in ns])) for i, ns in ((id1, ood1), (id2, ood2))] for k, h in FORMS.items()},
            rho_id={i: dict(t_st=rho(S[i]['t'], S[i]['st']), f=rho(S[i]['lown_f'], S[i]['U_f']), z=rho(S[i]['lown_z'], S[i]['U_z'])) for i in (id1, id2)},
            rho_all=[rho(cat('t', i, ns), cat('st', i, ns)) for i, ns in ((id1, ood1), (id2, ood2))],
            ratio={k: dict(id=med(k, id2), ood=pool(k, ood2), id_v1=med(k, id1), ood_v1=pool(k, ood1)) for k in ('rho_f', 'rho_z', 'mar_f', 'mar_z', 'q_f', 'q_z')},
            half={k: dict(id=float((S[id2][k] < 0.5).mean()), ood=float(np.mean([(S[n][k] < 0.5).mean() for n in ood2]))) for k in ('rho_f', 'rho_z')},
            neg={k: dict(id=float((S[id2][k] < 0).mean()), ood=float(np.mean([(S[n][k] < 0).mean() for n in ood2]))) for k in ('mar_f', 'mar_z')})
        for split, i, ns in (('val1', id1, ood1), ('val2', id2, ood2)):
            for n in ns:
                x, y = S[i], S[n]; sd = np.sqrt(x['sr'].var() + y['sr'].var())
                OUT['pairs'].append(dict(tag=key, split=split, set=n, own=sep(x['t'], y['t']), own_auc=auroc(x['t'], y['t']), ref=float((x['st'].mean() - y['st'].mean()) / sd), ref_self=sep(x['st'], y['st']),
                                         dist=sep(x['sr'], y['sr']), none=auroc(x['sr'], y['sr']), trd=auroc(x['sr'] + x['st'], y['sr'] + y['st']), own_f=sep(x['lown_f'], y['lown_f']),
                                         own_z=sep(x['lown_z'], y['lown_z']), ref_f=sep(x['U_f'], y['U_f']), ref_z=sep(x['U_z'], y['U_z'])))
    save(os.path.join(a.out, 'per_pair.json'), OUT); f32 = lambda D: {k: v.astype(np.float32) for k, v in D.items()}
    np.savez_compressed(os.path.join(a.out, 'per_image.npz'), **f32(IMG)); np.savez_compressed(os.path.join(a.out, 'score_parts.npz'), **f32(PARTS))
    np.savez_compressed(os.path.join(a.out, 'transformed_id.npz'), **{k: v for key in KEYS for k, v in np.load(os.path.join(a.out, f'transformed_{key}.npz')).items()})
    save(os.path.join(a.out, 'bank_size.json'), {key: json.load(open(os.path.join(a.out, f'bank_size_{key}.json'))) for key in KEYS})


if __name__ == '__main__': summary() if a.summary else run(a.model)
