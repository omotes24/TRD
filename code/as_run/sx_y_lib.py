# sx_y_lib.py -- PROTOCOL_Y.md: functions shared by the Y parts, copied from code/tc3_depth.py (rule for U), code/sx_u_eval.py (TRD and its parts),
#   code/sx_t_eval.py / code/sx_w_eval.py (AUROC, FPR95, bootstrap).  The rule D of Y2 (rule_D) is the only new function: the rule for U applied to
#   the amplitude profile z = blocks 1..X (standardised with the upright bank, Euclidean) for every candidate exit X.
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
from sx_m_trd_score import build_bank, term, neg_log_dist

ORI = ['id', 'rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']
RS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]; RI = [R - 1 for R in RS]


def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())


def view_positions(nbidx):
    """positions (in the 50k bank array bidx) of the 5,000 held-out images of the rule, as code/tc3_feat.py"""
    perm = np.random.RandomState(0).permutation(nbidx); pos = np.concatenate([perm[:1000], perm[5000:9000]]); assert len(pos) == 5000; return pos


def own_rows(bidx, small, pos, dev):
    where = {int(v): i for i, v in enumerate(bidx[small])}
    return torch.tensor([where.get(int(bidx[p]), -1) for p in pos], device=dev)


def knn_unit(Q, B, own=None):
    """code/tc3_depth.py knn(): cosine on unit rows, own entry excluded, distance sqrt(2 (1 - cos)) to the R-th nearest -> [n, len(RS)]"""
    out = []; k = min(max(RS), len(B) - (1 if own is not None else 0))
    for i in range(0, len(Q), 1024):
        g = Q[i:i + 1024] @ B.T
        if own is not None:
            o = own[i:i + 1024]; m = torch.nonzero(o >= 0).squeeze(1); g[m, o[m]] = -2.0
        out.append(torch.sqrt((2 * (1 - g.topk(k, dim=1).values)).clamp_min(2e-9))[:, RI])
    return torch.cat(out).cpu().numpy().astype(np.float64)


def knn_euc(Q, B, own=None):
    """the same with the Euclidean distance (for the standardised amplitude profile)"""
    out = []; k = min(max(RS), len(B) - (1 if own is not None else 0)); bb = (B * B).sum(1)[None]
    for i in range(0, len(Q), 1024):
        q = Q[i:i + 1024]; d2 = (q * q).sum(1, keepdim=True) + bb - 2 * q @ B.T
        if own is not None:
            o = own[i:i + 1024]; m = torch.nonzero(o >= 0).squeeze(1); d2[m, o[m]] = float('inf')
        out.append(torch.sqrt(d2.topk(k, dim=1, largest=False).values.clamp_min(1e-12))[:, RI])
    return torch.cat(out).cpu().numpy().astype(np.float64)


def unit_t(a, dev): return F.normalize(torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev), dim=1)


def rule_A_block(bank_f, views_f, own, dev):
    """discriminability of the 7 non-identity symmetries for one block: bank_f [N, 2C] upright, views_f [5000, 8, 2C] -> A_bRg [len(RS), 7]"""
    Bm = unit_t(bank_f, dev); L = [-np.log(knn_unit(unit_t(views_f[:, v], dev), Bm, own)) for v in range(8)]
    return np.array([[auc(L[0][:, r], L[g][:, r]) for g in range(1, 8)] for r in range(len(RS))])


def rule_D(bank_z, views_z, own, U, dev):
    """rule D (Y2): bank_z [N, NB] upright amplitudes, views_z [5000, 8, NB]; for X = U .. NB-1 (0-based, z = blocks 0..X), D_XRg [len(RS), 7]
    in the space of the profile standardised with the upright bank (mean, std + 1e-6), Euclidean, own entry excluded."""
    bank_z = np.asarray(bank_z, np.float32); views_z = np.asarray(views_z, np.float32); mu, sd = bank_z.mean(0), bank_z.std(0) + 1e-6
    out = {}
    for X in range(U, bank_z.shape[1]):
        t = lambda a: torch.from_numpy(np.ascontiguousarray((a[..., :X + 1] - mu[:X + 1]) / sd[:X + 1], np.float32)).to(dev)
        Bm = t(bank_z); L = [-np.log(knn_euc(t(views_z[:, v]), Bm, own)) for v in range(8)]
        out[X] = np.array([[auc(L[0][:, r], L[g][:, r]) for g in range(1, 8)] for r in range(len(RS))])
    return out


def pick(scores):
    """argmax with the smallest index on a tie"""
    best = max(scores.values()); return min(k for k, v in scores.items() if v == best)


def banks(Fb, Zb, dev):
    """Fb [N, 2, 2C] (0 upright, 1 transposed), Zb [N, 2, X] -> (bank_f, bank_z, mu, sd), as code/sx_u_eval.py"""
    Zb = np.asarray(Zb, np.float32); mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
    bf = build_bank(F.normalize(torch.from_numpy(np.asarray(Fb, np.float32)).to(dev), dim=-1), unit=True); bz = build_bank(torch.from_numpy((Zb - mu) / sd).to(dev))
    return bf, bz, mu, sd


@torch.no_grad()
def parts(Q, bank, bs=256):
    """R = sum_k w_k (-log r(x, i_k)), T = sum_k w_k log tau(i_k), nearest first (code/sx_u_eval.py)"""
    Ub, lt, d, unit = bank; N = len(Ub); w = 1.0 / torch.arange(1, N + 1, device=Ub.device).double(); w = w / w.sum(); R, T = [], []
    for i in range(0, len(Q), bs):
        l, ix = neg_log_dist(Q[i:i + bs], Ub, unit).sort(1, descending=True); R.append((l * w[None]).sum(1)); T.append((lt[ix] * w[None]).sum(1))
    return torch.cat(R), torch.cat(T)


def score_all(Fq, Zq, bf, bz, mu, sd, dev, check=False):
    """TRD and its parts for raw descriptors (f [n, 2C], z [n, X]); check: the reference term() on the first 512 rows (code/sx_u_eval.py)"""
    qf = F.normalize(torch.from_numpy(np.asarray(Fq, np.float32)).to(dev), dim=-1); qz = torch.from_numpy((np.asarray(Zq, np.float32) - mu) / sd).to(dev)
    Rf, Tf = parts(qf, bf); Rz, Tz = parts(qz, bz); df, dz = bf[2], bz[2]
    if check:
        ref = (df * term(qf[:512], bf[0], bf[1], bf[3]) + dz * term(qz[:512], bz[0], bz[1], bz[3])).cpu().numpy(); mine = (df * (Rf + Tf) + dz * (Rz + Tz))[:512].cpu().numpy()
        assert np.abs(ref - mine).max() < 1e-6 * max(1.0, np.abs(ref).max()), np.abs(ref - mine).max()
    c = lambda t: t.cpu().numpy()
    return dict(trd=c(df * (Rf + Tf) + dz * (Rz + Tz)), nounit=c(df * Rf + dz * Rz), unit=c(df * Tf + dz * Tz), fonly=c(df * (Rf + Tf)), zonly=c(dz * (Rz + Tz)))


def tau_median(Fb, Zb):
    Zs = np.asarray(Zb, np.float32); sd = Zs[:, 0].std(0) + 1e-6; fn = F.normalize(torch.from_numpy(np.asarray(Fb, np.float32)), dim=-1)
    return dict(f=float((fn[:, 0] - fn[:, 1]).norm(dim=1).median()), z=float(np.median(np.linalg.norm((Zs[:, 0] - Zs[:, 1]) / sd, axis=1))))


def boot_mean_diff(SC, seeds, idn, sets, a='trd', b='nounit', draws=2000, rs=0):
    """paired bootstrap (ID and every set resampled, the same draws for both rows, seed mean) of mean_sets AUROC(a) - AUROC(b) -> 95% interval, draws"""
    rng = np.random.RandomState(rs); nid = len(SC[seeds[0]][idn][a]); D = []
    for _ in range(draws):
        I = rng.randint(0, nid, nid); J = {n: rng.randint(0, len(SC[seeds[0]][n][a]), len(SC[seeds[0]][n][a])) for n in sets}
        D.append(np.mean([np.mean([auc(SC[s][idn][a][I], SC[s][n][a][J[n]]) - auc(SC[s][idn][b][I], SC[s][n][b][J[n]]) for s in seeds]) for n in sets]))
    return [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))], np.asarray(D)


def reading(ci): return 'helps' if ci[0] > 0 else ('hurts' if ci[1] < 0 else 'no effect')


def placements(x, y):
    """DeLong structural components: V10_i = P(y < x_i) (+ ties / 2), V01_j = P(x > y_j) (+ ties / 2)"""
    ys = np.sort(y); xs = np.sort(x)
    v10 = (np.searchsorted(ys, x, 'left') + np.searchsorted(ys, x, 'right')) / (2 * len(y)); v01 = 1 - (np.searchsorted(xs, y, 'left') + np.searchsorted(xs, y, 'right')) / (2 * len(x))
    return v10, v01


def delong_paired(P):
    """P = {seed: (x_a, y_a, x_b, y_b)}: ID / OOD scores of two rows a, b on the same images.  AUROC(a) - AUROC(b) of the seed-averaged placements and its
    95% interval (DeLong, paired)."""
    V10 = {r: [] for r in 'ab'}; V01 = {r: [] for r in 'ab'}
    for s, (xa, ya, xb, yb) in P.items():
        for r, (x, y) in (('a', (xa, ya)), ('b', (xb, yb))):
            v10, v01 = placements(np.asarray(x, np.float64), np.asarray(y, np.float64)); V10[r].append(v10); V01[r].append(v01)
    p10 = {r: np.mean(V10[r], 0) for r in 'ab'}; p01 = {r: np.mean(V01[r], 0) for r in 'ab'}; n, m = len(p10['a']), len(p01['a'])
    dif = 100 * (p10['a'].mean() - p10['b'].mean()); se = 100 * np.sqrt(np.var(p10['a'] - p10['b'], ddof=1) / n + np.var(p01['a'] - p01['b'], ddof=1) / m)
    return float(dif), [float(dif - 1.96 * se), float(dif + 1.96 * se)]
