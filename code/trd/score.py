# score.py -- the TRD score (Section 5.3): the distance to every training image, relative to that image's reference distance.
#
#   s(x) = d_1 * B_1(x) + d_2 * B_2(x),     B_j(x) = sum_{k=1..N} w_k * log( tau_j(i_k) / r_j(x, i_k) ),     w_k = (1/k) / (1 + 1/2 + ... + 1/N)
#
#   r_j(x, i)   distance between the descriptor f_j of the input x and that of the training image x_i of the bank
#   i_1, i_2..  the N training images of the bank sorted by that distance (nearest first)
#   tau_j(i)    reference distance of x_i, its transposition distance: |f_j(x_i) - f_j(T x_i)|, T = rows and columns swapped
#   d_j         intrinsic dimension of the descriptor f_j, estimated from the bank
#   f_1 is compared as a vector of unit length (chord distance); f_2 is standardized per block with the upright bank rows (Euclidean distance).
#   Higher = more in-distribution.  Nothing is trained; the bank holds the N upright descriptors and the N numbers log tau_j(i).
import numpy as np
import torch
import torch.nn.functional as F


def neg_log_dist(q, R, normalized=False):
    """-log of the Euclidean distance of every row of q [n, D] to every row of R [N, D] -> [n, N] (normalized: rows of unit length,
    |a - b|^2 = 2 - 2 a.b); squared distances are bounded below by 1e-12."""
    d2 = 2 - 2 * q @ R.T if normalized else (q * q).sum(1, keepdim=True) + (R * R).sum(1)[None] - 2 * q @ R.T
    return -0.5 * torch.log(d2.clamp_min(1e-12)).double()


def build_bank(G, normalized=False):
    """G: [N, 2, D] descriptors of the bank (index 0 upright, index 1 transposed).  Returns (R [N, D], log tau [N], d, normalized).
    d: for 5,000 bank rows (seed 0), each excluded from its own neighbors, the mean of -log r_(k) at k = 1, 2, 5, 10, 20 is fitted by a line
    against log k; d is the negative reciprocal of its slope."""
    G = torch.as_tensor(G).float(); R = G[:, 0].contiguous(); N = len(R)
    log_tau = 0.5 * ((G[:, 0] - G[:, 1]) ** 2).sum(-1).clamp_min(1e-12).log().double()
    ranks = [1, 2, 5, 10, 20]; qi = np.sort(np.random.RandomState(0).choice(N, min(5000, N), replace=False)); rows = []
    for i in range(0, len(qi), 256):
        j = torch.as_tensor(qi[i:i + 256], device=R.device); l = neg_log_dist(R[j], R, normalized); l[torch.arange(len(j), device=R.device), j] = -float('inf')
        rows.append(l.topk(max(ranks), dim=1).values[:, [r - 1 for r in ranks]])
    d = float(-1 / np.polyfit(np.log(ranks), torch.cat(rows).mean(0).cpu().numpy(), 1)[0])
    return R, log_tau, d, normalized


def term(Q, R, log_tau, normalized=False, bs=64):
    """B_j(x) = sum_k w_k log(tau(i_k) / r(x, i_k)) for every row of Q [n, D] -> [n]"""
    Q = torch.as_tensor(Q).float().to(R.device); N = len(R); w = 1.0 / torch.arange(1, N + 1, device=R.device).double(); w = w / w.sum(); out = []
    for i in range(0, len(Q), bs):
        l, ix = neg_log_dist(Q[i:i + bs], R, normalized).sort(1, descending=True)                # nearest first
        out.append(((l + log_tau[ix]) * w[None]).sum(1))
    return torch.cat(out)


class TRD:
    """bank = TRD(F1b, F2b, device): F1b [N, 2, 2C] f_1 of the bank (upright, transposed), F2b [N, 2, b_2] f_2 of the bank (upright, transposed).
    bank(F1q, F2q) -> the score of every query [n];  bank(F1q, F2q, reference=False) -> the no-reference score (tau removed)."""
    def __init__(self, F1b, F2b, device='cuda'):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(device)
        F2b = np.asarray(F2b, np.float32); self.mu, self.sd = F2b[:, 0].mean(0), F2b[:, 0].std(0) + 1e-6; self.t = t
        self.bank1 = build_bank(F.normalize(t(F1b), dim=-1), normalized=True)
        self.bank2 = build_bank(t((F2b - self.mu) / self.sd))
        self.d_1, self.d_2 = self.bank1[2], self.bank2[2]

    def __call__(self, F1q, F2q, reference=True):
        q1 = F.normalize(self.t(F1q), dim=-1); q2 = self.t((np.asarray(F2q, np.float32) - self.mu) / self.sd)
        l1, l2 = (self.bank1[1], self.bank2[1]) if reference else (torch.zeros_like(self.bank1[1]), torch.zeros_like(self.bank2[1]))
        s = self.d_1 * term(q1, self.bank1[0], l1, True) + self.d_2 * term(q2, self.bank2[0], l2, False)
        return s.cpu().numpy().astype(np.float64)


def auroc(s_id, s_ood):
    """AUROC (%) with the ID images as positives (higher score = more in-distribution); ties count one half."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([s_id, s_ood])); n, m = len(s_id), len(s_ood)
    return 100 * float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def fpr95(s_id, s_ood):
    """FPR (%) of the OOD images at the threshold that keeps 95% of the ID images."""
    return 100 * float((np.asarray(s_ood) >= np.quantile(s_id, 0.05)).mean())
