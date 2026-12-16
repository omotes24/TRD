# rv_test_forms.py <gpu> -- runs/rv/PROTOCOL_RV.md, part T (ANALYSIS on the test split test2 from the stored features of the test evaluation, runs/sx/nt/feat; seeds 0-2; nothing is selected):
#   (1) simpler forms of BURST: one descriptor (f at U, or z up to X), the pass stopped at U (f + z up to U), the sum without the factors d_g, one relative distance max_g r_g / tau_g; each with tau and without
#   (2) the size of the bank: nested random subsets of the stored bank (tau, d_g and the standardisation of z recomputed from each subset)
#   Metrics as code/sx_t_eval.py: AUROC per pair = mean over the seeds; mean over the natural OOD sets per ID data set; five-mean.   -> runs/rv/test_forms.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prior_detectors'))   # dgcore.py, ct_extract_defs.py
from sx_m_burst_score import build_bank, term, neg_log_dist
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; OUT = f'{R}/rv/test_forms.json'; assert not os.path.exists(OUT), 'done already'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); t0 = time.time(); log = lambda *s: print(*s, flush=True)
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; SEEDS = [0, 1, 2]; SIZES = [500, 1000, 2000, 5000, 10000, 20000, 50000]
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(t_(a), dim=-1)
FORMS = ['BURST', 'f only', 'z only', 'f + z up to U', 'no d_g', 'max of the two relative distances']
P = {}          # P[(kind, form or N, tau?)][(tag, ood)] = [AUROC per seed]
def put(key, t, o, v): P.setdefault(key, {}).setdefault((t, o), []).append(v)
NAT = {}
for t in TAGS:
    for sd in SEEDS:
        CA = f'{R}/sx/nt/feat/s{sd}/{t}'; MC = json.load(open(f'{CA}/ap/meta.json')); bu, bx = MC['i_upright'], MC['i_exit']
        Ub = np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32); AP = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]].astype(np.float32); Nb = len(Ub)
        sets = sorted(f[len('test2-'):-4] for f in os.listdir(f'{CA}/tv') if f.startswith('test2-')); idn = IDD[t]; nat = [s for s in sets if s != idn and '__' not in s and 'synth' not in s]; NAT[t] = nat
        QF = {s: np.load(f'{CA}/tv/test2-{s}.npy')[:, 0].astype(np.float32) for s in [idn] + nat}; QZ = {s: np.load(f'{CA}/ap/test2-{s}.npy').astype(np.float32) for s in [idn] + nat}
        perm = np.random.RandomState(20261216).permutation(Nb)
        for N in sorted(set(min(n, Nb) for n in SIZES)):
            ix = np.sort(perm[:N]); full = N == Nb; mu, sg = AP[ix, 0].mean(0), AP[ix, 0].std(0) + 1e-6
            bf = build_bank(un(Ub[ix]), True); bz = build_bank(t_((AP[ix] - mu) / sg)); o = lambda b: torch.zeros_like(b[1])
            if full: bzu = build_bank(t_(((AP[ix] - mu) / sg)[..., :bu + 1])); w = 1.0 / torch.arange(1, N + 1, device=dev).double(); w = w / w.sum()
            S = {}
            for s in [idn] + nat:
                qf = un(QF[s]); qz = t_((QZ[s] - mu) / sg); d = {}
                d['ft'] = term(qf, bf[0], bf[1], True, 64); d['f0'] = term(qf, bf[0], o(bf), True, 64); d['zt'] = term(qz, bz[0], bz[1], False, 64); d['z0'] = term(qz, bz[0], o(bz), False, 64)
                r = {('bank', N, 1): bf[2] * d['ft'] + bz[2] * d['zt'], ('bank', N, 0): bf[2] * d['f0'] + bz[2] * d['z0']}
                if full:
                    qzu = qz[:, :bu + 1]; ut = term(qzu, bzu[0], bzu[1], False, 64); u0 = term(qzu, bzu[0], o(bzu), False, 64); jm = {}
                    for tau in (1, 0):
                        ltf = bf[1] if tau else bf[1].median().expand(N); ltz = bz[1] if tau else bz[1].median().expand(N); acc = []
                        for i in range(0, len(qf), 64):
                            a = -(neg_log_dist(qf[i:i + 64], bf[0], True) + ltf[None]); c = -(neg_log_dist(qz[i:i + 64], bz[0], False) + ltz[None]); acc.append(-(torch.maximum(a, c).sort(1).values * w[None]).sum(1))
                        jm[tau] = torch.cat(acc)
                    r.update({('form', 'BURST', 1): r[('bank', N, 1)], ('form', 'BURST', 0): r[('bank', N, 0)], ('form', 'f only', 1): d['ft'], ('form', 'f only', 0): d['f0'], ('form', 'z only', 1): d['zt'], ('form', 'z only', 0): d['z0'],
                              ('form', 'f + z up to U', 1): bf[2] * d['ft'] + bzu[2] * ut, ('form', 'f + z up to U', 0): bf[2] * d['f0'] + bzu[2] * u0, ('form', 'no d_g', 1): d['ft'] + d['zt'], ('form', 'no d_g', 0): d['f0'] + d['z0'],
                              ('form', 'max of the two relative distances', 1): jm[1], ('form', 'max of the two relative distances', 0): jm[0]})
                S[s] = {k: v.cpu().numpy().astype(np.float64) for k, v in r.items()}
            for k in S[idn]:
                for q in nat: put(k, t, q, auc(S[idn][k], S[q][k]))
            del bf, bz; torch.cuda.empty_cache()
        log(t, sd, f'{time.time() - t0:.0f}s')
def summ(key):
    ids = [float(np.mean([np.mean(P[key][(t, q)]) for q in NAT[t]])) if (t, NAT[t][0]) in P[key] else None for t in TAGS]; ok = [v for v in ids if v is not None]
    return dict(ids=ids, mean=float(np.mean(ok)) if len(ok) == len(TAGS) else None)
RES = dict(split='test2', seeds=SEEDS, forms={f: dict(tau=summ(('form', f, 1)), none=summ(('form', f, 0))) for f in FORMS}, bank={})
for N in SIZES:
    # a model whose bank is smaller than N enters with its whole bank
    def at(tau):
        ids = []
        for t in TAGS:
            Ns = sorted(k[1] for k in P if k[0] == 'bank' and k[2] == tau and (t, NAT[t][0]) in P[k]); n = max(m for m in Ns if m <= N); ids.append(float(np.mean([np.mean(P[('bank', n, tau)][(t, q)]) for q in NAT[t]])))
        return dict(ids=ids, mean=float(np.mean(ids)))
    RES['bank'][str(N)] = dict(tau=at(1), none=at(0))
json.dump(RES, open(OUT, 'w'), indent=1)
for f in FORMS: log(f'{f:36s} tau {RES["forms"][f]["tau"]["mean"]:.2f}  none {RES["forms"][f]["none"]["mean"]:.2f}   ids tau', [round(v, 1) for v in RES['forms'][f]['tau']['ids']])
for N in SIZES: log(f'bank {N:6d}: tau {RES["bank"][str(N)]["tau"]["mean"]:.2f}  none {RES["bank"][str(N)]["none"]["mean"]:.2f}')
log('RV_TEST_FORMS_DONE', f'{time.time() - t0:.0f}s')
