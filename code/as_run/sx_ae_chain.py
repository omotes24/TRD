# sx_ae_chain.py -- PROTOCOL_SX.md, addendum AE: the steps from CFS-kNN to TRD on the test split (test2- sets).  An ablation: nothing is selected, every step is reported.
#   extract: the two hooks of CFS (runs/sx/cfs_l7/s<seed>/<tag>/meta.json) read at sigma_1 = 0.01 with the shared noise image of the seed (the noise of TRD), for the bank of CFS
#            and the test2 sets -> runs/sx/ae/cfs01/s<seed>/<tag>/<name>__z.npy           usage: python code/sx_ae_chain.py extract <gpu> <tag> <seed>
#   eval:    AUROC of every step (mean over the natural OOD sets of each ID data set, mean of three noise seeds) -> runs/sx/ae/chain.json; refuses to run twice.
#            usage: python code/sx_ae_chain.py eval <gpu>
#   Steps (score, high = in-distribution):
#     0 CFS-kNN            stored scores of the test evaluation (runs/sx/cfs_l7: hooks of CFS, lambda = 7 with a noise draw per image, standardised descriptor, mean distance to 10 neighbours)
#     1 + rank weights     the same descriptors; - sum_k w_k log r_(k) over the whole bank, w_k prop. to 1/k (the aggregation of TRD)
#     2 + noise of TRD   as 1 with the descriptors read at sigma_1 = 0.01 and the shared noise image
#     3 + unit norm        as 2 with the concatenated descriptor normalised to unit length instead of standardised per dimension
#     4 + block U          as 3 with the descriptor f of TRD (channel mean and std of the readout block U, unit length): TRD without the unit and without z
#     5 + z                TRD without the unit (f and z, weights d_f and d_z)
#     6 + unit             TRD
import os, sys, json, time, hashlib
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); R = f'{ROOT}/runs'; OUT = f'{R}/sx/ae'; TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; SEEDS = [0, 1, 2]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
what = sys.argv[1]; dev = torch.device(f'cuda:{int(sys.argv[2])}' if torch.cuda.is_available() else 'cpu')
if what == 'extract':
    import dgcore
    from dgcore import NPY, to_t, TF, shared_noise
    from ct_extract_defs import SPEC
    tag, seed = sys.argv[3], int(sys.argv[4]); spec, bankset, bs = SPEC[tag]; bs = min(bs, 250); EPS = 1e-6
    CF = f'{R}/sx/cfs_l7/s{seed}/{tag}'; hooks = json.load(open(f'{CF}/meta.json'))['hooks']; OD = f'{OUT}/cfs01/s{seed}/{tag}'; assert len(hooks) == 2 and not os.path.exists(f'{OD}/meta.json'), 'done already'
    os.makedirs(OD, exist_ok=True); den, net = dgcore.load_model(spec, dev); mods = dict(net.named_modules()); store = {}
    def grab(n):                                                    # the pooling of CFS (code/cfs_extract.py, Eq. 6): [channel mean, channel std] with the biased variance and its floor
        def f(m, i, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[n] = torch.cat([o.mean((2, 3)), torch.sqrt(torch.clamp(o.var((2, 3), unbiased=False), min=EPS))], 1)
        return f
    for n in hooks: mods[n].register_forward_hook(grab(n))
    @torch.no_grad()
    def desc(x):
        store.clear(); den(x + 0.01 * shared_noise(x.shape[1:], seed, 0, 0, dev), 0.01); assert len(store) == 2
        return torch.cat([store[n] for n in hooks], 1).cpu().numpy().astype(np.float32)
    def run(data, idx, pre):
        idx = np.asarray(idx, np.int64); out = []
        for i in range(0, len(idx), bs):
            x = to_t(np.ascontiguousarray(np.stack([data[j] for j in idx[i:i + bs]])), dev); out.append(desc(x if pre in ('none', 'id') else TF[pre][0](x)))
        return np.concatenate(out)
    full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx = np.load(f'{CF}/bank__idx.npy'); zb = run(full, bidx, 'none')
    assert zb.shape == np.load(f'{CF}/bank__z.npy', mmap_mode='r').shape, zb.shape; np.save(f'{OD}/bank__z.npy', zb)
    rows = [r for r in json.load(open(f'{R}/e11/sets_{tag}.json')) if r[0].startswith('test2-')]
    for name, data, idx, pre in rows:
        assert np.array_equal(np.load(f'{CF}/{name}__idx.npy'), np.asarray(idx, np.int64)), name
        np.save(f'{OD}/{name}__z.npy', run(np.load(f'{NPY}/{data}.npy', mmap_mode='r'), idx, pre))
    json.dump(dict(tag=tag, seed=seed, hooks=hooks, sigma=0.01, sets=[r[0] for r in rows], fp16=os.environ.get('DG_FP16', '1'), seconds=time.time() - t0), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_AE_EXTRACT_DONE', tag, seed, len(rows), 'sets', f'{time.time() - t0:.0f}s')
else:
    assert what == 'eval' and not os.path.exists(f'{OUT}/chain.json') and not os.path.exists(f'{OUT}/chain.started'), 'the evaluation of addendum AE ran already'
    from sx_m_trd_score import build_bank, term
    def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
    t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(t_(a), dim=-1); npy = lambda v: v.cpu().numpy().astype(np.float64)
    STEPS = ['0 CFS-kNN', '1 + rank weights', '2 + noise of TRD', '3 + unit norm', '4 + block U', '5 + z', '6 + unit']
    def sets(t):
        names = [r[0] for r in json.load(open(f'{R}/e11/sets_{t}.json')) if r[0].startswith('test2-')]; idn = 'test2-' + IDD[t]; assert idn in names
        return idn, [n for n in names if n != idn and '__' not in n and 'synth' not in n]
    def banks(t, sd):                                               # code/sx_t_eval.py, unchanged
        CA = f'{R}/sx/nt/feat/s{sd}/{t}'; bf = build_bank(un(np.asarray(np.load(f'{CA}/union.npy', mmap_mode='r')[:, [0, 6]], np.float32)), unit=True)
        AP = np.load(f'{CA}/ap/bank.npy')[:, [0, 6]]; mu, sg = AP[:, 0].mean(0), AP[:, 0].std(0) + 1e-6; bz = build_bank(t_((AP - mu) / sg))
        D = json.load(open(f'{R}/sx/n_final/meta_{t}_s{sd}.json'))['d']; assert abs(bf[2] - D['f']) < 1e-3 and abs(bz[2] - D['z']) < 1e-3, (t, sd, bf[2], bz[2], D)
        return CA, bf, bz, mu, sg
    def trd_steps(CA, bf, bz, mu, sg, n):                         # steps 4, 5, 6 of one set from the stored features
        qf = un(np.asarray(np.load(f'{CA}/tv/{n}.npy')[:, 0], np.float32)); qz = t_((np.load(f'{CA}/ap/{n}.npy') - mu) / sg); o = lambda b: torch.zeros_like(b[1])
        af, az = term(qf, bf[0], o(bf), True, 64), term(qz, bz[0], o(bz), False, 64)
        return npy(af), npy(bf[2] * af + bz[2] * az), npy(bf[2] * term(qf, bf[0], bf[1], True, 64) + bz[2] * term(qz, bz[0], bz[1], False, 64))
    for t in TAGS:
        for sd in SEEDS: assert os.path.exists(f'{OUT}/cfs01/s{sd}/{t}/meta.json'), (t, sd)
    # ---- before any AUROC: the code path against the stored terms of the test evaluation (ID set, seed 0; TRD and no unit), as code/sx_t_eval.py
    CHK = {}
    for t in TAGS:
        idn, _ = sets(t); CA, bf, bz, mu, sg = banks(t, 0); _, b5, b6 = trd_steps(CA, bf, bz, mu, sg, idn); Nn = np.load(f'{R}/sx/n_final/terms_{t}_s0.npz')
        ref = lambda k: bf[2] * Nn[f'{k}|f|{idn}'].astype(np.float64) + bz[2] * Nn[f'{k}|z|{idn}'].astype(np.float64)
        CHK[t] = [float(np.abs(b6 - ref('hb|transp')).max()), float(np.abs(b5 - ref('hlu')).max())]; del bf, bz
    log('code path against the stored test2 terms (max abs difference of the score; TRD, no unit):', CHK); assert all(max(v) < 1e-3 for v in CHK.values()), CHK
    open(f'{OUT}/chain.started', 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    P = {s: {} for s in STEPS}; NAT = {}
    for t in TAGS:
        idn, NAT[t] = sets(t); acc = {s: {n: [] for n in NAT[t]} for s in STEPS}
        for sd in SEEDS:
            S = {s: {} for s in STEPS}; C7 = f'{R}/sx/cfs_l7/s{sd}/{t}'; C1 = f'{OUT}/cfs01/s{sd}/{t}'
            for n in [idn] + NAT[t]: S['0 CFS-kNN'][n] = np.load(f'{C7}/{n}__scores.npz')['knn'].astype(np.float64)
            for step, CD in (('1 + rank weights', C7), ('2 + noise of TRD', C1)):               # the descriptors of CFS, standardised as in code/cfs_score.py
                B = torch.from_numpy(np.load(f'{CD}/bank__z.npy')).double().to(dev); m_, s_ = B.mean(0), torch.clamp(B.std(0, unbiased=False), min=1e-6); Bs = ((B - m_) / s_).float()
                zero = torch.zeros(len(B), device=dev, dtype=torch.float64); Bu = F.normalize(B.float(), dim=-1)
                for n in [idn] + NAT[t]:
                    Z = torch.from_numpy(np.load(f'{CD}/{n}__z.npy')).double().to(dev); S[step][n] = npy(term(((Z - m_) / s_).float(), Bs, zero, False, 64))
                    if CD == C1: S['3 + unit norm'][n] = npy(term(F.normalize(Z.float(), dim=-1), Bu, zero, True, 64))
                del B, Bs, Bu
            CA, bf, bz, mu, sg = banks(t, sd)
            for n in [idn] + NAT[t]: S['4 + block U'][n], S['5 + z'][n], S['6 + unit'][n] = trd_steps(CA, bf, bz, mu, sg, n)
            del bf, bz
            if dev.type == 'cuda': torch.cuda.empty_cache()
            for s in STEPS:
                for n in NAT[t]: assert len(S[s][idn]) == len(S['6 + unit'][idn]) and len(S[s][n]) == len(S['6 + unit'][n]), (t, sd, s, n); acc[s][n].append(auc(S[s][idn], S[s][n]))
        for s in STEPS: P[s][t] = {n[len('test2-'):]: float(np.mean(v)) for n, v in acc[s].items()}
        log(t, len(NAT[t]), 'natural sets', ' | '.join(f'{s}: {np.mean(list(P[s][t].values())):.2f}' for s in STEPS), f'{time.time() - t0:.0f}s')
    RES = dict(split='test2', seeds=SEEDS, steps=STEPS, code_path_check=CHK, ids={s: [float(np.mean(list(P[s][t].values()))) for t in TAGS] for s in STEPS}, pairs=P)
    RES['mean'] = {s: float(np.mean(RES['ids'][s])) for s in STEPS}
    s = json.dumps(RES, separators=(',', ':'), ensure_ascii=True); open(f'{OUT}/chain.json', 'w').write(s); log('MD5 chain', hashlib.md5(s.encode()).hexdigest(), len(s))
    for st in STEPS: log(f'{st:20s}', ' '.join(f'{v:6.2f}' for v in RES['ids'][st]), '| mean', f"{RES['mean'][st]:.2f}")
    log('SX_AE_EVAL_DONE', f'{time.time() - t0:.0f}s')
