# sx_w_eval.py -- PROTOCOL_W.md: the ONE evaluation of U-ViT-S/2 on the CIFAR-10 rows of the split testd (it refuses to run twice).
#   TRD = code/sx_m_trd_score.py (build_bank, term) with the 50,000-image bank (upright and transposed views); no unit = the same with tau removed
#   (as code/sx_t_eval.py).  Exits: V1 z = blocks 1..13, V2 z = blocks 1..U+1 (stopped at U).  Seeds 0-2.  Per pair AUROC and FPR95 (seed mean);
#   natural = the nine data sets; upside-down, mirrored, uniform noise, constant images; paired bootstrap (2,000 draws, ID and every set resampled,
#   same draws for both rows) of TRD - no unit on the natural mean.  EDM (runs/sx/t/testd.json, the same images) printed alongside.
#   usage: python code/sx_w_eval.py <gpu>   -> runs/sx/w/eval.json
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_m_trd_score import build_bank, term
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); W = f'{ROOT}/runs/sx/w'; OUT = f'{W}/eval.json'; assert not os.path.exists(OUT), 'the evaluation has been run already'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); t0 = time.time(); log = lambda *s: print(*s, flush=True)
SEEDS = [0, 1, 2]; NBOOT = 2000; NB = 13; U = json.load(open(f'{W}/rule.json'))['U']; EXITS = {'V1': NB, 'V2': U + 1}
ROWS = json.load(open(f'{ROOT}/runs/sx/t/sets_edmc10.json')); NAMES = [r[0] for r in ROWS]; IDN = 'testd-cifar10_test'; PAIRS = [n for n in NAMES if n != IDN]
NAT = [n for n in PAIRS if '__' not in n and 'synth' not in n]; assert len(NAT) == 9 and len(PAIRS) == 13
auc = lambda x, y: 100 * float((rankdata(np.concatenate([x, y]))[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
fpr95 = lambda x, y: 100 * float((y >= np.quantile(x, 0.05)).mean())
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev); un = lambda a: F.normalize(t_(a), dim=-1)
ld = lambda s, n: (np.load(f'{W}/feat/s{s}/{n}_f.npy'), np.load(f'{W}/feat/s{s}/{n}_z.npy'))


def score(s, nz):
    (Fi, Zi), (Ft, Zt) = ld(s, 'bank-id'), ld(s, 'bank-transp'); assert len(Fi) == len(Ft) == 50000
    Zb = np.stack([Zi, Zt], 1)[..., :nz].astype(np.float32); mu, sg = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
    bf = build_bank(un(np.stack([Fi, Ft], 1)), unit=True); bz = build_bank(t_((Zb - mu) / sg)); o = lambda b: torch.zeros_like(b[1]); SC = {}
    for n in NAMES:
        f, z = ld(s, n); qf = un(f); qz = t_((z[:, :nz] - mu) / sg)
        SC[n] = dict(trd=(bf[2] * term(qf, bf[0], bf[1], True, 64) + bz[2] * term(qz, bz[0], bz[1], False, 64)).cpu().numpy().astype(np.float64),
                     nounit=(bf[2] * term(qf, bf[0], o(bf), True, 64) + bz[2] * term(qz, bz[0], o(bz), False, 64)).cpu().numpy().astype(np.float64))
    fn = F.normalize(t_(np.stack([Fi, Ft], 1)), dim=-1); tau = dict(f=float((fn[:, 0] - fn[:, 1]).norm(dim=1).median()),
                                                                  z=float(np.median(np.linalg.norm((Zb[:, 0] - Zb[:, 1]) / sg, axis=1))))
    return SC, [bf[2], bz[2]], tau


RES = dict(U=U, exits=EXITS, natural=NAT)
for vn, nz in EXITS.items():
    SC, DG, TAU = {}, {}, {}
    for s in SEEDS: SC[s], DG[s], TAU[s] = score(s, nz); log(vn, 'seed', s, 'd_f', round(DG[s][0], 2), 'd_z', round(DG[s][1], 2), 'tau', TAU[s], f'{time.time() - t0:.0f}s')
    R = {}
    for r in ('trd', 'nounit'):
        P = {n: float(np.mean([auc(SC[s][IDN][r], SC[s][n][r]) for s in SEEDS])) for n in PAIRS}
        FP = {n: float(np.mean([fpr95(SC[s][IDN][r], SC[s][n][r]) for s in SEEDS])) for n in PAIRS}
        R[r] = dict(pairs=P, natural=float(np.mean([P[n] for n in NAT])), natural_fpr95=float(np.mean([FP[n] for n in NAT])),
                    vflip=P['testd-cifar10_test__vflip'], hflip=P['testd-cifar10_test__hflip'], noise=P['testd-synth_noise'], const=P['testd-synth_const'],
                    seeds=[float(np.mean([auc(SC[s][IDN][r], SC[s][n][r]) for n in NAT])) for s in SEEDS])
    rng = np.random.RandomState(0); D = []; nid = len(SC[0][IDN]['trd'])
    for b in range(NBOOT):
        I = rng.randint(0, nid, nid); J = {n: rng.randint(0, len(SC[0][n]['trd']), len(SC[0][n]['trd'])) for n in NAT}
        D.append(np.mean([np.mean([auc(SC[s][IDN]['trd'][I], SC[s][n]['trd'][J[n]]) - auc(SC[s][IDN]['nounit'][I], SC[s][n]['nounit'][J[n]]) for s in SEEDS]) for n in NAT]))
        if b % 500 == 0: log('   bootstrap', vn, b, f'{time.time() - t0:.0f}s')
    ci = [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]; rd = 'helps' if ci[0] > 0 else ('hurts' if ci[1] < 0 else 'no effect')
    RES[vn] = dict(R=R, diff=R['trd']['natural'] - R['nounit']['natural'], ci=ci, reading=rd, d_g=DG, tau_median=TAU, n_blocks_z=nz)
    log(f'\n== U-ViT-S/2 {vn} (z blocks 1..{nz}), CIFAR-10 testd, seeds {SEEDS}')
    for r in ('trd', 'nounit'):
        q = R[r]; log(f'  {r:7s} natural {q["natural"]:.2f} (FPR95 {q["natural_fpr95"]:.1f})  upside-down {q["vflip"]:.2f}  mirrored {q["hflip"]:.2f}  noise {q["noise"]:.2f}  const {q["const"]:.2f}  ' +
                      ' '.join(f'{n[6:]} {q["pairs"][n]:.1f}' for n in NAT))
    log(f'  TRD - no unit (natural): {RES[vn]["diff"]:+.2f}  95% [{ci[0]:+.2f}, {ci[1]:+.2f}]  -> {rd}')
T = json.load(open(f'{ROOT}/runs/sx/t/testd.json')); E = dict(trd=T['TRD']['ids'][0], nounit=T['rows']['no unit']['ids'][0], diff_ci=T['rows']['no unit']['d_ids'][0],
                                                      vflip=[T['TRD']['vflip'][0], T['rows']['no unit']['vflip'][0]])
RES['edm_reference'] = E; log('\nreference EDM (U-Net, the same images): TRD', E['trd'], 'no unit', E['nounit'], 'TRD - no unit [mean, 95%]', E['diff_ci'], 'upside-down', E['vflip'])
json.dump(RES, open(OUT, 'w'), indent=1); log('SX_W_EVAL_DONE', f'{time.time() - t0:.0f}s')
