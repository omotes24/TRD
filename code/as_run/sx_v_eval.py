# sx_v_eval.py -- PROTOCOL_V.md: the evaluations of DiT-XL/2.  Each mode runs once and refuses to run twice; written and registered before any
#   score of a test image existed.  TRD = code/sx_m_trd_score.py (build_bank, term, neg_log_dist), exactly as code/sx_u_eval.py: f unit-
#   normalised, z standardised with the upright bank rows (mean, std + 1e-6), d_g from the bank.  Parts printed with TRD (declared as parts):
#   no unit, unit only, f only, z only.  Exit variants: V1 z = amplitudes of blocks 1..28, V2 z = amplitudes of blocks 1..14 (X = U).
#   modes:  dry  bank images only (upright first half = "ID", its transposed views = "OOD", second half = bank)   -> runs/sx/v/dry.json
#           e1   seeds 0-2, rows std / L52 / fresh, flips, paired bootstrap TRD - no unit (std), per variant  -> runs/sx/v/e1.json
#   usage: python code/sx_v_eval.py <gpu> <mode>
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sx_m_trd_score import build_bank, term, neg_log_dist
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); V = f'{ROOT}/runs/sx/v'; U = f'{ROOT}/runs/sx/u'; dev = torch.device(f'cuda:{int(sys.argv[1])}'); mode = sys.argv[2]
FOUT = f'{V}/{mode}.json'; assert not os.path.exists(FOUT), 'the evaluation has been run already'
log = lambda *s: print(*s, flush=True); t0 = time.time()
SETS = ['imagenet', 'ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; OOD = SETS[1:]; NEAR, FAR = ['ssb_hard', 'ninco'], ['inaturalist', 'textures', 'openimage_o']
VAR = ['trd', 'nounit', 'unit', 'fonly', 'zonly']; EXITS = {'V1': 28, 'V2': 14}; N0 = 2
ROW = lambda k: 'u-id' if k == 'imagenet' else f'u-ood-{k}'


def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
def fpr95(x, y): return 100 * float((y >= np.quantile(x, 0.05)).mean())


def load_rows(seed, name):
    D = f'{V}/feat/s{seed}'
    return (np.concatenate([np.load(f'{D}/{name}_f_p{i}of{N0}.npy') for i in range(N0)]), np.concatenate([np.load(f'{D}/{name}_z_p{i}of{N0}.npy') for i in range(N0)]))


def v_bank(seed):
    (Fi, Zi), (Ft, Zt) = load_rows(seed, 'bank-id'), load_rows(seed, 'bank-transp'); assert len(Fi) == len(Ft) == 10000
    return np.stack([Fi, Ft], 1), np.stack([Zi, Zt], 1)


def banks(Fb, Zb):
    Zb = np.asarray(Zb, np.float32); mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
    bf = build_bank(F.normalize(torch.from_numpy(np.asarray(Fb)).to(dev).float(), dim=-1), unit=True); bz = build_bank(torch.from_numpy((Zb - mu) / sd).to(dev))
    return bf, bz, mu, sd


@torch.no_grad()
def parts(Q, bank, bs=256):
    Ub, lt, d, unit = bank; N = len(Ub); w = 1.0 / torch.arange(1, N + 1, device=Ub.device).double(); w = w / w.sum(); R, T = [], []
    for i in range(0, len(Q), bs):
        l, ix = neg_log_dist(Q[i:i + bs], Ub, unit).sort(1, descending=True); R.append((l * w[None]).sum(1)); T.append((lt[ix] * w[None]).sum(1))
    return torch.cat(R), torch.cat(T)


def score_all(Fq, Zq, bf, bz, mu, sd, check=False):
    qf = F.normalize(torch.from_numpy(np.asarray(Fq)).to(dev).float(), dim=-1); qz = torch.from_numpy((np.asarray(Zq, np.float32) - mu) / sd).to(dev)
    Rf, Tf = parts(qf, bf); Rz, Tz = parts(qz, bz); df, dz = bf[2], bz[2]
    if check:
        ref = (df * term(qf[:512], bf[0], bf[1], bf[3]) + dz * term(qz[:512], bz[0], bz[1], bz[3])).cpu().numpy(); mine = (df * (Rf + Tf) + dz * (Rz + Tz))[:512].cpu().numpy()
        assert np.abs(ref - mine).max() < 1e-6 * max(1.0, np.abs(ref).max()), np.abs(ref - mine).max()
    c = lambda t: t.cpu().numpy()
    return dict(trd=c(df * (Rf + Tf) + dz * (Rz + Tz)), nounit=c(df * Rf + dz * Rz), unit=c(df * Tf + dz * Tz), fonly=c(df * (Rf + Tf)), zonly=c(dz * (Rz + Tz)))


def summarize(SC, seeds, var, mid=None, mo=None, flip=None):
    out = dict(pairs={}, fpr95={}, n={})
    for k in OOD:
        mi = slice(None) if mid is None else mid; mk = slice(None) if mo is None else mo[k]; nk = len(SC[seeds[0]][k][var][mk]); out['n'][k] = int(nk)
        if nk < 500: out['pairs'][k] = out['fpr95'][k] = None; continue
        out['pairs'][k] = float(np.mean([auc(SC[s]['imagenet'][var][mi], SC[s][k][var][mk]) for s in seeds]))
        out['fpr95'][k] = float(np.mean([fpr95(SC[s]['imagenet'][var][mi], SC[s][k][var][mk]) for s in seeds]))
    out['n_id'] = int(len(SC[seeds[0]]['imagenet'][var][slice(None) if mid is None else mid]))
    m = lambda D, L: float(np.mean([D[k] for k in L])) if all(D[k] is not None for k in L) else None
    out['near'], out['far'], out['near_fpr95'], out['far_fpr95'] = m(out['pairs'], NEAR), m(out['pairs'], FAR), m(out['fpr95'], NEAR), m(out['fpr95'], FAR)
    if flip is not None:
        for fl in ('vflip', 'hflip'): out[fl] = float(np.mean([auc(SC[s]['imagenet'][var][flip], SC[s][f'id__{fl}'][var]) for s in seeds]))
    return out


def boot(SC, seeds, pairs_of_rows, draws=2000):
    rng = np.random.RandomState(0); ids = np.arange(len(SC[seeds[0]]['imagenet']['trd'])); B = {}
    rows = sorted({r for p in pairs_of_rows for r in p}, key=str)
    for b in range(draws):
        I = ids[rng.randint(0, len(ids), len(ids))]; J = {k: rng.randint(0, len(SC[seeds[0]][k]['trd']), len(SC[seeds[0]][k]['trd'])) for k in OOD}
        A = {r: {k: float(np.mean([auc(SC[s]['imagenet'][r][I], SC[s][k][r][J[k]]) for s in seeds])) for k in OOD} for r in rows}
        for r in rows:
            for nm, L in (('near', NEAR), ('far', FAR)): B.setdefault(f'{r} {nm}', []).append(np.mean([A[r][k] for k in L]))
        for a, c in pairs_of_rows:
            for nm, L in (('near', NEAR), ('far', FAR)): B.setdefault(f'{a} - {c} {nm}', []).append(np.mean([A[a][k] - A[c][k] for k in L]))
        if b % 200 == 0: log('   bootstrap', b, f'{time.time() - t0:.0f}s')
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}


def reading(ci):
    lo = {nm: ci[f'trd - nounit {nm}'] for nm in ('near', 'far')}
    if any(v[0] > 0 for v in lo.values()): return 'helps'
    if any(v[1] < 0 for v in lo.values()): return 'hurts'
    return 'no effect'


def table(title, R, rows):
    log(f'\n== {title}'); log(f'{"":30s}{"near":>7s}{"far":>7s}{"FPRn":>6s}{"FPRf":>6s}  ' + ' '.join(f'{k[:9]:>9s}' for k in OOD) + f'{"vflip":>7s}{"hflip":>7s}')
    f = lambda v, w=7, p=2: f'{v:{w}.{p}f}' if v is not None else f'{"--":>{w}s}'
    for nm in rows:
        r = R[nm]; log(f'{nm:30s}{f(r["near"])}{f(r["far"])}{f(r["near_fpr95"], 6, 1)}{f(r["far_fpr95"], 6, 1)}  ' + ' '.join(f(r['pairs'][k], 9) for k in OOD) + f'{f(r.get("vflip"))}{f(r.get("hflip"))}')


def tau_median(Fb, Zb, nz):
    Zs = np.asarray(Zb[..., :nz], np.float32); mu, sd = Zs[:, 0].mean(0), Zs[:, 0].std(0) + 1e-6
    fn = F.normalize(torch.from_numpy(np.asarray(Fb)).float(), dim=-1)
    return dict(f=float((fn[:, 0] - fn[:, 1]).norm(dim=1).median()), z=float(np.median(np.linalg.norm((Zs[:, 0] - Zs[:, 1]) / sd, axis=1))))


if mode == 'dry':
    Fb, Zb = v_bank(0); out = {}
    for vn, nz in EXITS.items():
        bf, bz, mu, sd = banks(Fb[5000:], Zb[5000:, :, :nz]); SC = {0: {'imagenet': score_all(Fb[:5000, 0], Zb[:5000, 0, :nz], bf, bz, mu, sd, check=True)}}
        for j, k in enumerate(OOD): SC[0][k] = score_all(Fb[:1000 * (j + 1), 1], Zb[:1000 * (j + 1), 1, :nz], bf, bz, mu, sd)
        R = {v: summarize(SC, [0], v) for v in VAR}; table(f'DRY {vn} (bank images; "OOD" = transposed views of the "ID" images; no test image)', R, VAR)
        out[vn] = dict(R=R, ci=boot(SC, [0], [('trd', 'nounit')], draws=20), d_f=bf[2], d_z=bz[2], tau_median=tau_median(Fb, Zb, nz))
    json.dump(out, open(FOUT, 'w'), indent=1); log('SX_V_EVAL_DONE dry', f'{time.time() - t0:.0f}s')

if mode == 'e1':
    SJ = json.load(open(f'{U}/sets_u.json')); SEEDS = [0, 1, 2]; flip = np.asarray(SJ['flip'])
    HEAD = {k: np.load(f'{U}/data/u256_{k}_head.npy') for k in SETS}; PATHS = {k: [l.strip() for l in open(f'{U}/data/u256_{k}_paths.txt') if l.strip()] for k in SETS}
    used = set()
    for f in os.listdir(f'{ROOT}/data/npy'):
        if f.startswith(('i256_', 'j256_')) and f.endswith('_paths.txt'): used |= {os.path.basename(l.strip()) for l in open(f'{ROOT}/data/npy/{f}') if l.strip()}
    MASK = {'std': None, 'L52': {k: np.minimum(HEAD[k][:, 0], HEAD[k][:, 1]) >= 256 for k in SETS}, 'fresh': {k: np.array([os.path.basename(p) not in used for p in PATHS[k]]) for k in SETS}}
    ADM = json.load(open(f'{U}/e1.json')); OUT = dict(seeds=SEEDS, n={k: len(PATHS[k]) for k in SETS}, adm={k: ADM['R'][k] for k in ('std trd', 'std nounit')}, adm_ci=ADM['ci'])
    for vn, nz in EXITS.items():
        SC, DG, TAU = {}, {}, {}
        for s in SEEDS:
            Fb, Zb = v_bank(s); bf, bz, mu, sd = banks(Fb, Zb[..., :nz]); DG[s] = [bf[2], bz[2]]; TAU[s] = tau_median(Fb, Zb, nz); SC[s] = {}
            for k in SETS:
                Fq, Zq = load_rows(s, ROW(k)); SC[s][k] = score_all(Fq, Zq[:, :nz], bf, bz, mu, sd, check=(k == 'imagenet'))
            for fl in ('vflip', 'hflip'):
                Fq, Zq = load_rows(s, f'u-id__{fl}'); SC[s][f'id__{fl}'] = score_all(Fq, Zq[:, :nz], bf, bz, mu, sd)
            np.savez(f'{V}/scores_e1_{vn}_s{s}.npz', **{f'{k}|{v}': SC[s][k][v] for k in SC[s] for v in VAR}, d_f=bf[2], d_z=bz[2])
            log(vn, 'seed', s, 'scored; d_f', round(bf[2], 2), 'd_z', round(bz[2], 2), 'tau median', TAU[s], f'{time.time() - t0:.0f}s')
        R = {}
        for rk, M in MASK.items():
            for v in VAR: R[f'{rk} {v}'] = summarize(SC, SEEDS, v, None if M is None else M['imagenet'], M, flip if rk == 'std' else None)
        for rk in MASK: table(f'E1 DiT-XL/2 {vn} ImageNet-1K 256x256, OpenOOD v1.5 lists, rows {rk} (seeds {SEEDS})', R, [f'{rk} {v}' for v in VAR])
        table('reference: ADM (pixel U-Net), PROTOCOL_U E1', ADM['R'], ['std trd', 'std nounit'])
        PS = {f'std {v}': [summarize(SC, [s], v)['near'] for s in SEEDS] + [summarize(SC, [s], v)['far'] for s in SEEDS] for v in ('trd', 'nounit')}
        ci = boot(SC, SEEDS, [('trd', 'nounit')]); rd = reading(ci); log(vn, '95% intervals (paired bootstrap, 2,000 draws, std rows):', ci, '| reading:', rd)
        OUT[vn] = dict(R=R, per_seed=PS, ci=ci, reading=rd, d_g=DG, tau_median=TAU, n_blocks_z=nz,
                       L52_n={k: int(MASK['L52'][k].sum()) for k in SETS}, fresh_n={k: int(MASK['fresh'][k].sum()) for k in SETS})
    json.dump(OUT, open(FOUT, 'w'), indent=1); log('SX_V_EVAL_DONE e1', f'{time.time() - t0:.0f}s')
