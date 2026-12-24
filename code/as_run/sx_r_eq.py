# sx_r_eq.py -- PROTOCOL_SX.md, addendum L (train images only; no val / test image): the equivariance defect of the denoiser OUTPUT under the seven non-identity symmetries of the square.
#   For a train image x, y = x + sigma * eps (eps: the shared noise image of seed 0) and a symmetry h:   r(y) = D(y) - y,   Delta_h(y) = h^{-1} D(h y) - D(y),   h y = h x + sigma * h eps.
#   For the ideal denoiser Delta_h = sigma^2 * grad log( p_sigma(h y) / p_sigma(y) ): zero iff the data distribution is h-symmetric, and equal for h and s.h when it is s-symmetric.
#   Per ID data set and sigma (full precision, DG_FP16=0): median over the images of |Delta_h| / |r|;  median of |Delta_a - Delta_b| / sqrt(|Delta_a| |Delta_b|) for every two symmetries;
#   Spearman correlation between log |Delta_h| and the log displacement of the descriptors f, z under h (runs/sx/q/gx/<tag>/bank.npz: the same train images, sigma_1).
#   usage: DG_FP16=0 python code/sx_r_eq.py <gpu> <tag> [n]   -> runs/sx/r/eq_<tag>.json
import os, sys, json, time
os.environ['DG_FP16'] = '0'
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dgcore
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, SIGS, bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); tag = sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000; spec, bankset, bs = SPEC[tag]; t0 = time.time(); log = lambda *s: print(*s, flush=True)
assert not dgcore.FP16; ORI = ['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']; fd = f'{ROOT}/runs/up/feat/s0/{tag}'; QD = f'{ROOT}/runs/sx/q/gx/{tag}'
den, net = dgcore.load_model(spec, dev); full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); pos = np.load(f'{fd}/views__idx.npy')[:n]; bs = max(8, bs // 4)
B = np.load(f'{QD}/bank.npz'); C = B['f'].shape[-1] // 5; bf = B['f'][:n, :, :2 * C].astype(np.float64); bf /= np.linalg.norm(bf, axis=-1, keepdims=True); bz = B['z'][..., 0].astype(np.float64); bz = ((bz - bz[:, 0].mean(0)) / (bz[:, 0].std(0) + 1e-6))[:n]
TAU = {'f': np.sqrt(((bf[:, :1] - bf[:, 1:]) ** 2).sum(-1)) + 1e-12, 'z': np.sqrt(((bz[:, :1] - bz[:, 1:]) ** 2).sum(-1)) + 1e-12}; OUT = dict(tag=tag, n=int(len(pos)), ori=ORI, sig={})
nrm = lambda a: a.flatten(1).double().norm(dim=1)
@torch.no_grad()
def run(sig):
    R, Dn, PW = [], [], []
    for i in range(0, len(pos), bs):
        x = to_t(np.stack([full[j] for j in bidx[pos[i:i + bs]]]), dev); eps = shared_noise(x.shape[1:], 0, 0, 0, dev); y = x + sig * eps; d0 = den(y, sig).double(); r = d0 - y.double()
        dl = [TF[k][1](den(TF[k][0](y), sig)).double() - d0 for k in ORI]; nd = torch.stack([nrm(v) for v in dl], 1); R.append(nrm(r).cpu().numpy()); Dn.append(nd.cpu().numpy())
        PW.append(torch.stack([torch.stack([nrm(dl[a] - dl[b]) / (nd[:, a] * nd[:, b]).sqrt().clamp_min(1e-30) for b in range(7)], 1) for a in range(7)], 1).cpu().numpy())
    R = np.concatenate(R); Dn = np.concatenate(Dn); PW = np.concatenate(PW); L = np.log(Dn + 1e-30)
    return dict(sigma=float(sig), r_med=float(np.median(R)), rel_med=[round(float(np.median(Dn[:, j] / R)), 4) for j in range(7)], rel_q25=[round(float(np.quantile(Dn[:, j] / R, 0.25)), 4) for j in range(7)], rel_q75=[round(float(np.quantile(Dn[:, j] / R, 0.75)), 4) for j in range(7)],
                pair_med=[[round(float(np.median(PW[:, a, b])), 3) for b in range(7)] for a in range(7)], rho=[[round(float(v), 3) for v in r_] for r_ in spearmanr(L).correlation],
                rho_tau={g: [round(float(spearmanr(L[:, j], np.log(TAU[g][:, j])).correlation), 3) for j in range(7)] for g in 'fz'})
for sig in (SIGS[0], SIGS[6]):
    OUT['sig'][f'{sig:.4g}'] = run(sig); o = OUT['sig'][f'{sig:.4g}']; log(tag, f'sigma {sig:.4g}', '|Delta_h|/|r| median:', dict(zip(ORI, o['rel_med'])), f'{time.time() - t0:.0f}s')
    log('    pair (same coset under hflip): rot180-vflip', o['pair_med'][1][4], 'rot90-atransp', o['pair_med'][0][6], 'rot270-transp', o['pair_med'][2][5], '| other: rot90-transp', o['pair_med'][0][5], 'rot90-rot270', o['pair_med'][0][2], 'rot180-transp', o['pair_med'][1][5])
    log('    corr with descriptor displacement  f:', o['rho_tau']['f'], ' z:', o['rho_tau']['z'])
json.dump(OUT, open(f'{ROOT}/runs/sx/r/eq_{tag}.json', 'w')); log('SX_R_EQ_DONE', tag, f'{time.time() - t0:.0f}s')
