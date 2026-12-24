# sx_w_extract.py -- PROTOCOL_W.md: U-ViT-S/2 (CIFAR-10, pixels, unconditional; github.com/baofff/U-ViT) features for TRD.
#   The denoiser at sigma_1 = 0.01: VP SDE of sde.py (beta 0.1 -> 20, eps-prediction, network time = 999 t), t_1 with nsr(t_1) = sigma_1^2,
#   input a (x + sigma_1 eps), a = 1 / sqrt(1 + sigma_1^2), eps = the shared noise image of the seed (3x32x32, code/dgcore.py), never transformed;
#   fp32.  Blocks: in_blocks 0-5, mid_block, out_blocks 0-5 (13); output tokens without the time token -> [512, 16, 16];
#   amplitude a_b = mean_c log max_pos |h - channel mean|;  f = [channel mean, channel std] of a block.
#   stages:  check      the port and the weights: strict load; eps-prediction error at t = 0.3 on 256 train images (< 0.3, zero-prediction 1.0);
#                       the same features twice                                                                   -> runs/sx/w/check.json
#            rulefeat   seed 0: f of all 13 blocks for the nested 10k bank (upright) and the 5,000 held-out train images in the
#                       eight orientations (positions and orientations as code/tc3_feat.py)                    -> runs/sx/w/rule/{bank,views}.npy
#            rule       the upright-block rule as code/tc3_depth.py (train images only)                         -> runs/sx/w/rule.json
#            feat       seed s: f at U and z of the 13 blocks; the 50,000-image bank (upright, transposed) and the 14 rows of runs/sx/t/sets_edmc10.json
#                                                                                                                   -> runs/sx/w/feat/s<seed>/<row>_{f,z}.npy
#   usage: python code/sx_w_extract.py <gpu> <stage> <seed>
import os, sys, json, time, math
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import bank_indices
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); W = f'{ROOT}/runs/sx/w'; NPY = f'{ROOT}/data/npy'; CKPT = f'{W}/ckpt/cifar10_uvit_small.pth'
dev = torch.device(f'cuda:{int(sys.argv[1])}'); stage = sys.argv[2]; seed = int(sys.argv[3]); log = lambda *s: print(*s, flush=True); t0 = time.time()
SIG = 0.01; B0, B1 = 0.1, 20.0; NB = 13; BS = 500; ORI = ['id', 'rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']
RS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]; RI = [R - 1 for R in RS]
cum = lambda t: B0 * t + 0.5 * (B1 - B0) * t * t                     # integral of beta from 0 to t; nsr = expm1(cum), alpha = exp(-cum)
T1 = (-B0 + math.sqrt(B0 * B0 + 2 * (B1 - B0) * math.log1p(SIG * SIG))) / (B1 - B0)
assert abs(math.expm1(cum(T1)) - SIG * SIG) < 1e-12


def load():
    from sx_w_uvit_net import UViT
    net = UViT(img_size=32, patch_size=2, embed_dim=512, depth=12, num_heads=8, mlp_ratio=4, qkv_bias=False, mlp_time_embed=False, num_classes=-1)
    net.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=True), strict=True)
    return net.to(dev).eval().requires_grad_(False)


net = load(); BLK = list(net.in_blocks) + [net.mid_block] + list(net.out_blocks); assert len(BLK) == NB and net.extras == 1
store = {}; MODE = {'all_f': False, 'u': None}


class Stop(Exception): pass


def mk(b):
    def f(m, inp, o):
        h = o[:, net.extras:, :].float(); B, N, C = h.shape; g = int(round(math.sqrt(N))); h = h.transpose(1, 2).reshape(B, C, g, g)
        mu = h.mean((2, 3)); store[b] = (h - mu[:, :, None, None]).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
        if MODE['all_f'] or b == MODE['u']: store[f'f{b}'] = torch.cat([mu, h.std((2, 3), correction=0)], 1)
        if b == NB - 1: raise Stop()
    return f
for b in range(NB): BLK[b].register_forward_hook(mk(b))


@torch.no_grad()
def run(x):
    eps = shared_noise(x.shape[1:], seed, 0, 0, dev); a = 1.0 / math.sqrt(1.0 + SIG * SIG); store.clear()
    try: net(a * (x + SIG * eps), torch.full((len(x),), T1 * 999, device=dev, dtype=torch.float32))
    except Stop: pass
    assert len([k for k in store if isinstance(k, int)]) == NB


def batches(xs, idx, view):
    for i in range(0, len(idx), BS):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + BS]])), dev)
        yield i, (x if view in ('none', 'id') else TF[view][0](x))


def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


if stage == 'check':
    full = np.load(f'{NPY}/cifar10_train.npy', mmap_mode='r'); x = to_t(np.ascontiguousarray(full[:256]), dev); g = torch.Generator().manual_seed(7)
    eps = torch.randn(x.shape, generator=g).to(dev); t = 0.3; al = math.exp(-cum(t)); xt = math.sqrt(al) * x + math.sqrt(1 - al) * eps
    MODE['all_f'] = False
    with torch.no_grad():
        handles = [b._forward_hooks.copy() for b in BLK]
        for b in BLK: b._forward_hooks.clear()
        pred = net(xt, torch.full((len(x),), t * 999, device=dev)); mse = float(((pred - eps) ** 2).mean())
        for b, h in zip(BLK, handles): b._forward_hooks.update(h)
    MODE['u'] = 6; run(x[:64]); z1 = torch.stack([store[b] for b in range(NB)], 1).clone(); f1 = store['f6'].clone()
    run(x[:64]); z2 = torch.stack([store[b] for b in range(NB)], 1); f2 = store['f6']
    out = dict(t1=T1, net_time=T1 * 999, eps_mse_t03=mse, same_z=float((z1 - z2).abs().max()), same_f=float((f1 - f2).abs().max()))
    ok = mse < 0.3 and out['same_z'] < 1e-5 and out['same_f'] < 1e-4
    os.makedirs(W, exist_ok=True); json.dump(dict(out, ok=ok), open(f'{W}/check.json', 'w'), indent=1); log('SX_W_CHECK', out, 'OK' if ok else 'FAILED'); sys.exit(0 if ok else 1)

if stage == 'rulefeat':
    assert seed == 0; RD = f'{W}/rule'; os.makedirs(RD, exist_ok=True); MODE['all_f'] = True
    full = np.load(f'{NPY}/cifar10_train.npy', mmap_mode='r'); bidx, small = bank_indices(len(full))
    perm = np.random.RandomState(0).permutation(len(bidx)); pos = np.concatenate([perm[:1000], perm[5000:9000]]); assert len(pos) == 5000
    np.save(f'{RD}/bank__idx.npy', bidx[small]); np.save(f'{RD}/views__idx.npy', pos); D = NB * 1024
    BK = np.empty((len(small), NB, 1024), np.float16)
    for i, x in batches(full, bidx[small], 'none'):
        run(x); BK[i:i + len(x)] = torch.stack([store[f'f{b}'] for b in range(NB)], 1).half().cpu().numpy()
    save(f'{RD}/bank.npy', BK); log('  rule bank', BK.shape, f'{time.time() - t0:.0f}s')
    VW = np.empty((len(pos), 8, NB, 1024), np.float16)
    for v, o in enumerate(ORI):
        for i, x in batches(full, bidx[pos], o):
            run(x); VW[i:i + len(x), v] = torch.stack([store[f'f{b}'] for b in range(NB)], 1).half().cpu().numpy()
    save(f'{RD}/views.npy', VW); log('SX_W_RULEFEAT_DONE', VW.shape, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    RD = f'{W}/rule'; BK = np.load(f'{RD}/bank.npy'); VW = np.load(f'{RD}/views.npy'); bank_tr = np.load(f'{RD}/bank__idx.npy'); pos = np.load(f'{RD}/views__idx.npy')
    full_n = len(np.load(f'{NPY}/cifar10_train.npy', mmap_mode='r')); bidx, small = bank_indices(full_n); assert np.array_equal(bank_tr, bidx[small])
    where = {int(v): i for i, v in enumerate(bank_tr)}; own = torch.tensor([where.get(int(bidx[p]), -1) for p in pos], device=dev)
    auc = lambda x, y: 100 * float((rankdata(np.concatenate([x, y]))[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
    unit = lambda a: F.normalize(torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev), dim=1)

    def knn(Q, Bm, own=None):
        out = []; k = min(max(RS), len(Bm) - (1 if own is not None else 0))
        for i in range(0, len(Q), 1024):
            g = Q[i:i + 1024] @ Bm.T
            if own is not None:
                o = own[i:i + 1024]; m = torch.nonzero(o >= 0).squeeze(1); g[m, o[m]] = -2.0
            out.append(torch.sqrt((2 * (1 - g.topk(k, dim=1).values)).clamp_min(2e-9))[:, RI])
        return torch.cat(out).cpu().numpy().astype(np.float64)
    A_bRg = np.zeros((NB, len(RS), 7))
    for b in range(NB):
        Bm = unit(BK[:, b]); L = [-np.log(knn(unit(VW[:, v, b]), Bm, own)) for v in range(8)]
        for r in range(len(RS)):
            for g in range(1, 8): A_bRg[b, r, g - 1] = auc(L[0][:, r], L[g][:, r])
        log('  block', b, 'A_b', round(float(A_bRg[b].mean(1).max()), 2), f'{time.time() - t0:.0f}s')
    A_bR = A_bRg.mean(2); A = A_bR.max(1); U = int(np.argmax(A)); rbest = A_bR.argmax(1)
    labels = [f'in{i}' for i in range(6)] + ['mid'] + [f'out{i}' for i in range(6)]
    json.dump(dict(U=U, U_label=labels[U], A=A.tolist(), labels=labels, RS=RS, A_bR=A_bR.tolist(), A_by_g_at_bestR=[A_bRg[b, rbest[b]].tolist() for b in range(NB)],
                   ori=ORI[1:], own_in_bank=int((own >= 0).sum())), open(f'{W}/rule.json', 'w'), indent=1)
    log('SX_W_RULE_DONE U =', U, labels[U], 'A', [round(float(v), 1) for v in A])

if stage == 'feat':
    U = json.load(open(f'{W}/rule.json'))['U']; MODE['u'] = U; OD = f'{W}/feat/s{seed}'; os.makedirs(OD, exist_ok=True)
    full = np.load(f'{NPY}/cifar10_train.npy', mmap_mode='r'); bidx, _ = bank_indices(len(full)); assert len(bidx) == 50000
    rows = [['bank-id', 'cifar10_train', bidx.tolist(), 'none'], ['bank-transp', 'cifar10_train', bidx.tolist(), 'transp']] + json.load(open(f'{ROOT}/runs/sx/t/sets_edmc10.json'))
    for name, data, idx, view in rows:
        fo, zo = f'{OD}/{name}_f.npy', f'{OD}/{name}_z.npy'
        if os.path.exists(fo) and os.path.exists(zo): log('  exists', name); continue
        xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); idx = np.asarray(idx, np.int64); Fo = np.empty((len(idx), 1024), np.float16); Zo = np.empty((len(idx), NB), np.float32)
        for i, x in batches(xs, idx, view):
            run(x); Fo[i:i + len(x)] = store[f'f{U}'].half().cpu().numpy(); Zo[i:i + len(x)] = torch.stack([store[b] for b in range(NB)], 1).cpu().numpy()
        save(fo, Fo); save(zo, Zo); log('  feat', name, len(idx), f'{time.time() - t0:.0f}s')
    json.dump(dict(seed=seed, U=U, sigma_1=SIG, t1=T1, rows=[r[0] for r in rows]), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_W_FEAT_DONE', seed, f'{time.time() - t0:.0f}s')
