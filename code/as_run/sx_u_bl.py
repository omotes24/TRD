# sx_u_bl.py -- PROTOCOL_U.md, addendum 2: statistics of three diffusion-model OOD detectors on the ADM ImageNet 256x256 model of TRD
#   (ckpt/256x256_diffusion_uncond.pt through code/admwrap.py, fp16 as the checkpoint's own flags), on the rows of runs/sx/u/sets_bl.json:
#   bl-<set> = 1,000 images of every set (the first 1,000 of the permutation of the E2 subsets, RandomState(3)), bl-cal = the first 2,500
#   bank images (ID train images, calibration of DiffPath and MSMA*), GEPC is fitted on the first bank images as its official config does.
#   dp      DiffPath (Heng et al., NeurIPS 2024): diffpath() of code/baselines.py unchanged, with the DDIM grid of this model: ddim10 of its
#           1000 steps (t = 0, 100, ..., 900; sigma_t of code/admwrap.py).  Per image and step: sums over pixels of eps^q and of
#           (d eps / dt)^q, q = 1, 2, 3.                                                                                     10 NFE / image
#   ms      MSMA* (Mahmood et al., ICLR 2021, on a diffusion denoiser): ||x - D(x, sigma)|| / sigma at the clean input for L = 10 sigmas,
#           geometric from 2 to 0.02 (the NCSN levels 1 ... 0.01 of MSMA for images in [0, 1], rescaled to images in [-1, 1]).  10 NFE / image
#   gfit    GEPC (official code ext/gepc_repo, gepc/methods/gepc.py, unchanged) with the settings of its official 256x256 config
#           (configs/gepc_sar_256.yaml, section slidpc): gepc_s, KDE, top-k pooling rho 0.3, 1-px shifts, snr levels (0.99997, 0.9999,
#           0.9979, 0.9969), keep_k 2, wmean / inv_cv, mc 1, seed 1337, amp fp32 (the network itself runs in fp16), batches of one image
#           and fit_batches 128 (so 128 train images, as the official run).  Adapter: this checkpoint and its linear 1000-step schedule,
#           sigma_t = sqrt(1 - abar_t) as in the official adapter.  The fitted state is saved for gscore.
#   gscore  GEPC scores (OOD-high, as returned) of part <i>/<n> of every bl-<set> row; batches of one image (as the official config).
#   smoke   all modes on a few BANK images (no test image), with timings.
#   output: runs/sx/u/bl/<method>/<row>_p<i>of<n>.npz, runs/sx/u/bl/gepc/fit.pt
#   usage: python code/sx_u_bl.py <gpu> dp|ms <row-group: cal|test> <i>/<n>  |  <gpu> gfit  |  <gpu> gscore <i>/<n>  |  <gpu> smoke
import os, sys, json, time, pickle
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import admwrap
import baselines as BL
from dgcore import ROOT, to_t
sys.path.insert(0, f'{ROOT}/ext/gepc_repo')
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = torch.device(f'cuda:{int(sys.argv[1])}'); mode = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time()
U = f'{ROOT}/runs/sx/u'; OD = f'{U}/bl'; SETS = ['imagenet', 'ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']
T_DP = list(range(0, 1000, 100)); BL.DP_SIG = admwrap.SIGMA_T[T_DP]
SIG_MS = np.geomspace(2.0, 0.02, 10)
GCFG = dict(verbose=False, amp='fp32', features=['gepc_s'], metric_default='gepc_s', density_mode='kde', bandwidth=0.0, fit_batches=128, mc_samples=1,
            spatial_pool='topk', topk_rho=0.3, group_shifts=True, shift_px=1, t_mode='snr', snr_levels=[0.99997, 0.99990, 0.99790, 0.99690], keep_k=2,
            agg_t='wmean', weight_t='inv_cv', agg_feat='sum', vector_mode='none', internal_bs=64, seed=1337)


def rows():
    f = f'{U}/sets_bl.json'
    if not os.path.exists(f):
        S = json.load(open(f'{U}/sets_u.json')); n = S['n']; ids = np.asarray(S['bank_ids'], np.int64)
        R = {'test': [[f'bl-{k}', f'runs/sx/u/data/u256_{k}.npy', np.sort(np.random.RandomState(3).permutation(n[k])[:1000]).tolist()] for k in SETS],
             'cal': [['bl-cal', 'data/npy/j256_imagenet_train10.npy', ids[:2500].tolist()]], 'gfit': ids[:500].tolist()}
        json.dump(R, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
    return json.load(open(f))


class ADMAdapter:
    """what gepc/methods/gepc.py reads from an adapter: model(x_t, t), alphas_cumprod, sigma_t(t) = sqrt(1 - abar_t)"""
    def __init__(self, net, device):
        ab = torch.tensor(np.asarray(admwrap.ABAR), dtype=torch.float32, device=device)
        self.model, self.alphas_cumprod, self.sqrt_ab, self.sqrt_one_minus_ab = net, ab, ab.sqrt(), (1 - ab).sqrt()
    def sigma_t(self, t): return self.sqrt_one_minus_ab[int(t)]


def batches(xs, idx, bs):                        # GEPC loaders: (x, None), x float in 0..255 (to_minus1_1 maps it as x / 127.5 - 1)
    return [(torch.from_numpy(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]]))).permute(0, 3, 1, 2).float(), None) for i in range(0, len(idx), bs)]


def gepc_obj(state=None):
    from gepc.methods.gepc import GEPC
    m = GEPC(**GCFG)
    if state is not None:
        for k, v in state.items(): setattr(m, k, v)
    return m


@torch.no_grad()
def run_stat(kind, den, xs, idx, bs=8):
    out = {}
    for i in range(0, len(idx), bs):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev)
        if kind == 'dp': st = BL.diffpath(den, x)
        else: st = {'msn': torch.stack([(x - den(x, float(s))).flatten(1).norm(dim=1) / float(s) for s in SIG_MS], 1).double().cpu()}
        for k, v in st.items(): out.setdefault(k, []).append(v.numpy())
        if (i // bs) % 50 == 0: log('   ', kind, i, len(idx), f'{time.time() - t0:.0f}s')
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == '__main__':
    assert [admwrap.nearest_t(float(s)) for s in BL.DP_SIG] == T_DP
    R = rows(); den, net = admwrap.load_adm(dev, fp16=True)
    if mode in ('dp', 'ms'):
        grp, (i0, n0) = sys.argv[3], [int(v) for v in sys.argv[4].split('/')]; os.makedirs(f'{OD}/{mode}', exist_ok=True)
        for name, data, idx in R[grp]:
            fo = f'{OD}/{mode}/{name}_p{i0}of{n0}.npz'
            if os.path.exists(fo): log('exists', fo); continue
            part = np.array_split(np.asarray(idx, np.int64), n0)[i0]; t1 = time.time(); st = run_stat(mode, den, np.load(f'{ROOT}/{data}', mmap_mode='r'), part)
            np.savez(fo + '.tmp.npz', idx=part, sec_per_image=(time.time() - t1) / len(part), t_ms=np.array([admwrap.nearest_t(float(s)) for s in SIG_MS]), sig_ms=SIG_MS, t_dp=np.array(T_DP), **st)
            os.replace(fo + '.tmp.npz', fo); log('  row', mode, name, len(part), f'{time.time() - t1:.0f}s')
    elif mode == 'gfit':
        fo = f'{OD}/gepc/fit.pt'; os.makedirs(f'{OD}/gepc', exist_ok=True); assert not os.path.exists(fo)
        m = gepc_obj(); full = np.load(f'{ROOT}/data/npy/j256_imagenet_train10.npy', mmap_mode='r'); t1 = time.time()
        m.fit_id_train(ADMAdapter(net, dev), batches(full, np.asarray(R['gfit'], np.int64), 1))
        st = {k: getattr(m, k) for k in ('_t_final', '_t_kept', '_w_t', '_kde')}
        torch.save(dict(state=st, sec=time.time() - t1, cfg=GCFG), fo + '.tmp'); os.replace(fo + '.tmp', fo)
        log('GEPC fitted: t', st['_t_final'], 'kept', sorted(st['_t_kept']), 'weights', st['_w_t'], f'{time.time() - t1:.0f}s')
    elif mode == 'gscore':
        i0, n0 = [int(v) for v in sys.argv[3].split('/')]; F = torch.load(f'{OD}/gepc/fit.pt', weights_only=False); m = gepc_obj(F['state']); A = ADMAdapter(net, dev)
        for name, data, idx in R['test']:
            fo = f'{OD}/gepc/{name}_p{i0}of{n0}.npz'
            if os.path.exists(fo): log('exists', fo); continue
            part = np.array_split(np.asarray(idx, np.int64), n0)[i0]; t1 = time.time(); m._gen = None
            sc = m.score_loader(A, batches(np.load(f'{ROOT}/{data}', mmap_mode='r'), part, 1))
            np.savez(fo + '.tmp.npz', idx=part, score_ood_high=sc, sec_per_image=(time.time() - t1) / len(part)); os.replace(fo + '.tmp.npz', fo)
            log('  row gepc', name, len(part), f'{time.time() - t1:.0f}s')
    elif mode == 'smoke':                         # bank images only
        full = np.load(f'{ROOT}/data/npy/j256_imagenet_train10.npy', mmap_mode='r'); ids = np.asarray(R['cal'][0][2][:8], np.int64); T = {}
        for kind in ('dp', 'ms'):
            torch.cuda.synchronize(); t1 = time.time(); st = run_stat(kind, den, full, ids); torch.cuda.synchronize(); T[kind] = (time.time() - t1) / len(ids)
            log('smoke', kind, {k: v.shape for k, v in st.items()}, 'finite', all(np.isfinite(v).all() for v in st.values()), f'{T[kind]:.3f} s/image')
        m = gepc_obj(); m.fit_batches = 4; A = ADMAdapter(net, dev); t1 = time.time(); m.fit_id_train(A, batches(full, ids[:4], 1)); T['gfit_per_image'] = (time.time() - t1) / 4
        m._gen = None; t1 = time.time(); sc = m.score_loader(A, batches(full, ids, 1)); T['gscore'] = (time.time() - t1) / len(ids)
        log('smoke gepc kept', sorted(m._t_kept), 't', m._t_final, 'scores', np.round(sc, 4), 'finite', bool(np.isfinite(sc).all()))
        t1 = time.time(); x = to_t(np.ascontiguousarray(np.stack([full[j] for j in ids])), dev)
        with torch.no_grad():
            for _ in range(3): den(x, 0.01)
        torch.cuda.synchronize(); T['one_full_pass'] = (time.time() - t1) / (3 * len(ids))
        log('SMOKE_DONE seconds per image', {k: round(v, 3) for k, v in T.items()})
