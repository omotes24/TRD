# sx_ad_eig.py -- PROTOCOL_SX.md, addendum AD: EigenScore (eigen() of code/baselines.py, unchanged) on the CIFAR-10 model of the main text with
#   the evaluated number of repetitions (I = 2) and with that of its paper (I = 20); K = 3, 3 subspace iterations, the 5 timesteps of baselines.py.
#   A check of a comparison method: TRD is not evaluated and nothing is selected.
#   Sets: the test-split images (runs/e11/sets_edmc10.json, test2-) of the ID set and of SVHN, CIFAR-100 and CelebA (500 each), and 500 calibration
#   images (the first 500 ID development images of dgcore.select('cifar10_test', 2000); disjoint from the test images, asserted).
#   Score (Algorithms 1-2 of the EigenScore paper, mean aggregation): per timestep the mean over the repetitions of the sum of the K eigenvalues,
#   standardised with the calibration mean and standard deviation, summed over the timesteps; high = OOD.
#   usage: DG_FP16=0 python code/sx_ad_eig.py run <gpu> <reps> <seed> [sets...]   -> runs/sx/ad/eig_r<reps>_s<seed>/<set>.npz
#          python code/sx_ad_eig.py eval                                           -> runs/sx/ad/eval.json (refuses to run twice)
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); OD = f'{ROOT}/runs/sx/ad'
MODEL = 'edm:edm-cifar10-32x32-uncond-vp.pkl'; ID = 'cifar10_test'
SETS = {'id': 'cifar10_test', 'svhn': 'svhn_test', 'cifar100': 'cifar100_test', 'celeba': 'celeba_test'}
K, ITERS, BS, NCAL = 3, 3, 64, 500
STORED = {'svhn': 65.7, 'cifar100': 72.6, 'celeba': 60.1}        # EigenScore column of the test-split table (mean of three seeds, I = 2)
PUBLISHED = {'svhn': 82.5, 'cifar100': 88.4, 'celeba': 88.5}     # Table 1 of the EigenScore paper (another CIFAR-10 diffusion model, I = 20)


def test_idx():
    R = {r[0]: r for r in json.load(open(f'{ROOT}/runs/e11/sets_edmc10.json'))}
    out = {}
    for k, d in SETS.items():
        name, data, idx, pre = R[f'test2-{d}']
        assert data == d and pre == 'none' and len(idx) == 500
        out[k] = np.asarray(idx, np.int64)
    return out


if sys.argv[1] == 'run':
    assert os.environ.get('DG_FP16') == '0', 'run with DG_FP16=0'
    import torch
    from dgcore import NPY, load_model, select, to_t
    import baselines as BL
    gpu, reps, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); want = sys.argv[5:] or ['cal'] + list(SETS)
    dev = torch.device(f'cuda:{gpu}'); torch.backends.cudnn.benchmark = True
    den, net = load_model(MODEL, dev); TI = test_idx()
    xc, ic = select(ID, 2000); xc, ic = xc[:NCAL], np.asarray(ic[:NCAL], np.int64)
    assert len(np.intersect1d(ic, TI['id'])) == 0, 'calibration and test images overlap'
    od = f'{OD}/eig_r{reps}_s{seed}'; os.makedirs(od, exist_ok=True)
    for k in want:
        out = f'{od}/{k}.npz'
        if os.path.exists(out): print('exists', out, flush=True); continue
        if k == 'cal': xu, idx = xc, ic
        else:
            idx = TI[k]; xu = np.ascontiguousarray(np.load(f'{NPY}/{SETS[k]}.npy', mmap_mode='r')[idx])
        lam, t0 = [], time.time()
        for i in range(0, len(xu), BS):
            x = to_t(xu[i:i + BS], dev)
            gen = torch.Generator(device='cpu').manual_seed(int(seed) * 1000003 + 15485863 + i)      # as the main loop of baselines.py
            with torch.no_grad(): lam.append(BL.eigen(den, x, gen, reps, ITERS, K)['lam'].numpy())
            if (i // BS) % 2 == 0 or i + BS >= len(xu):
                el = time.time() - t0; print(f'{k} r{reps} s{seed} {i + len(x)}/{len(xu)} {el:.0f}s eta {el / (i + len(x)) * (len(xu) - i - len(x)):.0f}s', flush=True)
        lam = np.concatenate(lam); assert lam.shape == (len(xu), len(BL.EIG_SIG), reps, K) and np.isfinite(lam).all()
        np.savez(out, lam=lam, idx=idx, eig_sig=BL.EIG_SIG, sec_per_image=(time.time() - t0) / len(xu), nfe=2 * K * ITERS * reps * len(BL.EIG_SIG))
        print('saved', out, lam.shape, f'{time.time() - t0:.0f}s', flush=True)
    print('AD_RUN_DONE', reps, seed, flush=True)

elif sys.argv[1] == 'eval':
    from scipy.stats import rankdata
    FOUT = f'{OD}/eval.json'
    assert not os.path.exists(FOUT), 'the evaluation has been run already'
    def auc(ood, idd):                                   # AUROC of "high = OOD"
        r = rankdata(np.concatenate([ood, idd])); return 100 * float((r[:len(ood)].sum() - len(ood) * (len(ood) + 1) / 2) / (len(ood) * len(idd)))
    def score(d):
        L = lambda k: np.load(f'{d}/{k}.npz')
        F = {k: L(k)['lam'].sum(3).mean(2) for k in ['cal'] + list(SETS)}                         # [B, T]: mean over repetitions of the top-K sum
        mu, sd = F['cal'].mean(0), F['cal'].std(0)
        S = {k: ((F[k] - mu) / sd).sum(1) for k in SETS}
        return {k: auc(S[k], S['id']) for k in STORED}, {k: float(L(k)['sec_per_image']) for k in SETS}, int(L('id')['nfe'])
    res = {'stored_I2_3seeds': STORED, 'published_I20': PUBLISHED, 'runs': {}}
    for reps, seeds in ((2, (0, 1, 2)), (20, (0,))):
        per = {}
        for s in seeds:
            a, sec, nfe = score(f'{OD}/eig_r{reps}_s{s}'); per[s] = dict(auroc=a, sec_per_image=sec, nfe=nfe)
            print(f'I = {reps:2d} seed {s}: ' + '  '.join(f'{k} {a[k]:.1f}' for k in STORED) + f'  mean {np.mean(list(a.values())):.1f}  nfe {nfe}', flush=True)
        mean = {k: float(np.mean([per[s]['auroc'][k] for s in seeds])) for k in STORED}
        res['runs'][f'I{reps}'] = dict(seeds=list(seeds), per_seed=per, mean=mean, mean3=float(np.mean(list(mean.values()))))
        print(f'I = {reps:2d} mean of seeds: ' + '  '.join(f'{k} {mean[k]:.1f}' for k in STORED) + f"  mean {res['runs'][f'I{reps}']['mean3']:.1f}", flush=True)
    print('stored (I = 2, three seeds): ' + '  '.join(f'{k} {v:.1f}' for k, v in STORED.items()) + f'  mean {np.mean(list(STORED.values())):.1f}')
    print('published (I = 20, another model): ' + '  '.join(f'{k} {v:.1f}' for k, v in PUBLISHED.items()) + f'  mean {np.mean(list(PUBLISHED.values())):.1f}')
    json.dump(res, open(FOUT, 'w'), indent=1); print('wrote', FOUT)
