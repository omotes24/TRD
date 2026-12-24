# sx_s2_prof.py -- the amplitude profiles of the five ID models of the main text (supplement S.2, figure), from the stored features of runs/sx/nt/feat/s0/<tag>/ap
#   (the source of the profile figure of the 26 November write-up, code/sx_e_fig2.py; noise seed 0): for every block up to X, the mean over images of the amplitude
#   of the ID test images (test2), of the train images transposed (bank, orientation transp) and of the natural OOD sets of the test split (the mean over the sets
#   of the set means; synthetic images and flipped ID images excluded), raw and in units of the upright train profiles (mean 0, sd 1; null where the upright
#   train profiles do not vary).  Nothing is evaluated.     output: runs/sx/prof5.json      usage: python code/sx_s2_prof.py
import os, json, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); TAGS = ["edmc10", "l6svhn", "dpceleba", "in64", "fmnist"]
IDN = {"edmc10": "cifar10_test", "l6svhn": "svhn_test", "dpceleba": "celeba_test", "in64": "in64_imagenet_test", "fmnist": "g32_fmnist_test"}
OUT = {}
for t in TAGS:
    FD = f"{ROOT}/runs/sx/nt/feat/s0/{t}/ap"; MA = json.load(open(f"{FD}/meta.json")); AP = np.load(f"{FD}/bank.npy").astype(np.float64); it = MA["ori"].index("transp")
    mu, sd = AP[:, 0].mean(0), AP[:, 0].std(0); ok = sd > 1e-9; sc = lambda a: (a - mu) / np.where(ok, sd, 1.0)
    r = lambda v, z: [round(float(x), 4) if (k or not z) else None for x, k in zip(v, ok)]
    idn = f"test2-{IDN[t]}"; nat = sorted(f[:-4] for f in os.listdir(FD) if f.startswith("test2-") and f.endswith(".npy") and f[:-4] != idn and "__" not in f and "synth" not in f)
    I = np.load(f"{FD}/{idn}.npy").astype(np.float64); T = AP[:, it]; O = [np.load(f"{FD}/{n}.npy").astype(np.float64) for n in nat]
    OUT[t] = dict(i_U=MA["i_upright"], i_X=MA["i_exit"], n_profile=MA["n_profile"], n_blocks=MA["n_blocks"], n_id=len(I), n_bank=len(AP), ood_sets={n: len(o) for n, o in zip(nat, O)},
                  id_raw=r(I.mean(0), False), tr_raw=r(T.mean(0), False), ood_raw=r(np.mean([o.mean(0) for o in O], 0), False),
                  id_z=r(sc(I).mean(0), True), tr_z=r(sc(T).mean(0), True), ood_z=r(np.mean([sc(o).mean(0) for o in O], 0), True))
json.dump(OUT, open(f"{ROOT}/runs/sx/prof5.json", "w"), indent=1)
print("SX_S2_PROF_DONE", hashlib.md5(open(f"{ROOT}/runs/sx/prof5.json", "rb").read()).hexdigest())
