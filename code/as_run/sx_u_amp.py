# sx_u_amp.py -- the amplitude profile of the 256x256 ImageNet model (supplement S.4, figure): for every block from the input side up to X, the mean over
#   images of the amplitude a_h of the stored E3 (atlas) features (1,000 images per set; seed 0), for the ID test images as given, the same images
#   transposed, and the five OOD sets as given; raw, and standardised with the upright train bank of seed 0 (the z of TRD).  Nothing is evaluated.
#   output: runs/sx/u/amp256.json      usage: python code/sx_u_amp.py
import os, json, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); U = f"{ROOT}/runs/sx/u"; D = f"{U}/feat/s0"; G = f"{ROOT}/runs/sx/g/feat/s0/adm256c"
z = lambda name: np.concatenate([np.load(f"{D}/{name}_z_p{i}of4.npy") for i in range(4)]).astype(np.float64)
Zb = np.concatenate([np.load(f"{G}/bank_z_p{i}of4.npy") for i in range(4)]).astype(np.float64); assert Zb.shape == (10000, 8, 27)
mu, sd = Zb[:, 0].mean(0), Zb[:, 0].std(0) + 1e-6
E3 = json.load(open(f"{U}/e3.json"))["stored"]["adm256c"]; MG = json.load(open(f"{G}/meta.json"))
rows = {"id": "atl-imagenet__id", "transp": "atl-imagenet__transp", "ssb_hard": "atl-ssb_hard__id", "ninco": "atl-ninco__id", "inaturalist": "atl-inaturalist__id", "textures": "atl-textures__id", "openimage_o": "atl-openimage_o__id"}
R = {}
for k, r in rows.items():
    a = z(r); assert a.shape[1] == 27
    R[k] = dict(n=len(a), raw_mean=a.mean(0).tolist(), raw_sd=a.std(0).tolist(), z_mean=((a - mu) / sd).mean(0).tolist())
out = dict(labels=E3["labels"][:27], i_U=MG["i_upright"], i_X=MG["i_exit"], bank_mean=mu.tolist(), bank_sd=sd.tolist(),
           bank_transp_z_mean=((Zb[:, 6] - mu) / sd).mean(0).tolist(), rows=R, src={r: "runs/sx/u/feat/s0/" + r for r in rows.values()})
json.dump(out, open(f"{U}/amp256.json", "w"), indent=1)
print("SX_U_AMP_DONE", hashlib.md5(open(f"{U}/amp256.json", "rb").read()).hexdigest())
