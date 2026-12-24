"""reference_examples.py -- training images with a short and with a long reference distance, and the reference distances of the CIFAR-10 classes
(Appendix O, first figure and text).

  python analyses/reference_examples.py --data DIR --ckpt DIR --out runs/reference   -> examples.npz, example_classes.json

Reference distances of the descriptor f_1 for all training images of the bank (noise seed 0).  Examples: eight images drawn at random (seed 0) from the
shortest and from the longest 1% for the CIFAR-10 and the ImageNet-64 model; three ImageNet-64 draws that show people or a watermark are left out.
example_classes.json: median per CIFAR-10 class and how many images of the class are among the shortest and the longest 1% (labels: cifar10_train_y.npy).
The EDM and the EDM2 code cannot be loaded in one process: run with --model edmc10, then with --model in64, then with --summary."""
import os
import numpy as np
from common import T, Setting, arguments, bank_indices, log, save

a = arguments(__doc__, ('--summary', dict(action='store_true'))); LEFT_OUT = {'in64': {6789, 6862, 4303}}
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


def run(key):
    st = Setting(key, a); st.ex.half = True; idx = bank_indices(len(st.train)); unit = lambda f: f.astype(np.float32) / np.linalg.norm(f.astype(np.float32), axis=1, keepdims=True)
    tau = np.linalg.norm(unit(st.describe(st.train, idx, 'none', T)[0]) - unit(st.describe(st.train, idx)[0]), axis=1); order = np.argsort(tau); n = len(tau) // 100; rng = np.random.default_rng(0)
    R = {f'{key}_q': np.percentile(tau, [1, 10, 50, 90, 99]), f'{key}_n': len(tau)}
    for name, group in (('short', order[:n]), ('long', order[-n:])):
        i = [j for j in rng.choice(group, 40, replace=False) if int(j) not in LEFT_OUT.get(key, ())][:8]; R.update({f'{key}_{name}_i': np.array(i), f'{key}_{name}_x': np.stack([st.train[int(idx[j])] for j in i]), f'{key}_{name}_tau': tau[i]})
    np.savez(os.path.join(a.out, f'examples_{key}.npz'), **R); log(key, 'percentiles 1, 10, 50, 90, 99:', np.round(R[f'{key}_q'], 3))
    if key == 'edmc10':
        y = np.load(os.path.join(a.data, 'cifar10_train_y.npy'))[idx]; low, high = y[order[:n]], y[order[-n:]]
        save(os.path.join(a.out, 'example_classes.json'), {c: dict(median=float(np.median(tau[y == k])), low=int((low == k).sum()), high=int((high == k).sum())) for k, c in enumerate(CLASSES)})


if a.summary: np.savez_compressed(os.path.join(a.out, 'examples.npz'), **{k: v for key in ('edmc10', 'in64') for k, v in np.load(os.path.join(a.out, f'examples_{key}.npz')).items()})
else: run(a.model)
