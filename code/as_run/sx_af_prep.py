# sx_af_prep.py -- PROTOCOL_SX.md, addendum AF: the arrays and sets files of the OOD data sets that the models of the five ID data sets have never seen.
#   32x32 (CIFAR-10, SVHN, CelebA; shorter side -> 32 with PIL bilinear + centre crop, as code/prep_data.py): iNaturalist, OpenImage-O, NINCO, SSB-hard (the images of
#   data/npy/i256_<set>_paths.txt, used so far only with the ImageNet models), SUN (~/datasets/extra_ood/SUN/images) and ImageNet-O (~/datasets/ood_data/official_imagenet_o), the last two
#   never used in this study.  64x64 (ImageNet-64; EDM2 / ADM preprocessing as code/prep_in64.py): SUN and ImageNet-O.
#   500 images per set: np.random.RandomState(20261204 + k).choice over the sorted file list (k = position of the set in the list below).  No model is run here.
#   output: runs/sx/af/npy/<name>.npy [500, S, S, 3] uint8, <name>_paths.txt; runs/sx/af/sets_<tag>.json (rows [name, data, idx, pre] as the other sets files)      usage: python code/sx_af_prep.py
import os, sys, json, glob
import numpy as np
from PIL import Image
HOME = os.path.expanduser('~'); ROOT = f'{HOME}/TRD'; OUT = f'{ROOT}/runs/sx/af'; os.makedirs(f'{OUT}/npy', exist_ok=True); assert not os.path.exists(f'{OUT}/sets_edmc10.json'), 'done already'
def resize_cc(img, size=32):                                        # code/prep_newood.py, unchanged
    img = img.convert('RGB'); w, h = img.size; s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    if (nw, nh) != (w, h): img = img.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(img.crop((l, t, l + size, t + size)))
def crop64(im, size=64):                                            # code/prep_newood.py, unchanged
    im = im.convert('RGB')
    while min(*im.size) >= 2 * size: im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
    s = size / min(*im.size); im = im.resize(tuple(round(x * s) for x in im.size), resample=Image.BICUBIC)
    a = np.asarray(im); y, x = (a.shape[0] - size) // 2, (a.shape[1] - size) // 2
    return a[y:y + size, x:x + size]
lst = lambda n: [l.strip() for l in open(f'{ROOT}/data/npy/i256_{n}_paths.txt') if l.strip()]
SRC = [('inaturalist', lst('inaturalist')), ('openimage_o', lst('openimage_o')), ('ninco', lst('ninco')), ('ssb_hard', lst('ssb_hard')),
       ('sun', sorted(glob.glob(f'{HOME}/datasets/extra_ood/SUN/images/*'))), ('imagenet_o', sorted(glob.glob(f'{HOME}/datasets/ood_data/official_imagenet_o/extracted/imagenet-o/*/*.JPEG')))]
assert [len(p) for _, p in SRC] == [2000, 2000, 2000, 2000, 10000, 2000], [len(p) for _, p in SRC]
names32, names64 = [], []
for k, (n, paths) in enumerate(SRC):
    pick = np.sort(np.random.RandomState(20261204 + k).choice(len(paths), 500, replace=False)); sel = [paths[i] for i in pick]
    for size, fn, pre, keep in ((32, resize_cc, 'af32_', names32), (64, crop64, 'af64_', names64)):
        if size == 64 and n not in ('sun', 'imagenet_o'): continue
        arr = np.stack([fn(Image.open(p)) for p in sel]); assert arr.shape == (500, size, size, 3) and arr.dtype == np.uint8, arr.shape
        np.save(f'{OUT}/npy/{pre}{n}.npy', arr); open(f'{OUT}/npy/{pre}{n}_paths.txt', 'w').write('\n'.join(sel) + '\n'); keep.append((n, pre + n))
        print(pre + n, arr.shape, 'mean', round(float(arr.mean()), 2), flush=True)
rows = lambda names: [['af-' + n, d, list(range(500)), 'none'] for n, d in names]
for tag in ('edmc10', 'l6svhn', 'dpceleba'): json.dump(rows(names32), open(f'{OUT}/sets_{tag}.json', 'w'))
json.dump(rows(names64), open(f'{OUT}/sets_in64.json', 'w'))
print('SX_AF_PREP_DONE', names32, names64, flush=True)
