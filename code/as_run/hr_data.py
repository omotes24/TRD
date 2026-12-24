# hr_data.py -- PROTOCOL_EP L50 (H): 256x256 images for the ADM ImageNet-256 model.  guided-diffusion's center_crop_arr (copied below:
#   BOX halvings while the shorter side >= 512, BICUBIC to a shorter side of 256, centre crop 256), RGB uint8.
#   Sources: OpenOOD v1.5 ImageNet lists (benchmark_imglist/imagenet: train_imagenet, test_imagenet, test_ssb_hard, test_ninco,
#   test_inaturalist, test_textures, test_openimage_o), Places365 val_256, CelebA aligned (test partition).
#   Selections: train list permutation (seed 0): first 100k -> imagenet_train100, next 10k -> imagenet_train10;  test_imagenet: 3,500 drawn
#   with seed 1 (order kept: positions 0-1499 val1, 1500-2499 val2, 2500-2999 test, 3000-3499 test2);  OOD set k: 2,000 drawn with seed 100+k.
#   usage: python code/hr_data.py small | train100 | check     -> data/npy/i256_<name>.npy [N, 256, 256, 3] uint8 (+ _paths.txt)
import os, sys
import numpy as np
from multiprocessing import Pool
from PIL import Image
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); DS = os.path.expanduser('~/datasets'); NPY = f'{ROOT}/data/npy'
LST = f'{DS}/dg_data/openood/benchmark_imglist/imagenet'; IL = f'{DS}/openood_official/images_largescale'
OODROOT = {'ssb_hard': f'{DS}/ood_data/SSB_hard_hf', 'ninco': f'{DS}/autonomous_sota_final/images_largescale/ninco',
           'inaturalist': f'{IL}/inaturalist', 'openimage_o': f'{IL}/openimage_o', 'textures': f'{DS}/openood_official/images_classic/texture'}
OODSETS = [('ssb_hard', 'test_ssb_hard'), ('ninco', 'test_ninco'), ('inaturalist', 'test_inaturalist'), ('textures', 'test_textures'),
           ('openimage_o', 'test_openimage_o')]


def center_crop_arr(pil_image, image_size):          # guided_diffusion/image_datasets.py
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]


def load(path):
    with Image.open(path) as im:
        return center_crop_arr(im.convert('RGB'), 256)


def lines(name): return [l.split()[0] for l in open(f'{LST}/{name}.txt') if l.strip()]


def index(root):
    return {f: os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs}


def ood_paths(key, lst):
    ix = index(OODROOT[key]); L = lines(lst); out = []
    for p in L:
        b = os.path.basename(p); assert b in ix, (key, p); out.append(ix[b])
    return out


def write(name, paths):
    dst = f'{NPY}/i256_{name}.npy'
    if os.path.exists(dst): print('exists', dst, flush=True); return
    out = np.lib.format.open_memmap(dst + '.part', 'w+', np.uint8, (len(paths), 256, 256, 3))
    with Pool(20) as pool:
        for i, a in enumerate(pool.imap(load, paths, chunksize=32)): out[i] = a
    out.flush(); del out; os.replace(dst + '.part', dst)
    open(f'{NPY}/i256_{name}_paths.txt', 'w').write('\n'.join(paths) + '\n')
    print('wrote', dst, len(paths), flush=True)


def small_sets():
    S = {}
    L = lines('test_imagenet'); sel = np.random.RandomState(1).choice(len(L), 3500, replace=False)
    S['imagenet_val'] = [f'{IL}/{L[i]}' for i in sel]
    for k, (key, lst) in enumerate(OODSETS):
        P = ood_paths(key, lst); sel = np.random.RandomState(100 + k).choice(len(P), 2000, replace=False); S[key] = [P[i] for i in sel]
    P = sorted(f'{DS}/places365_val256/val_256/{f}' for f in os.listdir(f'{DS}/places365_val256/val_256') if f.endswith('.jpg'))
    sel = np.random.RandomState(105).choice(len(P), 2000, replace=False); S['places365'] = [P[i] for i in sel]
    part = [l.split() for l in open(f'{ROOT}/data/raw/list_eval_partition.txt') if l.strip()]
    P = [f'{ROOT}/data/raw/celeba/img_align_celeba/{f}' for f, s in part if s == '2']
    sel = np.random.RandomState(106).choice(len(P), 2000, replace=False); S['celeba_test'] = [P[i] for i in sel]
    return S


def train_sets():
    L = lines('train_imagenet'); perm = np.random.RandomState(0).permutation(len(L))
    return {'imagenet_train10': [f'{IL}/{L[i]}' for i in np.sort(perm[100000:110000])],
            'imagenet_train100': [f'{IL}/{L[i]}' for i in np.sort(perm[:100000])]}


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'check':
        S = small_sets(); T = train_sets()
        for k, v in list(S.items()) + list(T.items()):
            miss = [p for p in v if not os.path.exists(p)]; print(k, len(v), 'missing', len(miss), v[0], flush=True)
            a = load(v[0]); print('   ', a.shape, a.dtype, int(a.mean()))
    elif mode == 'small':
        S = small_sets(); T = train_sets()
        for k, v in S.items(): write(k, v)
        write('imagenet_train10', T['imagenet_train10'])
    elif mode == 'train100':
        write('imagenet_train100', train_sets()['imagenet_train100'])
    print('HR_DATA_DONE', mode, flush=True)
