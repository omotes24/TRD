# sx_t_g256_data.py -- PROTOCOL_T.md, part 2: the image-history controls of the 256x256 LSUN tier, applied to EVERY image (bank, test ID, test OOD) with PIL as in
#   code/prep_c112.py / code/mk_hr_ctl2.py:   half = 256 -> 128 px (one 2x2 BOX reduction) -> 256 px (one bicubic resize);   quarter = 256 -> 64 px (4x4 BOX) -> 256 px (bicubic);
#   grey = the luminance (PIL 'L') in the three channels.  Same images and order as data/npy/l256_<set>.npy.  No score is computed.
#   output: runs/sx/t/g256/data/<ctl>/l256_<set>.npy [N, 256, 256, 3] uint8        usage: python code/sx_t_g256_data.py <half|quarter|grey>
import os, sys
import numpy as np
from PIL import Image
from multiprocessing import Pool
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); NPY = f'{ROOT}/data/npy'; ctl = sys.argv[1]; OD = f'{ROOT}/runs/sx/t/g256/data/{ctl}'
SETS = ['l256_bedroom_bank', 'l256_bedroom_val'] + [f'l256_{c}_val' for c in ('classroom', 'conference_room', 'dining_room', 'kitchen', 'living_room', 'restaurant')]
def half(a): return np.asarray(Image.fromarray(a).resize((128, 128), Image.BOX).resize((256, 256), Image.BICUBIC))
def quarter(a): return np.asarray(Image.fromarray(a).resize((64, 64), Image.BOX).resize((256, 256), Image.BICUBIC))
def grey(a): g = np.asarray(Image.fromarray(a).convert('L')); return np.stack([g, g, g], 2)
FN = dict(half=half, quarter=quarter, grey=grey)[ctl]
if __name__ == '__main__':
    os.makedirs(OD, exist_ok=True)
    for s in SETS:
        out = f'{OD}/{s}.npy'
        if os.path.exists(out): print('exists', ctl, s, flush=True); continue
        X = np.load(f'{NPY}/{s}.npy', mmap_mode='r'); assert X.shape[1:] == (256, 256, 3) and X.dtype == np.uint8, (s, X.shape, X.dtype); R = []
        with Pool(16) as pool:
            for i in range(0, len(X), 2000): R += pool.map(FN, [np.asarray(x) for x in X[i:i + 2000]], chunksize=32)
        Y = np.stack(R); assert Y.shape == X.shape and Y.dtype == np.uint8; np.save(out + '.tmp.npy', Y); os.replace(out + '.tmp.npy', out); print('[saved]', ctl, s, Y.shape, flush=True)
    print('SX_T_G256_DATA_DONE', ctl, flush=True)
