# sx_u_data.py -- PROTOCOL_U.md: 256x256 arrays of the OpenOOD v1.5 ImageNet-1K test lists for the ADM ImageNet-256 model, the subsets,
#   the image-history controls and the row list of the feature extraction.  No score is computed.
#   Processing: guided-diffusion center_crop_arr of code/hr_data.py (imported, unchanged; images whose shorter side is below 256 are enlarged
#   by it, as in guided-diffusion).  NINCO: the official release (~/ood_benchmarks/ninco/NINCO/NINCO_OOD_classes), matched by file name
#   (the copy read by code/hr_data.py has been deleted).  Per image also the header of its source file: width, height, bytes, format, mode,
#   JPEG quality (closest IJG table), mean luminance quantiser, progressive, chroma sampling.
#   Controls half | quarter | grey: the three functions of code/sx_t_g256_data.py, copied verbatim, on the subsets and on the 10,000 bank images.
#   Check (recorded, not used to select anything): pixel identity with data/npy/{j256,i256}_<set> where the same source file was used.
#   output: runs/sx/u/data/u256_<set>.npy [N, 256, 256, 3] uint8, u256_<set>_paths.txt, u256_<set>_head.npy [N, 9] float64,
#           runs/sx/u/data/<ctl>/{j256_imagenet_train10.npy, u256_<set>_sub.npy}, runs/sx/u/sets_u.json, runs/sx/u/data/check.json, DONE
#   usage: python code/sx_u_data.py paths   (resolve the lists only)   |   python code/sx_u_data.py
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from PIL import Image, JpegImagePlugin
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hr_data as HD
from ct_extract_defs import bank_indices
B = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); OUT = f'{B}/runs/sx/u/data'; NPY = f'{B}/data/npy'; os.makedirs(OUT, exist_ok=True)
ROOTS = dict(HD.OODROOT, ninco=os.path.expanduser('~/ood_benchmarks/ninco/NINCO/NINCO_OOD_classes'))
SETS = [('imagenet', 'test_imagenet'), ('ssb_hard', 'test_ssb_hard'), ('ninco', 'test_ninco'), ('inaturalist', 'test_inaturalist'),
        ('textures', 'test_textures'), ('openimage_o', 'test_openimage_o')]
OLD = {'imagenet': 'imagenet_val'}
log = lambda *s: print(*s, flush=True); t0 = time.time()

STD = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], np.float64)
QT = np.stack([np.sort(np.clip(np.floor((STD * (5000 / q if q < 50 else 200 - 2 * q) + 50) / 100), 1, 255)) for q in range(1, 101)])
FMT = {'JPEG': 0, 'PNG': 1, 'GIF': 2, 'MPO': 3, 'WEBP': 4, 'BMP': 5, 'TIFF': 6}; MODE = {'RGB': 0, 'L': 1, 'CMYK': 2, 'P': 3, 'RGBA': 4, 'LA': 5, '1': 6}
HEAD = ['width', 'height', 'bytes', 'format', 'mode', 'quality', 'qmean', 'progressive', 'sampling']


def half(a): return np.asarray(Image.fromarray(a).resize((128, 128), Image.BOX).resize((256, 256), Image.BICUBIC))          # code/sx_t_g256_data.py
def quarter(a): return np.asarray(Image.fromarray(a).resize((64, 64), Image.BOX).resize((256, 256), Image.BICUBIC))        # code/sx_t_g256_data.py
def grey(a): g = np.asarray(Image.fromarray(a).convert('L')); return np.stack([g, g, g], 2)                                  # code/sx_t_g256_data.py
CTL = dict(half=half, quarter=quarter, grey=grey)


def one(p):
    """the array of HD.load (center_crop_arr of im.convert('RGB')) and the header of the same open file"""
    with Image.open(p) as im:
        w, h = im.size; fmt = FMT.get(im.format, 9); mode = MODE.get(im.mode, 9); q = qm = prog = samp = -1
        if im.format in ('JPEG', 'MPO'):
            prog = int(bool(im.info.get('progressive') or im.info.get('progression')))
            try: samp = int(JpegImagePlugin.get_sampling(im))
            except Exception: samp = -2
            t = getattr(im, 'quantization', None) or {}
            if 0 in t: l = np.sort(np.asarray(t[0], np.float64)); qm = float(l.mean()); q = int(np.abs(QT - l).sum(1).argmin() + 1)
        a = HD.center_crop_arr(im.convert('RGB'), 256)
    return a, (w, h, os.path.getsize(p), fmt, mode, q, qm, prog, samp)


def resolve(key, lst):
    L = HD.lines(lst)
    if key == 'imagenet': return [f'{HD.IL}/{l}' for l in L], 0
    ix = {}
    for dp, _, fs in os.walk(ROOTS[key]):
        for f in fs: ix.setdefault(f, []).append(os.path.join(dp, f))
    out, miss = [], 0
    for l in L:
        c = ix.get(os.path.basename(l), [])
        if len(c) > 1: c = [p for p in c if p.endswith('/'.join(l.split('/')[-2:]))]
        if len(c) != 1: miss += 1; continue
        out.append(c[0])
    if key == 'ninco':                      # NINCO = all files of the official release (two classes carry other file names than the OpenOOD list)
        allf = sorted(p for ps in ix.values() for p in ps); assert len(allf) == len(L), (len(allf), len(L)); return allf, miss
    assert miss <= 0.01 * len(L), (key, miss, len(L))
    return out, miss


def ctl_map(args):
    c, a = args; return CTL[c](a)


if __name__ == '__main__':
    P, MISS = {}, {}
    for key, lst in SETS:
        P[key], MISS[key] = resolve(key, lst); log(key, len(P[key]), 'missing', MISS[key], f'{time.time() - t0:.0f}s')
    if sys.argv[1:] == ['paths']: sys.exit(0)
    chk = {}
    for key, _ in SETS:
        dst = f'{OUT}/u256_{key}.npy'
        if not os.path.exists(dst):
            out = np.lib.format.open_memmap(dst + '.part.npy', 'w+', np.uint8, (len(P[key]), 256, 256, 3)); H = np.empty((len(P[key]), len(HEAD)), np.float64)
            with Pool(20) as pool:
                for i, (a, h) in enumerate(pool.imap(one, P[key], chunksize=32)): out[i] = a; H[i] = h
            out.flush(); del out; np.save(f'{OUT}/u256_{key}_head.npy', H); open(f'{OUT}/u256_{key}_paths.txt', 'w').write('\n'.join(P[key]) + '\n')
            os.replace(dst + '.part.npy', dst)
        X = np.load(dst, mmap_mode='r'); pos = {os.path.basename(p): i for i, p in enumerate(P[key])}; chk[key] = {}
        for pre in ('j256', 'i256'):
            f = f'{NPY}/{pre}_{OLD.get(key, key)}_paths.txt'
            if not os.path.exists(f): continue
            Q = [l.strip() for l in open(f) if l.strip()]; R = np.load(f'{NPY}/{pre}_{OLD.get(key, key)}.npy', mmap_mode='r')
            m = [(j, pos[os.path.basename(q)]) for j, q in enumerate(Q) if os.path.basename(q) in pos]
            eq = sum(bool(np.array_equal(R[j], X[i])) for j, i in m); chk[key][pre] = dict(old=len(Q), overlap=len(m), identical=int(eq))
        log('wrote', key, X.shape, chk[key], f'{time.time() - t0:.0f}s')
    N = {key: len(P[key]) for key, _ in SETS}
    flip = np.sort(np.random.RandomState(2).permutation(N['imagenet'])[:10000])
    sub = {k: np.sort(np.random.RandomState(3).permutation(n)[:5000]) for k, n in N.items()}
    atl = {k: np.sort(np.random.RandomState(3).permutation(n)[:1000]) for k, n in N.items()}
    full = np.load(f'{NPY}/j256_imagenet_train10.npy', mmap_mode='r'); bidx, small = bank_indices(len(full)); ids = bidx[small]; assert len(ids) == 10000
    for c in CTL:
        os.makedirs(f'{OUT}/{c}', exist_ok=True)
        todo = [(f'{OUT}/{c}/j256_imagenet_train10.npy', full, np.arange(len(full)))] + [(f'{OUT}/{c}/u256_{k}_sub.npy', np.load(f'{OUT}/u256_{k}.npy', mmap_mode='r'), sub[k]) for k in N]
        for dst, src, ix in todo:
            if os.path.exists(dst): continue
            out = np.lib.format.open_memmap(dst + '.part.npy', 'w+', np.uint8, (len(ix), 256, 256, 3))
            with Pool(20) as pool:
                for s in range(0, len(ix), 2000):
                    for i, a in enumerate(pool.imap(ctl_map, [(c, np.asarray(src[j])) for j in ix[s:s + 2000]], chunksize=16)): out[s + i] = a
            out.flush(); del out; os.replace(dst + '.part.npy', dst)
        log('control', c, f'{time.time() - t0:.0f}s')
    D = lambda k: f'runs/sx/u/data/u256_{k}.npy'; ORI = ['id', 'rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']
    st = {'e1': [['u-id', D('imagenet'), 'all', 'none'], ['u-id__vflip', D('imagenet'), flip.tolist(), 'vflip'], ['u-id__hflip', D('imagenet'), flip.tolist(), 'hflip']]
                + [[f'u-ood-{k}', D(k), 'all', 'none'] for k in N if k != 'imagenet'],
          'atlas': [[f'atl-{k}__{o}', D(k), atl[k].tolist(), o] for k in N for o in ORI],
          'ctl': [r for c in CTL for r in ([[f'ctl-{c}-bank', f'runs/sx/u/data/{c}/j256_imagenet_train10.npy', ids.tolist(), 'none'],
                                            [f'ctl-{c}-bank__transp', f'runs/sx/u/data/{c}/j256_imagenet_train10.npy', ids.tolist(), 'transp']]
                                           + [[f'ctl-{c}-{k}', f'runs/sx/u/data/{c}/u256_{k}_sub.npy', 'all', 'none'] for k in N])],
          'bank100': [['b100', 'data/npy/j256_imagenet_train100.npy', 'all', 'none'], ['b100__transp', 'data/npy/j256_imagenet_train100.npy', 'all', 'transp']]}
    json.dump(dict(stages=st, n=N, missing=MISS, flip=flip.tolist(), sub={k: v.tolist() for k, v in sub.items()}, atlas={k: v.tolist() for k, v in atl.items()},
                   bank_ids=ids.tolist(), head_fields=HEAD), open(f'{B}/runs/sx/u/sets_u.json', 'w'))
    json.dump(dict(check=chk, n=N, missing=MISS), open(f'{OUT}/check.json', 'w'), indent=1); open(f'{OUT}/DONE', 'w').write(time.strftime('%FT%TZ', time.gmtime()) + '\n')
    log('SX_U_DATA_DONE', N, f'{time.time() - t0:.0f}s')
