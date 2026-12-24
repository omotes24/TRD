# sx_ab.py -- PROTOCOL_SX.md, Addendum AB: TRD, the distance-only neighbour score and CFS on two more ADM models at 256x256 (LSUN cat, LSUN horse;
#   ckpt lsun_cat.pt / lsun_horse.pt of guided-diffusion), OOD = other object categories of the same LSUN release.  The construction of addendum G /
#   PROTOCOL_T part 2 (LSUN bedroom) with the rules of the manuscript; nothing is chosen on a test image.
#   Images: the LSUN object databases (http://dl.yf.io/lsun/objects/<c>.zip; data.mdb is STORED in the zip, the images are whole WebP files in it) are
#     read through HTTP ranges: K windows at evenly spaced offsets of data.mdb, every complete RIFF/WEBP file inside a window is kept (no decoding).
#     Preprocessing = guided-diffusion datasets/lsun_bedroom.py center_crop_arr(256) (BOX halvings while the shorter side >= 512, BICUBIC to 256, centre crop).
#     ID category (cat | horse): 48 windows; bank = 10,000 images of the 40 windows with j % 6 != 5, test ID = 1,000 images of the other 8 windows.
#     OOD categories: 1,000 images of 4 windows.  The ADM models were trained on the whole category, so the test ID images are training images of the
#     diffusion model that are not in the bank (LSUN objects has no held-out split); this is the same for every row of the comparison.
#   stages (tag = cat | horse):
#     stream <c>             ranges -> runs/sx/ab/dl/<c>.npz {blob, off, win}, <c>.json                        (CPU; usage: python code/sx_ab.py cpu stream <c>)
#     prep                   arrays runs/sx/ab/data/o256_<c>_{bank,test,ood}.npy (uint8 NHWC), facts.json, sets_<tag>.json (CPU)
#     rulefeat <tag>         seed 0: f and z of EVERY block for the bank (upright) and the 5,000 held-out bank images in the 8 orientations
#     rule <tag>             U = argmax A_b, X = the last decoder block at twice U's resolution (as code/sx_y3.py)     -> runs/sx/ab/<tag>/rule.json
#     feat <tag> <seed>      f at U and z of blocks 1..X of the bank (upright, transposed) and of the test rows (sigma_1 = 0.01, shared noise, fp16, stop at X)
#     cfs <tag> <seed>       CFS: code/cfs_extract_x.py and code/cfs_score.py UNCHANGED (lambda 7, fp32, batch 8, probe chunk 4), redirected reads as code/sx_t_g256_cfs.py
#     eval <tag>             ONCE: AUROC of test ID against each OOD set (mean of seeds 0-2), mean of the six, flips, FPR95; paired bootstrap (2,000 draws)
#   usage: python code/sx_ab.py <gpu|cpu> <stage> [<args>]
import os, sys, io, json, time, struct, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); AB = f'{ROOT}/runs/sx/ab'; DL = f'{AB}/dl'; DATA = f'{AB}/data'; stage = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time()
URL = 'http://dl.yf.io/lsun/objects/%s.zip'; IDC = ['cat', 'horse']; OODC = ['dog', 'cow', 'sheep', 'bird', 'car']; S = 256; SIG = 0.01; SEEDS = [0, 1, 2]
PLAN = dict(cat=(48, 9), horse=(48, 12), dog=(4, 10), cow=(4, 10), sheep=(4, 10), bird=(4, 10), car=(4, 10))            # windows, MB per window
OOD_OF = dict(cat=['dog', 'horse', 'cow', 'sheep', 'bird', 'car'], horse=['cat', 'dog', 'cow', 'sheep', 'bird', 'car']); TAGNAME = dict(cat='lsc256', horse='lsh256')
VAR = ['trd', 'nounit', 'unit', 'fonly', 'zonly']
def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)


if stage == 'stream':
    import urllib.request
    c = sys.argv[3]; K, MB = PLAN[c]; W = MB << 20; os.makedirs(DL, exist_ok=True); FO = f'{DL}/{c}.npz'; assert not os.path.exists(FO), FO
    def http(a, b):
        err = None
        for k in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL % c, headers={'Range': f'bytes={a}-{b}'}), timeout=180) as r:
                    d = r.read(); assert r.status == 206 and len(d) == b - a + 1, (r.status, len(d)); return d
            except Exception as e: err = e; time.sleep(10 * (k + 1))
        raise err
    h = http(0, 299); assert h[:4] == b'PK\x03\x04' and struct.unpack('<I', h[18:22])[0] == 0; nl, el = struct.unpack('<HH', h[26:30]); o = 30 + nl + el
    g = h[o:]; assert g[:4] == b'PK\x03\x04' and struct.unpack('<H', g[8:10])[0] == 0, 'data.mdb is not stored'; nl2, el2 = struct.unpack('<HH', g[26:30])
    name = g[30:30 + nl2].decode(); ex = g[30 + nl2:30 + nl2 + el2]; assert name == f'{c}/data.mdb', name; j = 0; usz = None
    while j + 4 <= len(ex):
        eid, esz = struct.unpack('<HH', ex[j:j + 4])
        if eid == 1: usz, csz = struct.unpack('<QQ', ex[j + 4:j + 20]); break
        j += 4 + esz
    assert usz and usz == csz; d0 = o + 30 + nl2 + el2; imgs, win, pos, seen, nb = [], [], [], set(), 0
    for k in range(K):
        a = d0 + int((k + 0.5) / K * usz) - W // 2; buf = http(a, a + W - 1); nb += len(buf); i = 0
        while True:
            j = buf.find(b'RIFF', i)
            if j < 0 or j + 12 > len(buf): break
            if buf[j + 8:j + 12] != b'WEBP': i = j + 4; continue
            n = 8 + struct.unpack('<I', buf[j + 4:j + 8])[0]
            if j + n > len(buf): break
            b = buf[j:j + n]; i = j + n; md = hashlib.md5(b).digest()
            if md not in seen: seen.add(md); imgs.append(b); win.append(k); pos.append(a + j)
        log('  window', k, 'offset', a, 'images so far', len(imgs), f'{time.time() - t0:.0f}s')
    off = np.concatenate([[0], np.cumsum([len(x) for x in imgs])]).astype(np.int64)
    np.savez(FO, blob=np.frombuffer(b''.join(imgs), dtype=np.uint8), off=off, win=np.asarray(win, np.int64), pos=np.asarray(pos, np.int64))
    json.dump(dict(category=c, url=URL % c, data_offset=d0, data_bytes=usz, windows=K, window_bytes=W, bytes_read=nb + 300, images=len(imgs), per_window=np.bincount(win, minlength=K).tolist()),
              open(f'{DL}/{c}.json', 'w'), indent=1)
    log('SX_AB_STREAM_DONE', c, len(imgs), 'images', f'{nb / 1e6:.0f} MB read', f'{time.time() - t0:.0f}s'); sys.exit(0)


def crop(b):
    """guided-diffusion datasets/lsun_bedroom.py: center_crop_arr(pil_image, 256); also (width, height, bytes) of the file"""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(b)); w0, h0 = im.size; im = im.convert('RGB')
        while min(*im.size) >= 2 * S: im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
        sc = S / min(*im.size); im = im.resize(tuple(round(x * sc) for x in im.size), resample=Image.BICUBIC)
        a = np.array(im); y, x = (a.shape[0] - S) // 2, (a.shape[1] - S) // 2; return a[y:y + S, x:x + S], (w0, h0, len(b))
    except Exception: return None, None


if stage == 'prep':
    from multiprocessing import Pool
    os.makedirs(DATA, exist_ok=True); facts = {}; assert not os.path.exists(f'{DATA}/facts.json'); NN = {}
    def take(win, ok, wins, n):                                            # n images, evenly over the windows `wins`, in file order inside a window
        per = {k: [i for i in np.flatnonzero(win == k) if ok[i]] for k in wins}; out, r = [], 0
        while len(out) < n:
            add = [per[k][r] for k in wins if r < len(per[k])]; assert add, 'not enough images'; out += add; r += 1
        return np.sort(np.asarray(out[:n], np.int64))
    with Pool(16) as pool:
        for c in IDC + OODC:
            Z = np.load(f'{DL}/{c}.npz'); blob, off, win = Z['blob'], Z['off'], Z['win']; R = pool.map(crop, [blob[off[i]:off[i + 1]].tobytes() for i in range(len(off) - 1)], chunksize=64)
            ok = np.array([a is not None for a, _ in R]); K = PLAN[c][0]; parts = {}
            if c in IDC: parts['bank'] = take(win, ok, [k for k in range(K) if k % 6 != 5], 10000); parts['test'] = take(win, ok, [k for k in range(K) if k % 6 == 5], 1000)
            else: parts['ood'] = take(win, ok, list(range(K)), min(1000, int(ok.sum())))             # sheep: the four windows hold 958 complete images; all of them are used
            for nm, ix in parts.items():
                save(f'{DATA}/o256_{c}_{nm}.npy', np.stack([R[i][0] for i in ix]).astype(np.uint8)); NN[f'o256_{c}_{nm}'] = len(ix); F = np.array([R[i][1] for i in ix], np.float64)
                facts[f'{c}_{nm}'] = dict(n=len(ix), windows=sorted(set(win[ix].tolist())), short=np.minimum(F[:, 0], F[:, 1]).tolist(), long=np.maximum(F[:, 0], F[:, 1]).tolist(), bpp=(F[:, 2] / (F[:, 0] * F[:, 1])).tolist())
            log('  prep', c, 'decoded', int(ok.sum()), 'of', len(ok), {k: len(v) for k, v in parts.items()}, f'{time.time() - t0:.0f}s')
    json.dump(facts, open(f'{DATA}/facts.json', 'w'))
    for t in IDC:
        ix = list(range(1000)); rows = [['te-id', f'o256_{t}_test', ix, 'none'], ['te-id__vflip', f'o256_{t}_test', ix, 'vflip'], ['te-id__hflip', f'o256_{t}_test', ix, 'hflip']]
        rows += [[f'te-ood-{c}', a, list(range(NN[a])), 'none'] for c in OOD_OF[t] for a in [f'o256_{c}_test' if c in IDC else f'o256_{c}_ood']]; json.dump(rows, open(f'{DATA}/sets_{TAGNAME[t]}.json', 'w'))
    from scipy.stats import rankdata
    def au(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
    for t in IDC:                                                          # what the files alone say: AUROC of one file fact, test ID against each OOD set
        for c in OOD_OF[t]:
            o = f'{c}_test' if c in IDC else f'{c}_ood'; log('  file facts', t, 'vs', c, {k: round(max(au(np.asarray(facts[f'{t}_test'][k]), np.asarray(facts[o][k])), 100 - au(np.asarray(facts[f'{t}_test'][k]), np.asarray(facts[o][k]))), 1) for k in ('short', 'long', 'bpp')})
    log('SX_AB_PREP_DONE', f'{time.time() - t0:.0f}s'); sys.exit(0)


tag = sys.argv[3]; assert tag in IDC; T = f'{AB}/{tag}'; os.makedirs(T, exist_ok=True); SETS = json.load(open(f'{DATA}/sets_{TAGNAME[tag]}.json')); OODS = OOD_OF[tag]

if stage == 'cfs':
    import runpy, builtins
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); assert os.environ.get('DG_FP16') == '0'
    import dgcore, ct_extract_defs, admwrap
    gpu, seed, tn = sys.argv[1], sys.argv[4], TAGNAME[tag]; spec = f'adm:lsun_{tag}.pt'; ct_extract_defs.SPEC[tn] = (spec, f'o256_{tag}_bank', 8); os.environ.setdefault('CFS_PROBE_CHUNK', '4')
    _load = dgcore.load_model
    def load_model(sp, device):
        if sp != spec: return _load(sp, device)
        old = admwrap.CKPT; admwrap.CKPT = f'{DL}/lsun_{tag}.pt'
        try: return admwrap.load_adm(device, fp16=False)
        finally: admwrap.CKPT = old
    dgcore.load_model = load_model; dgcore.NPY = DATA; _open = builtins.open
    def open_(f, *a, **k):
        if isinstance(f, str) and f == f'{dgcore.ROOT}/runs/ok/sets_{tn}.json': f = f'{DATA}/sets_{tn}.json'
        return _open(f, *a, **k)
    builtins.open = open_
    sys.argv = ['cfs_extract_x.py', '--tag', tn, '--gpu', gpu, '--seed', seed, '--lam', '7', '--out', 'runs/sx/ab/cfs', '--prefix', 'te-']; runpy.run_path(os.path.join(HERE, 'cfs_extract_x.py'), run_name='__main__')
    builtins.open = _open
    sys.argv = ['cfs_score.py', '--tag', tn, '--gpu', gpu, '--seed', seed, '--run', 'runs/sx/ab/cfs']; runpy.run_path(os.path.join(HERE, 'cfs_score.py'), run_name='__main__')
    log('SX_AB_CFS_DONE', tag, seed, f'{time.time() - t0:.0f}s'); sys.exit(0)

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import bank_indices
from sx_y_lib import ORI, RS, auc, fpr95, view_positions, own_rows, rule_A_block, banks, score_all, tau_median
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
BL = json.load(open(f'{ROOT}/runs/tc3/feat/s0/lsb256/meta.json'))['blocks']; NB = len(BL); assert NB == 37
PART = ['enc' if n.startswith('input_blocks') else ('dec' if n.startswith('output_blocks') else 'mid') for n in BL]
amp = lambda h: (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
class Stop(Exception): pass
def model(dev):
    import admwrap
    admwrap.CKPT = f'{DL}/lsun_{tag}.pt'; den, net = admwrap.load_adm(dev, fp16=True); return den, dict(net.named_modules())
def batches(den, xs, idx, pre, seed, store, nkeys, dev, bs=8):
    for i in range(0, len(idx), bs):
        x = to_t(np.ascontiguousarray(np.stack([xs[j] for j in idx[i:i + bs]])), dev); x = x if pre in ('none', 'id') else TF[pre][0](x); store.clear()
        try:
            with torch.no_grad(): den(x + SIG * shared_noise(x.shape[1:], seed, 0, 0, dev), SIG)
        except Stop: pass
        assert len(store) == nkeys, (len(store), nkeys); yield i, len(x)

if stage == 'rulefeat':
    dev = torch.device(f'cuda:{int(sys.argv[1])}'); den, mods = model(dev); store = {}; OD = f'{T}/rule'; os.makedirs(OD, exist_ok=True); shape = {}
    def grab(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); shape[i] = tuple(o.shape[1:]); store[('f', i)] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1); store[('z', i)] = amp(o)
        return h
    for i, n in enumerate(BL): mods[n].register_forward_hook(grab(i))
    bank = np.load(f'{DATA}/o256_{tag}_bank.npy', mmap_mode='r'); bidx, small = bank_indices(len(bank)); assert np.array_equal(bidx, np.arange(10000)) and np.array_equal(small, np.arange(10000)); pos = view_positions(len(bidx))
    def allfz(idx, pre):
        Fo = Zo = None
        for i, m in batches(den, bank, idx, pre, 0, store, 2 * NB, dev):
            f = torch.cat([store[('f', b)] for b in range(NB)], 1)
            if Fo is None: Fo = np.empty((len(idx), f.shape[1]), np.float16); Zo = np.empty((len(idx), NB), np.float32)
            Fo[i:i + m] = f.half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[('z', b)] for b in range(NB)], 1).cpu().numpy()
            if i % 2000 == 0: log('    ', pre, i, len(idx), f'{time.time() - t0:.0f}s')
        return Fo, Zo
    bf, bz = allfz(np.arange(10000), 'none'); save(f'{OD}/bank_f.npy', bf); save(f'{OD}/bank_z.npy', bz); D = bf.shape[1]; del bf
    VF = np.lib.format.open_memmap(f'{OD}/views_f.tmp.npy', mode='w+', dtype=np.float16, shape=(len(pos), 8, D)); VZ = np.empty((len(pos), 8, NB), np.float32)
    for v, o in enumerate(ORI): VF[:, v], VZ[:, v] = allfz(np.asarray(pos), 'none' if o == 'id' else o); log('  rule view', o, f'{time.time() - t0:.0f}s')
    VF.flush(); del VF; os.replace(f'{OD}/views_f.tmp.npy', f'{OD}/views_f.npy'); save(f'{OD}/views_z.npy', VZ); C = [shape[i][0] for i in range(NB)]; off = np.cumsum([0] + [2 * c for c in C]); assert off[-1] == D
    json.dump(dict(blocks=BL, C=C, res=[shape[i][-1] for i in range(NB)], part=PART, off=[int(v) for v in off], D=int(D), pos=[int(p) for p in pos]), open(f'{OD}/meta.json', 'w'), indent=1)
    log('SX_AB_RULEFEAT_DONE', tag, 'D', D, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    dev = torch.device(f'cuda:{int(sys.argv[1])}'); OD = f'{T}/rule'; M = json.load(open(f'{OD}/meta.json')); BK = np.load(f'{OD}/bank_f.npy', mmap_mode='r'); VW = np.load(f'{OD}/views_f.npy', mmap_mode='r')
    bidx, small = bank_indices(10000); pos = view_positions(len(bidx)); assert [int(p) for p in pos] == M['pos']; own = own_rows(bidx, small, pos, dev); off = M['off']; ABRG = np.zeros((NB, len(RS), 7))
    for b in range(NB):
        sl = slice(off[b], off[b + 1]); ABRG[b] = rule_A_block(np.asarray(BK[:, sl]), np.asarray(VW[:, :, sl]), own, dev); log('  block', b, BL[b], round(float(ABRG[b].mean(1).max()), 2))
    om = ABRG.mean(2); A = om.max(1); jo = om.argmax(1); U = int(A.argmax()); res, prt = M['res'], M['part']
    cand = [b for b in range(NB) if prt[b] == 'dec' and res[b] == 2 * res[U]]; X = cand[-1] if cand else NB - 1; it = ORI[1:].index('transp')
    json.dump(dict(U=U, U_name=BL[U], X=X, X_name=BL[X], X_rule='last decoder block at twice U' if cand else 'fallback: last block', A=A.tolist(), A_R=[RS[j] for j in jo], A_by_g=[ABRG[b, jo[b]].tolist() for b in range(NB)],
                   transp_at_U=float(ABRG[U, jo[U], it]), blocks=BL, res=res, part=prt, C=M['C']), open(f'{T}/rule.json', 'w'), indent=1)
    log('SX_AB_RULE_DONE', tag, 'U', U, BL[U], 'A', round(float(A[U]), 2), 'transp', round(float(ABRG[U, jo[U], it]), 1), '| X', X, BL[X], '| A', [round(float(a), 1) for a in A])

ROWS = [['bank-id', f'o256_{tag}_bank', list(range(10000)), 'none'], ['bank-transp', f'o256_{tag}_bank', list(range(10000)), 'transp']] + [[r[0][3:]] + r[1:] for r in SETS]

if stage == 'feat':
    dev = torch.device(f'cuda:{int(sys.argv[1])}'); seed = int(sys.argv[4]); RJ = json.load(open(f'{T}/rule.json')); bu, bx = RJ['U'], RJ['X']; OD = f'{T}/feat/s{seed}'; os.makedirs(OD, exist_ok=True); den, mods = model(dev); store = {}
    def rd(i):
        def h(m, inp, o):
            o = (o[0] if isinstance(o, (tuple, list)) else o).float(); store[i] = amp(o)
            if i == bu: store['f'] = torch.cat([o.mean((2, 3)), o.std((2, 3), correction=0)], 1)
            if i == bx: raise Stop()
        return h
    for i in range(bx + 1): mods[BL[i]].register_forward_hook(rd(i))
    for name, data, idx, pre in ROWS:
        fo, zo = f'{OD}/{name}_f.npy', f'{OD}/{name}_z.npy'
        if os.path.exists(fo) and os.path.exists(zo): continue
        xs = np.load(f'{DATA}/{data}.npy', mmap_mode='r'); Fo = np.empty((len(idx), 2 * RJ['C'][bu]), np.float16); Zo = np.empty((len(idx), bx + 1), np.float32)
        for i, m in batches(den, xs, idx, pre, seed, store, bx + 2, dev): Fo[i:i + m] = store['f'].half().cpu().numpy(); Zo[i:i + m] = torch.stack([store[b] for b in range(bx + 1)], 1).cpu().numpy()
        save(fo, Fo); save(zo, Zo); log('  feat', name, len(idx), f'{time.time() - t0:.0f}s')
    log('SX_AB_FEAT_DONE', tag, seed, f'{time.time() - t0:.0f}s')

if stage == 'eval':
    dev = torch.device(f'cuda:{int(sys.argv[1])}'); FO = f'{T}/eval.json'; assert not os.path.exists(FO) and not os.path.exists(FO + '.started'), 'the evaluation runs once'; open(FO + '.started', 'w').write(time.strftime('%FT%TZ', time.gmtime()))
    ld = lambda s, n: (np.load(f'{T}/feat/s{s}/{n}_f.npy'), np.load(f'{T}/feat/s{s}/{n}_z.npy')); TEST = [r[0] for r in ROWS[2:]]; key = lambda n: n[4:] if n.startswith('ood-') else n; SC, DG, TAU = {}, {}, {}
    for s in SEEDS:
        (Fi, Zi), (Ft, Zt) = ld(s, 'bank-id'), ld(s, 'bank-transp'); Fb, Zb = np.stack([Fi, Ft], 1), np.stack([Zi, Zt], 1); bf, bz, mu, sd = banks(Fb, Zb, dev); DG[s] = [bf[2], bz[2]]; TAU[s] = tau_median(Fb, Zb)
        SC[s] = {key(n): dict(score_all(*ld(s, n), bf, bz, mu, sd, dev, check=(n == 'id'))) for n in TEST}; C = f'{AB}/cfs/s{s}/{TAGNAME[tag]}'
        for n in TEST:
            z = np.load(f'{C}/te-{n}__scores.npz'); SC[s][key(n)]['cfs'] = np.asarray(z['diag'], np.float64); SC[s][key(n)]['cfsknn'] = np.asarray(z['knn'], np.float64)
        np.savez(f'{T}/scores_s{s}.npz', **{f'{k}|{v}': SC[s][k][v] for k in SC[s] for v in SC[s][k]}); del bf, bz; torch.cuda.empty_cache(); log('seed', s, 'd_f', round(DG[s][0], 2), 'd_z', round(DG[s][1], 2), 'tau', TAU[s])
    RW = VAR + ['cfs', 'cfsknn']; R = {}
    for v in RW:
        pairs = {k: float(np.mean([auc(SC[s]['id'][v], SC[s][k][v]) for s in SEEDS])) for k in OODS + ['id__vflip', 'id__hflip']}; fp = {k: float(np.mean([fpr95(SC[s]['id'][v], SC[s][k][v]) for s in SEEDS])) for k in OODS}
        R[v] = dict(pairs=pairs, natural=float(np.mean([pairs[k] for k in OODS])), updown=pairs['id__vflip'], mirror=pairs['id__hflip'], fpr95=float(np.mean(list(fp.values()))))
        log(f'{v:7s} natural {R[v]["natural"]:.2f} | ' + ' '.join(f'{k} {pairs[k]:.1f}' for k in OODS) + f' | up-down {R[v]["updown"]:.1f} mirror {R[v]["mirror"]:.1f} FPR95 {R[v]["fpr95"]:.1f}')
    rng = np.random.RandomState(0); B = {}; n = len(SC[0]['id']['trd'])
    for b in range(2000):
        I = rng.randint(0, n, n); J = {k: rng.randint(0, len(SC[0][k]['trd']), len(SC[0][k]['trd'])) for k in OODS}
        A = {v: float(np.mean([np.mean([auc(SC[s]['id'][v][I], SC[s][k][v][J[k]]) for s in SEEDS]) for k in OODS])) for v in ('trd', 'nounit', 'fonly', 'cfs', 'cfsknn')}
        B.setdefault('trd', []).append(A['trd'])
        for v in ('nounit', 'fonly', 'cfs', 'cfsknn'): B.setdefault(f'trd - {v}', []).append(A['trd'] - A[v])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}; log('95% intervals (natural, paired bootstrap, 2,000 draws):', {k: [round(x, 2) for x in v] for k, v in ci.items()})
    json.dump(dict(tag=tag, rule=json.load(open(f'{T}/rule.json')), seeds=SEEDS, ood=OODS, n={k: len(SC[0][k]['trd']) for k in SC[0]}, R=R, ci=ci, d_g=DG, tau_median=TAU,
                   cfs_meta={s: json.load(open(f'{AB}/cfs/s{s}/{TAGNAME[tag]}/meta.json')) for s in SEEDS}), open(FO, 'w'), indent=1)
    log('SX_AB_EVAL_DONE', tag, f'{time.time() - t0:.0f}s')
