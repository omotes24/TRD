# sx_ac.py -- PROTOCOL_SX.md, Addendum AC: the corrected readout rule on three models and images that were never used (DDPM, Ho et al. 2020, at 256x256:
#   google/ddpm-ema-church-256, google/ddpm-ema-bedroom-256, google/ddpm-ema-cat-256), against CFS (both heads) and the distance-only neighbour score.
#   NEW readout rule (fixed in the addendum before any byte): U = argmax_b T_b, T_b = the AUROC with which block b tells the transposed held-out bank images
#   from the upright ones (max over R; bank images only) -- the transposition ALONE instead of the mean of the seven symmetries.  X = the last decoder block at
#   twice U's resolution (unchanged).  Everything else is TRD as in the manuscript (sigma_1 = 0.01, shared noise, the pass stops at X, seeds 0-2); fp32.
#   Blocks of the diffusers UNet2DModel, in forward order: conv_in; per down block its units (the attention output where the block has attention, otherwise
#   the resnet output) and its downsampler; mid_block; per up block its units and its upsampler.
#   Images (none used before): church = positions 1,000..12,999 of church_outdoor_train (the first 1,000 were development images), RandomState(20261203):
#     bank 10,000, test ID 1,000; + the 300 val images as a second ID set (held out from the model's training);  bedroom = positions 51,500.. of the stored
#     permutation of the first 100,000 train images (code/lsb_prep.py; 0..51,499 were used): bank 10,000, test ID 1,000;  cat = 48 windows of cat.zip shifted by a
#     quarter of the spacing against addendum AB (bank: windows j % 6 != 5, test ID: j % 6 == 5).  OOD: scenes -- train images of bridge, tower (positions
#     1,000..1,999) and classroom, conference_room, dining_room, kitchen, living_room, restaurant (positions 0..999), and the test ID images of the other scene
#     tier; objects -- shifted windows of dog, horse, cow, sheep, bird, car (up to 1,000).  Scenes: centre crop (the shorter side is 256); objects: center_crop_arr(256).
#   stages: stream_obj <c> | prep | rulefeat <tag> | rule <tag> | feat <tag> <seed> | cfs <tag> <seed> | eval <tag>     (tag = church | bedroom | cat)
#   usage: python code/sx_ac.py <gpu|cpu> <stage> [<args>]
import os, sys, io, json, time, math, struct, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); AB = f'{ROOT}/runs/sx/ac'; DL = f'{AB}/dl'; DATA = f'{AB}/data'; stage = sys.argv[2]; log = lambda *s: print(*s, flush=True); t0 = time.time()
RAW = os.path.expanduser('~/datasets/dg_data/raw/lsun'); URL = 'http://dl.yf.io/lsun/objects/%s.zip'; S = 256; SIG = 0.01; SEEDS = [0, 1, 2]
IDC = ['church', 'bedroom', 'cat']; TAGNAME = dict(church='ddc256', bedroom='ddb256', cat='ddk256'); INDOOR = ['classroom', 'conference_room', 'dining_room', 'kitchen', 'living_room', 'restaurant']
OOD_OF = dict(church=['bedroom', 'bridge', 'tower'] + INDOOR, bedroom=['church', 'bridge', 'tower'] + INDOOR, cat=['dog', 'horse', 'cow', 'sheep', 'bird', 'car'])
PLAN = dict(cat=(48, 9), dog=(4, 10), horse=(4, 12), cow=(4, 10), sheep=(5, 10), bird=(4, 10), car=(4, 10))            # windows, MB per window
VAR = ['trd', 'nounit', 'unit', 'fonly', 'zonly']
def save(path, arr): np.save(path + '.tmp.npy', arr); os.replace(path + '.tmp.npy', path)
def ddpm(dev):
    import torch
    from diffusers import UNet2DModel
    net = UNet2DModel.from_pretrained(f'{DL}/{tag}').to(dev).eval().requires_grad_(False)
    betas = np.linspace(1e-4, 0.02, 1000, dtype=np.float64); abar = np.cumprod(1 - betas); sig_t = np.sqrt((1 - abar) / abar)          # the linear schedule of DDPM
    def den(x, sigma):                                                         # x = x0 + sigma eps (EDM convention) -> the native input sqrt(abar_t) x at the nearest timestep
        sg = float(sigma.reshape(-1)[0]) if torch.is_tensor(sigma) else float(sigma); t = int(np.argmin(np.abs(np.log(sig_t) - math.log(sg)))); a = 1.0 / math.sqrt(1.0 + sig_t[t] ** 2)
        return net(a * x, torch.full((len(x),), t, device=x.device, dtype=torch.long)).sample
    return den, net
def blocks():
    cfg = json.load(open(f'{DL}/{tag}/config.json')); L = cfg['layers_per_block']; nd = len(cfg['down_block_types']); names, part = ['conv_in'], ['enc']
    for i, ty in enumerate(cfg['down_block_types']):
        names += [f'down_blocks.{i}.' + ('attentions' if 'Attn' in ty else 'resnets') + f'.{j}' for j in range(L)]; part += ['enc'] * L
        if i < nd - 1: names.append(f'down_blocks.{i}.downsamplers.0'); part.append('enc')
    names.append('mid_block'); part.append('mid')
    for i, ty in enumerate(cfg['up_block_types']):
        names += [f'up_blocks.{i}.' + ('attentions' if 'Attn' in ty else 'resnets') + f'.{j}' for j in range(L + 1)]; part += ['dec'] * (L + 1)
        if i < nd - 1: names.append(f'up_blocks.{i}.upsamplers.0'); part.append('dec')
    return names, part


if stage == 'stream_obj':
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
        a = d0 + int((k + 0.25) / K * usz) - W // 2; buf = http(a, a + W - 1); nb += len(buf); i = 0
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
    log('SX_AC_STREAM_OBJ_DONE', c, len(imgs), 'images', f'{nb / 1e6:.0f} MB read', f'{time.time() - t0:.0f}s'); sys.exit(0)

def crop(b):
    """guided-diffusion center_crop_arr(256) (for the scene files, whose shorter side is 256, it is the centre crop alone)"""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(b)).convert('RGB')
        while min(*im.size) >= 2 * S: im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
        if min(*im.size) != S: sc = S / min(*im.size); im = im.resize(tuple(round(x * sc) for x in im.size), resample=Image.BICUBIC)
        a = np.array(im); y, x = (a.shape[0] - S) // 2, (a.shape[1] - S) // 2; return a[y:y + S, x:x + S]
    except Exception: return None


if stage == 'prep':
    from multiprocessing import Pool
    os.makedirs(DATA, exist_ok=True); assert not os.path.exists(f'{DATA}/facts.json'); NN = {}; facts = {}
    def files(path):
        Z = np.load(path); blob, off = Z['blob'], Z['off']; return (lambda i: blob[off[i]:off[i + 1]].tobytes()), len(off) - 1, (Z['win'] if 'win' in Z.files else None)
    with Pool(16) as pool:
        def put(name, get, ix):
            A = pool.map(crop, [get(int(i)) for i in ix], chunksize=64); assert all(a is not None and a.shape == (S, S, 3) for a in A), name
            save(f'{DATA}/{name}.npy', np.stack(A).astype(np.uint8)); NN[name] = len(ix); log('  prep', name, len(ix), f'{time.time() - t0:.0f}s')
        g, n, _ = files(f'{DL}/church_outdoor_train.npz'); assert n == 13000; fr = 1000 + np.random.RandomState(20261203).permutation(12000)
        put('o256_church_bank', g, np.sort(fr[:10000])); put('o256_church_test', g, np.sort(fr[10000:11000])); facts['church'] = dict(bank=np.sort(fr[:10000]).tolist(), test=np.sort(fr[10000:11000]).tolist())
        g, n, _ = files(f'{RAW}/church_outdoor_val.npz'); assert n == 300; put('o256_church_idval', g, np.arange(300))
        g, n, _ = files(f'{RAW}/bedroom_train.npz'); assert n == 100000; fr = np.random.RandomState(20261119).permutation(100000)[51500:]
        put('o256_bedroom_bank', g, fr[:10000]); put('o256_bedroom_test', g, fr[10000:11000]); facts['bedroom'] = dict(bank=fr[:10000].tolist(), test=fr[10000:11000].tolist())
        for c in ('bridge', 'tower'):
            g, n, _ = files(f'{DL}/{c}_train.npz'); assert n == 2000; put(f'o256_{c}_ood', g, np.arange(1000, 2000))
        for c in INDOOR:
            g, n, _ = files(f'{DL}/{c}_train.npz'); assert n == 1000; put(f'o256_{c}_ood', g, np.arange(1000))
        def take(win, wins, n):                                            # n images, evenly over the windows `wins`, in file order inside a window
            per = {k: list(np.flatnonzero(win == k)) for k in wins}; out, r = [], 0
            while len(out) < n:
                add = [per[k][r] for k in wins if r < len(per[k])]
                if not add: break
                out += add; r += 1
            return np.sort(np.asarray(out[:n], np.int64))
        g, n, win = files(f'{DL}/cat.npz'); K = PLAN['cat'][0]; b = take(win, [k for k in range(K) if k % 6 != 5], 10000); te = take(win, [k for k in range(K) if k % 6 == 5], 1000); assert len(b) == 10000 and len(te) == 1000
        put('o256_cat_bank', g, b); put('o256_cat_test', g, te)
        for c in OOD_OF['cat']:
            g, n, win = files(f'{DL}/{c}.npz'); put(f'o256_{c}_ood', g, take(win, list(range(PLAN[c][0])), 1000))
    arr = lambda t, c: f'o256_{c}_test' if c in ('church', 'bedroom') else f'o256_{c}_ood'
    for t in IDC:
        ix = list(range(1000)); rows = [['te-id', f'o256_{t}_test', ix, 'none'], ['te-id__vflip', f'o256_{t}_test', ix, 'vflip'], ['te-id__hflip', f'o256_{t}_test', ix, 'hflip']]
        if t == 'church': rows.append(['te-idval', 'o256_church_idval', list(range(300)), 'none'])
        rows += [[f'te-ood-{c}', arr(t, c), list(range(NN[arr(t, c)])), 'none'] for c in OOD_OF[t]]; json.dump(rows, open(f'{DATA}/sets_{TAGNAME[t]}.json', 'w'))
    json.dump(dict(n=NN, positions=facts), open(f'{DATA}/facts.json', 'w')); log('SX_AC_PREP_DONE', NN, f'{time.time() - t0:.0f}s'); sys.exit(0)


tag = sys.argv[3]; assert tag in IDC; T = f'{AB}/{tag}'; os.makedirs(T, exist_ok=True); SETS = json.load(open(f'{DATA}/sets_{TAGNAME[tag]}.json')); OODS = OOD_OF[tag]

if stage == 'cfs':
    import runpy, builtins
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); assert os.environ.get('DG_FP16') == '0'
    import dgcore, ct_extract_defs
    gpu, seed, tn = sys.argv[1], sys.argv[4], TAGNAME[tag]; spec = f'ddpm:{tag}'; ct_extract_defs.SPEC[tn] = (spec, f'o256_{tag}_bank', 8); os.environ.setdefault('CFS_PROBE_CHUNK', '4')
    _load = dgcore.load_model
    def load_model(sp, device):
        if sp != spec: return _load(sp, device)
        return ddpm(device)
    dgcore.load_model = load_model; dgcore.NPY = DATA; _open = builtins.open
    def open_(f, *a, **k):
        if isinstance(f, str) and f == f'{dgcore.ROOT}/runs/ok/sets_{tn}.json': f = f'{DATA}/sets_{tn}.json'
        return _open(f, *a, **k)
    builtins.open = open_
    sys.argv = ['cfs_extract_x.py', '--tag', tn, '--gpu', gpu, '--seed', seed, '--lam', '7', '--out', 'runs/sx/ac/cfs', '--prefix', 'te-']; runpy.run_path(os.path.join(HERE, 'cfs_extract_x.py'), run_name='__main__')
    builtins.open = _open
    sys.argv = ['cfs_score.py', '--tag', tn, '--gpu', gpu, '--seed', seed, '--run', 'runs/sx/ac/cfs']; runpy.run_path(os.path.join(HERE, 'cfs_score.py'), run_name='__main__')
    log('SX_AC_CFS_DONE', tag, seed, f'{time.time() - t0:.0f}s'); sys.exit(0)

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgcore import to_t, TF, shared_noise
from ct_extract_defs import bank_indices
from sx_y_lib import ORI, RS, auc, fpr95, view_positions, own_rows, rule_A_block, banks, score_all, tau_median
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
BL, PART = blocks(); NB = len(BL)
amp = lambda h: (h - h.mean((2, 3), keepdim=True)).abs().amax((2, 3)).clamp_min(1e-20).log().mean(1)
class Stop(Exception): pass
def model(dev):
    den, net = ddpm(dev); return den, dict(net.named_modules())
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
    log('SX_AC_RULEFEAT_DONE', tag, 'D', D, f'{time.time() - t0:.0f}s')

if stage == 'rule':
    dev = torch.device(f'cuda:{int(sys.argv[1])}'); OD = f'{T}/rule'; M = json.load(open(f'{OD}/meta.json')); BK = np.load(f'{OD}/bank_f.npy', mmap_mode='r'); VW = np.load(f'{OD}/views_f.npy', mmap_mode='r')
    bidx, small = bank_indices(10000); pos = view_positions(len(bidx)); assert [int(p) for p in pos] == M['pos']; own = own_rows(bidx, small, pos, dev); off = M['off']; ABRG = np.zeros((NB, len(RS), 7))
    for b in range(NB):
        sl = slice(off[b], off[b + 1]); ABRG[b] = rule_A_block(np.asarray(BK[:, sl]), np.asarray(VW[:, :, sl]), own, dev); log('  block', b, BL[b], round(float(ABRG[b].mean(1).max()), 2))
    om = ABRG.mean(2); A = om.max(1); jo = om.argmax(1); it = ORI[1:].index('transp'); TB = ABRG[:, :, it].max(1); U_old = int(A.argmax()); U = int(TB.argmax()); res, prt = M['res'], M['part']   # the NEW rule: the transposition alone
    cand = [b for b in range(NB) if prt[b] == 'dec' and res[b] == 2 * res[U]]; X = cand[-1] if cand else NB - 1
    json.dump(dict(U=U, U_name=BL[U], X=X, X_name=BL[X], X_rule='last decoder block at twice U' if cand else 'fallback: last block', A=A.tolist(), A_R=[RS[j] for j in jo], A_by_g=[ABRG[b, jo[b]].tolist() for b in range(NB)],
                   transp_at_U=float(TB[U]), T=TB.tolist(), U_old_rule=U_old, rule='U = argmax_b T_b, T_b = AUROC of the transposition alone (max over R)', blocks=BL, res=res, part=prt, C=M['C']), open(f'{T}/rule.json', 'w'), indent=1)
    log('SX_AC_RULE_DONE', tag, 'U', U, BL[U], 'A', round(float(A[U]), 2), 'T_U', round(float(TB[U]), 1), '| old rule would give', U_old, BL[U_old], '| X', X, BL[X], '| A', [round(float(a), 1) for a in A])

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
    log('SX_AC_FEAT_DONE', tag, seed, f'{time.time() - t0:.0f}s')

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
    if 'idval' in SC[0]:                                                   # church: the 300 val images (held out from the training of the diffusion model, never used) as the ID set
        for v in RW: R[v]['natural_idval'] = float(np.mean([np.mean([auc(SC[s]['idval'][v], SC[s][k][v]) for s in SEEDS]) for k in OODS]))
        log('ID = val 300:', {v: round(R[v]['natural_idval'], 2) for v in RW})
    rng = np.random.RandomState(0); B = {}; n = len(SC[0]['id']['trd'])
    for b in range(2000):
        I = rng.randint(0, n, n); J = {k: rng.randint(0, len(SC[0][k]['trd']), len(SC[0][k]['trd'])) for k in OODS}
        A = {v: float(np.mean([np.mean([auc(SC[s]['id'][v][I], SC[s][k][v][J[k]]) for s in SEEDS]) for k in OODS])) for v in ('trd', 'nounit', 'fonly', 'cfs', 'cfsknn')}
        B.setdefault('trd', []).append(A['trd'])
        for v in ('nounit', 'fonly', 'cfs', 'cfsknn'): B.setdefault(f'trd - {v}', []).append(A['trd'] - A[v])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}; log('95% intervals (natural, paired bootstrap, 2,000 draws):', {k: [round(x, 2) for x in v] for k, v in ci.items()})
    json.dump(dict(tag=tag, rule=json.load(open(f'{T}/rule.json')), seeds=SEEDS, ood=OODS, n={k: len(SC[0][k]['trd']) for k in SC[0]}, R=R, ci=ci, d_g=DG, tau_median=TAU,
                   cfs_meta={s: json.load(open(f'{AB}/cfs/s{s}/{TAGNAME[tag]}/meta.json')) for s in SEEDS}), open(FO, 'w'), indent=1)
    log('SX_AC_EVAL_DONE', tag, f'{time.time() - t0:.0f}s')
