# sx_t_sets.py -- PROTOCOL_T.md, part 1: the sets files of the split testd from the index lists drawn off the server (runs/sx/t/payload_idx.b64, payload_meta.json; rule in the protocol).
#   testd-<data>: 500 images per data file of the test2 rows, in no row of any sets file under runs/ on the day of writing (ood1k- rows apart, as for testc).
#   No image is read (only the lengths of the arrays).   usage: python code/sx_t_sets.py
import os, json, glob, zlib, base64, hashlib
import numpy as np
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); OUT = f'{ROOT}/runs/sx/t'; TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
M = json.load(open(f'{OUT}/payload_meta.json')); raw = zlib.decompress(base64.b64decode(open(f'{OUT}/payload_idx.b64').read().strip()))
def dec(buf, pos, n=500):                          # 500 sorted indices, delta + varint
    out, p = [], -1
    for _ in range(n):
        v, s = 0, 0
        while True:
            b = buf[pos]; pos += 1; v |= (b & 127) << s; s += 7
            if b < 128: break
        p += v; out.append(p)
    return out, pos
S, pos = {}, 0
for d in M['order']:
    S[d], pos = dec(raw, pos); assert hashlib.md5(json.dumps(S[d]).encode()).hexdigest()[:8] == M['md5'][d], d
assert pos == len(raw)
used, nfiles = {}, 0
for f in sorted(set(glob.glob(f'{ROOT}/runs/**/sets*.json', recursive=True))):
    if f.startswith(OUT + '/'): continue
    rows = json.load(open(f))
    if not isinstance(rows, list): continue
    nfiles += 1
    for r in rows:
        if isinstance(r, list) and len(r) >= 4 and isinstance(r[2], list) and not str(r[0]).startswith('ood1k-'): used.setdefault(r[1], set()).update(int(i) for i in r[2])
INFO = {}
for d, idx in S.items():
    n = int(np.load(f'{ROOT}/data/npy/{d}.npy', mmap_mode='r').shape[0]); assert len(idx) == 500 and len(set(idx)) == 500 and idx == sorted(idx) and 0 <= idx[0] and idx[-1] < n, d
    assert not (set(idx) & used.get(d, set())), d
    INFO[d] = dict(total=n, used_on_server=len(used.get(d, ())), testd=500, never_in_any_recorded_split_pool=M['never'][d], used_only_by_earlier_detectors=M['topup'][d])
for t in TAGS:
    rows = [['testd-' + r[0][len('test2-'):], r[1], S[r[1]], r[3]] for r in json.load(open(f'{ROOT}/runs/e11/sets_{t}.json')) if r[0].startswith('test2-')]
    assert len({r[0] for r in rows}) == len(rows); p = f'{OUT}/sets_{t}.json'; assert not os.path.exists(p), p
    json.dump(rows, open(p, 'w')); print(t, [(r[0], len(r[2]), r[3]) for r in rows], flush=True)
json.dump(dict(files_scanned=nfiles, data=INFO), open(f'{OUT}/sets_info.json', 'w'), indent=1)
print('SX_T_SETS_DONE', nfiles, 'sets files scanned;', sum(len(v) for v in S.values()), 'testd images in', len(S), 'data files')
