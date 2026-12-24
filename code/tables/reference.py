# reference.py -- numbers and table bodies of Sections 6.2 and 6.3 and of Appendices O and P: average relative distance of real images, one threshold for several
#   denoisers, the input's own transposition distance and the reference part, other uses of the transposed images, reference distances made by other maps, the
#   nearest transposed image as the reference, the reference in CFS-kNN and in public encoders.  Input: results/reference, results/main, results/rv.
import os, re, sys, json
import numpy as np
from scipy.stats import rankdata, spearmanr
from paths import out, result
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; NAME = {'edmc10': 'CIFAR-10', 'l6svhn': 'SVHN', 'dpceleba': 'CelebA', 'in64': 'ImageNet-64', 'fmnist': 'FashionMNIST'}
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}; SMALL = [t for t in TAGS if t != 'in64']
M = []
def mac(n, v): assert re.fullmatch(r'[A-Za-z]+', n), n; assert n not in [m[0] for m in M], n; M.append((n, v))
f = lambda x, d: f'{x:.{d}f}'
def sg(x, d): s = f(abs(x), d); return ('$-$' if x < 0 and float(s) != 0 else '') + s
mean = lambda v: float(np.mean(v))
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
# ------------------------------------------------------------------ the confirmation images: where the distance alone falls short
D = json.load(open(result('main', 'testd_pairs.json'))); nat = [(t, s, *D[t][s]['full'], D[t][s]['fpr']) for t in TAGS for s in D[t] if 'synth' not in s and '__' not in s]; assert len(nat) == 38
hard = [p for p in nat if p[3] < 95]; easy = [p for p in nat if p[3] >= 95]; gain = lambda p: p[2] - p[3]
mac('akHardN', str(len(hard))); mac('akEasyN', str(len(easy))); mac('akHardMaxNone', f(max(p[3] for p in hard), 1)); mac('akEasyMinNone', f(min(p[3] for p in easy), 1))
for k, j in (('Trd', 2), ('None', 3), ('Knn', 5)): mac(f'akHard{k}', f(mean([p[j] for p in hard]), 1))
mac('akHardGain', f(mean([gain(p) for p in hard]), 1)); mac('akHardGainMin', f(min(gain(p) for p in hard), 1)); mac('akHardGainMax', f(max(gain(p) for p in hard), 1))
for k, j in (('Trd', 0), ('None', 1), ('Knn', 3)): mac(f'akHardFpr{k}', f(mean([p[6][j] for p in hard]), 1))
mac('akEasyGainMin', sg(min(gain(p) for p in easy), 1)); mac('akEasyGainMax', f(max(gain(p) for p in easy), 1))
print('hard pairs', [(p[0], p[1], round(p[3], 1), round(p[2], 1)) for p in hard]); assert all(p[0] in ('edmc10', 'in64') for p in hard)
mac('akHardCten', str(sum(p[0] == 'edmc10' for p in hard))); mac('akHardIn', str(sum(p[0] == 'in64' for p in hard)))
# ------------------------------------------------------------------ the average relative distance exp(-B_1)
Z = np.load(result('reference', 'score_parts.npz')); NM = {t: [] for t in TAGS}
for k in Z.files:
    p = k.split('|')
    if len(p) == 3 and p[1] not in NM[p[0]]: NM[p[0]].append(p[1])
isnat = lambda t, n: n.startswith('fresh-') and n != 'fresh-' + IDN[t] and '__' not in n and 'synth' not in n
rel = lambda t, n, a='f': np.exp(-(Z[f'{t}|{n}|A_{a}'] + Z[f'{t}|{n}|U_{a}'])); med = lambda v: float(np.median(v))
T = {**dict(np.load(result('reference', 'transformed_id.npz')))}
U = {t: dict(id=med(rel(t, 'fresh-' + IDN[t])), ood=[med(rel(t, n)) for n in NM[t] if isnat(t, n)], tr=med(T[f'{t}|transp|f']), hf=med(T[f'{t}|hflip|f']), idc=med(T[f'{t}|id|f'])) for t in TAGS}
for t in TAGS: assert abs(U[t]['id'] - U[t]['idc']) < 0.01, t
rng = lambda v: (f(min(v), 2), f(max(v), 2))
sm = [v for t in SMALL for v in U[t]['ood']]; mac('akUnitOodN', str(len(sm)))
for n, v in (('akUnitId', [U[t]['id'] for t in SMALL]), ('akUnitOod', sm), ('akUnitTr', [U[t]['tr'] for t in SMALL]), ('akUnitHf', [U[t]['hf'] for t in SMALL]), ('akUnitOodIn', U['in64']['ood'])): a, b = rng(v); mac(n + 'Lo', a); mac(n + 'Hi', b)
mac('akUnitIdIn', f(U['in64']['id'], 2)); mac('akUnitTrIn', f(U['in64']['tr'], 2)); print('unit', {t: {k: (np.round(v, 2).tolist() if isinstance(v, list) else round(v, 2)) for k, v in U[t].items()} for t in TAGS})
B = json.load(open(result('reference', 'bank_size.json'))); vo, vi = [], []
for t in SMALL:
    for N in B[t]: vi.append(B[t][N]['fresh-' + IDN[t]][0][0]); vo += [B[t][N][n][0][0] for n in B[t][N] if isnat(t, n)]
a, b = rng(vo); mac('akUnitBkOodLo', a); mac('akUnitBkOodHi', b); a, b = rng(vi); mac('akUnitBkIdLo', a); mac('akUnitBkIdHi', b)
raw = lambda t, n: med(np.exp(-Z[f'{t}|{n}|A_f'])); rc = [raw('dpceleba', n) for n in NM['dpceleba'] if isnat('dpceleba', n)]; a, b = rng(rc); mac('akRawCelebLo', a); mac('akRawCelebHi', b)
mac('akRawIdCten', f(raw('edmc10', 'fresh-cifar10_test'), 2)); mac('akRawIdSvhn', f(raw('l6svhn', 'fresh-svhn_test'), 2)); mac('akRawIdCeleb', f(raw('dpceleba', 'fresh-celeba_test'), 2)); assert max(rc) < min(raw('edmc10', 'fresh-cifar10_test'), raw('l6svhn', 'fresh-svhn_test'))
# ------------------------------------------------------------------ one threshold for all ID data sets: the ID images of every denoiser against the OOD images of every denoiser (val1: devall / sel, val2: fresh; calibration: the other ID split)
def logdist(t, n, g, ref):                                              # weighted mean of -log r (ref=False) or of -log(r / tau) (ref=True); g = 's': both descriptors, weighted by d_j
    if g == 's': d = Z[f'{t}|d']; return (d[0] * logdist(t, n, 'f', ref) + d[1] * logdist(t, n, 'z', ref)) / float(d.sum())
    v = Z[f'{t}|{n}|A_{g}']; return v + Z[f'{t}|{n}|U_{g}'] if ref else v
def pooled(TT, g, ref, split, cal):
    I, O = [], []
    for t in TT:
        a, b = 'fresh-' + IDN[t], 'devall-' + IDN[t]; it, ic = (a, b) if split == 'val2' else (b, a); c = float(np.median(logdist(t, ic, g, ref))) if cal else 0.0
        I.append(logdist(t, it, g, ref) - c); O.append([logdist(t, n, g, ref) - c for n in NM[t] if (isnat(t, n) if split == 'val2' else n.startswith('sel-'))])
    m = np.array([[mean([auc(I[i], o) for o in O[j]]) for j in range(len(TT))] for i in range(len(TT))]); return float(np.diag(m).mean()), float(m.mean())
PO = {(q, g, ref, sp, cal): pooled(TT, g, ref, sp, cal) for q, TT in (('five', TAGS), ('four', SMALL)) for g in 'fzs' for ref in (False, True) for sp in ('val1', 'val2') for cal in (False, True)}
for q, a in (('five', 'Five'), ('four', 'Four')):
    for g, b in (('f', 'F'), ('s', 'S')):
        for ref, c in ((False, 'No'), (True, 'Tr')): w_, p_ = PO[(q, g, ref, 'val2', False)]; mac(f'akPool{a}{b}{c}In', f(w_, 1)); mac(f'akPool{a}{b}{c}', f(p_, 1)); mac(f'akPool{a}{b}{c}Cal', f(PO[(q, g, ref, 'val2', True)][1], 1))
print('one threshold', {k: tuple(round(x, 2) for x in v) for k, v in PO.items() if k[1] == 's' and k[3] == 'val2'})
CUT = 0.9; fl = {t: (100 * float((np.exp(-logdist(t, 'fresh-' + IDN[t], 's', True)) > CUT).mean()), 100 * mean([float((np.exp(-logdist(t, n, 's', True)) > CUT).mean()) for n in NM[t] if isnat(t, n)])) for t in TAGS}
mac('akCut', f(CUT, 1)); mac('akCutIdLo', f(min(fl[t][0] for t in SMALL), 0)); mac('akCutIdHi', f(max(fl[t][0] for t in SMALL), 0)); mac('akCutOodLo', f(min(fl[t][1] for t in SMALL), 0)); mac('akCutOodHi', f(max(fl[t][1] for t in SMALL), 0)); mac('akCutIdIn', f(fl['in64'][0], 0)); mac('akCutOodIn', f(fl['in64'][1], 0)); print('flagged at', CUT, {t: tuple(round(x, 1) for x in v) for t, v in fl.items()})
rows = []
for g, en in (('f', 'Descriptor $f_1$'), ('z', 'Descriptor $f_2$'), ('s', '$f_1$ and $f_2$ (\\method)')):
    for ref, cal, e2 in ((False, False, 'distance alone'), (False, True, 'distance alone, calibrated on held-out ID images'), (True, False, 'relative distance')):
        rows.append((en) * (e2 == 'distance alone') + ' & ' + (e2) + ' & ' + ' & '.join(f(PO[(n, g, ref, sp, cal)][i], 1) for n in ('four', 'five') for sp in ('val1', 'val2') for i in (0, 1)) + '\\\\' + ('\\addlinespace[2pt]' if ref and g != 's' else ''))
open(out('supp_pool.tex'), 'w').write('% written by tables/reference.py from reference/score_parts.npz: AUROC with one threshold per denoiser | one threshold for all\n' + '\n'.join(rows) + '\\bottomrule\n')
# ------------------------------------------------------------------ Table 1 (main text): one symmetry at a time as the reference, and references that are not the image's own symmetry
MV = json.load(open(result('main', 'mv2.json'))); disc = {o: mean([MV['res'][t]['ori']['auroc'][i] for t in TAGS]) for i, o in enumerate(MV['ori'])}
FULL = [l for l in open(out('tab_unit.tex')) if '&' in l and not l.startswith('%')]; cells = lambda l: [re.sub(r'\\textbf\{([^}]*)\}', r'\1', c).replace('\\\\\\addlinespace[1.5pt]', '').replace('\\\\', '').strip() for c in l.split('&')]
ORD = [('transp', 'Transposition (\\method)'), ('rot270', 'Rotation by $270^{\\circ}$'), ('atransp', 'Anti-transposition'), ('rot90', 'Rotation by $90^{\\circ}$'), ('rot180', 'Rotation by $180^{\\circ}$'), ('vflip', 'Vertical flip'), ('hflip', 'Left--right flip')]
full = ['% written by tables/reference.py from main/mv2.json (discriminability, mean of the five ID data sets) and tab_unit.tex (AUROC; the full table is in the appendix)']
for i, (o, en) in enumerate(ORD):
    c = cells(FULL[i]); assert len(c) == 12, c; v = [c[8], c[9], c[11]]; b = (lambda x: r'\textbf{%s}' % x) if o == 'transp' else (lambda x: x)
    full.append(f'{b(en)} & {disc[o]:.1f} & {b(v[0])} & {b(v[1])} & {b(v[2])}\\\\' + ('\\addlinespace[1.5pt]' if o in ('rot90', 'vflip') else ''))
c = [x.strip() for x in FULL[8].replace('\\\\\\bottomrule', '').split('&')]; assert len(c) == 5, c
full += ['\\midrule', 'Transposition, shuffled among images' + ' & -- & \\nValShufOne & \\nValShufTwo & --\\\\', ('Distance to the 10th neighbor') + ' & -- & \\nValNnOne & \\nValNnTwo & --\\\\', '\\midrule', ('No reference (distance alone)') + f' & -- & {c[1]} & {c[2]} & {c[4]}\\\\\\bottomrule']
open(out('tab_unitm.tex'), 'w').write('\n'.join(full) + '\n')
mac('akDiscTr', f(disc['transp'], 1)); mac('akDiscHf', f(disc['hflip'], 1)); ax = [disc[o] for o in ('transp', 'rot270', 'atransp', 'rot90')]; mac('akDiscAxLo', f(min(ax), 1)); mac('akDiscAxHi', f(max(ax), 1)); mac('akDiscUdLo', f(min(disc['rot180'], disc['vflip']), 1)); mac('akDiscUdHi', f(max(disc['rot180'], disc['vflip']), 1))
SC = {t: json.load(open(result('rv', f'score_{t}.json')))['res'] for t in TAGS}
for n, k in (('FHf', 'f@U|hflip'), ('OutHf', 'out010|hflip')):
    for j, o in ((0, 'One'), (1, 'Two')): mac(f'ak{n}{o}', f(mean([SC[t][k]['unit'][j] for t in TAGS]), 2))
# ------------------------------------------------------------------ the mechanism: the input's own transposition distance
E = json.load(open(result('reference', 'per_pair.json'))); PR = E['pairs']; mac('akPairs', str(len(PR))); mac('akPairsOne', str(sum(p['split'] == 'val1' for p in PR))); mac('akPairsTwo', str(sum(p['split'] == 'val2' for p in PR)))
assert all(p['own'] > 0 for p in PR if p['split'] == 'val2'); mac('akOwnPosOne', str(sum(p['own'] > 0 for p in PR if p['split'] == 'val1'))); xg = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', open(out('numbers_add.tex')).read())); av = lambda n: abs(float(xg[n].replace('$-$', '-'))); mac('akRhoGeoLo', f(min(av('xgRhoTrLo'), av('xgRhoTrHi')), 2)); mac('akRhoGeoHi', f(max(av('xgRhoTrLo'), av('xgRhoTrHi')), 2))
own = np.array([p['own'] for p in PR]); ref = np.array([p['ref'] for p in PR]); rs = np.array([p['ref_self'] for p in PR]); mac('akSign', str(int((np.sign(own) == np.sign(ref)).sum())))
mac('akRhoPairs', f(float(spearmanr(own, rs)[0]), 2)); mac('akRhoPairsRaw', f(float(spearmanr(own, ref)[0]), 2))
r_id = [E['tag'][t]['rho_id']['fresh-' + IDN[t]]['t_st'] for t in TAGS]; mac('akRhoIdLo', f(min(r_id), 2)); mac('akRhoIdHi', f(max(r_id), 2)); mac('akRhoIdSecond', f(sorted(r_id)[1], 2)); print('per image rho', dict(zip(TAGS, r_id)))
BAD = {('edmc10', 'sel-aircraft_test'), ('edmc10', 'sel-pets_test'), ('edmc10', 'sel-stl10_test'), ('in64', 'sel-in64_aircraft_test'), ('in64', 'sel-in64_pets_test'), ('in64', 'sel-in64_stl10_test')}
isbad = lambda p: (p['tag'], p['set']) in BAD; bad = [p for p in PR if isbad(p)]; assert len(bad) == 6; assert all(p['trd'] < p['none'] for p in bad)
for t, n in (('edmc10', 'Cten'), ('in64', 'In')):
    v = sorted([p['own'] for p in PR if p['tag'] == t]); w = [p['own'] for p in bad if p['tag'] == t]; o = [p['own'] for p in PR if p['tag'] == t and not isbad(p)]; print(t, 'own of the losing sets', np.round(sorted(w), 2), 'smallest own of the others', round(min(o), 2)); assert max(w) < min(o); mac(f'akBadOwn{n}Lo', sg(min(w), 2)); mac(f'akBadOwn{n}Hi', sg(max(w), 2)); mac(f'akBadOwn{n}Next', f(min(o), 2))
five = lambda keep, k: mean([mean([p[k] for p in PR if p['tag'] == t and p['split'] == 'val1' and keep(p)]) for t in TAGS])
mac('akValAllGain', f(five(lambda p: True, 'trd') - five(lambda p: True, 'none'), 2)); mac('akValRestNone', f(five(lambda p: not isbad(p), 'none'), 2)); mac('akValRestTrd', f(five(lambda p: not isbad(p), 'trd'), 2)); mac('akValRestGain', f(five(lambda p: not isbad(p), 'trd') - five(lambda p: not isbad(p), 'none'), 1)); mac('akValRestN', str(sum(p['split'] == 'val1' and not isbad(p) for p in PR)))
mac('akGainTwo', f(mean([E['tag'][t]['forms']['trd'][1] - E['tag'][t]['forms']['none'][1] for t in TAGS]), 1)); mac('akBadLossMin', f(min(p['none'] - p['trd'] for p in bad), 1)); mac('akBadLossMax', f(max(p['none'] - p['trd'] for p in bad), 1)); mac('akOtherLoss', f(max(p['none'] - p['trd'] for p in PR if not isbad(p)), 2))
C = json.load(open(result('reference', 'classes.json')))['edmc10']['f']; pc = lambda x: f(100 * x, 0); mac('akClsAir', pc(C['aircraft']['share'])); mac('akClsPets', pc(C['pets']['share'])); mac('akClsStl', pc(C['stl10']['share'])); mac('akClsId', pc(C['id_test']['share'])); mac('akClsAirBase', pc(C['aircraft']['base'])); mac('akClsPetsBase', pc(C['pets']['base'])); mac('akClsStlBase', pc(C['stl10']['base']))
Ci = json.load(open(result('reference', 'classes.json')))['in64']['f']; mac('akClsPetsIn', pc(Ci['pets']['share'])); mac('akClsPetsInBase', pc(Ci['pets']['base']))
X = np.load(result('reference', 'per_image.npz')); g = lambda t, n, k: (X[f'{t}|{n}|sr'] if k == 'none' else X[f'{t}|{n}|sr'] + X[f'{t}|{n}|st']); FA = {}
for t, pre, n in (('edmc10', 'sel-', 'Cten'), ('in64', 'sel-in64_', 'In')):
    pos = [pre + s for s in ('aircraft_test', 'pets_test', 'stl10_test')]; neg = [pre + s for s in ('gtsrb_test', 'flowers102_test', 'eurosat', 'mnist_rgb32' if t == 'edmc10' else 'mnist_rgb', 'food101_test', 'sst2_test')]
    for k, q in (('none', 'None'), ('trd', 'Trd')): v = mean([auc(g(t, p, k), g(t, m, k)) for p in pos for m in neg]); FA[(t, k)] = v; mac(f'akFam{n}{q}', f(v, 1)); FA[(t, k, 'id')] = mean([auc(g(t, 'devall-' + IDN[t], k), g(t, m, k)) for m in neg])
print('familiar against unfamiliar', {k: round(v, 1) for k, v in FA.items()})
hv = lambda g_, w_: [100 * E['tag'][t]['half'][g_][w_] for t in TAGS]                                   # share of images with r < tau / 2 at the nearest train image
for g_, n in (('rho_f', 'F'), ('rho_z', 'Z')): mac(f'akHalfId{n}Lo', f(min(hv(g_, 'id')), 0)); mac(f'akHalfId{n}Hi', f(max(hv(g_, 'id')), 0)); mac(f'akHalfOod{n}Lo', f(min(hv(g_, 'ood')), 1)); mac(f'akHalfOod{n}Hi', f(max(hv(g_, 'ood')), 1))
qv = [E['tag'][t]['ratio']['q_f'][w_] for t in TAGS for w_ in ('id', 'ood')]; mac('akQFLo', f(min(qv), 1)); mac('akQFHi', f(max(qv), 1))
for t, n in zip(TAGS, ('Cten', 'Svhn', 'Celeb', 'In', 'Fm')): mac(f'akFlagId{n}', f(fl[t][0], 0)); mac(f'akFlagOod{n}', f(fl[t][1], 0))
exc = [(p['tag'], p['set']) for p in PR if np.sign(p['own']) != np.sign(p['ref'])]; print('sign exceptions', exc); assert sorted(exc) == [('edmc10', 'sel-aircraft_test'), ('l6svhn', 'sel-aircraft_test'), ('l6svhn', 'sel-sst2_test')]
for t, n in (('edmc10', 'Cten'), ('in64', 'In')): mac(f'akFam{n}IdNone', f(FA[(t, 'none', 'id')], 1)); mac(f'akFam{n}IdTrd', f(FA[(t, 'trd', 'id')], 1))
# ------------------------------------------------------------------ other uses of the transposed copies
F5 = lambda k: [mean([E['tag'][t]['forms'][k][j] for t in TAGS]) for j in (0, 1)]
for n, k in (('Llr', 'llr'), ('Own', 'dist+own'), ('Sum', 'none+llr'), ('RefOnly', 'ref_only'), ('OwnOnly', 'own_only')): a, b = F5(k); mac(f'akUse{n}One', f(a, 2)); mac(f'akUse{n}Two', f(b, 2))
# ------------------------------------------------------------------ references made by other maps of the pixels that keep the noise distribution (AK9)
RJ = {t: json.load(open(result('reference', f'maps_{t}.json'))) for t in TAGS}; RF = {t: RJ[t]['res'] for t in TAGS}; RD = {t: RJ[t]['disc'] for t in TAGS}; dsym = lambda t, o: MV['res'][t]['ori']['auroc'][MV['ori'].index(o)]
assert all(abs(RF[t]['transp'][v] - RF[t]['st_transp'][v]) < 0.02 and abs(RD[t]['transp'] - dsym(t, 'transp')) < 0.06 for t in TAGS for v in ('val1', 'val2'))
MP = [('st_transp', 'Transposition (\\method)'), ('quad', 'Quadrants exchanged'), ('patch', 'Patches shuffled'), ('pix', 'Pixels shuffled'), ('inv', 'Intensities inverted'), ('chan', 'Color channels exchanged$^{\\ddagger}$'), ('st_hflip', 'Left--right flip')]
dm = lambda t, k: dsym(t, k[3:]) if k.startswith('st_') else RD[t].get(k); m5 = lambda k, v: mean([RF[t][k][v] for t in TAGS if k in RF[t]]); rows = ['% written by tables/reference.py from reference/maps_*.json, reference/maps_*.json and main/mv2.json (discriminability of the symmetries)']
for k, en in MP:
    dd = [dm(t, k) for t in TAGS]; b = (lambda x: r'\textbf{%s}' % x) if k == 'st_transp' else (lambda x: x)
    rows.append(' & '.join([b(en)] + ['--' if x is None else f(x, 1) for x in dd] + [f(mean([x for x in dd if x is not None]), 1)] + ['--' if k not in RF[t] else f(RF[t][k]['val2'], 1) for t in TAGS] + [b(f(m5(k, 'val2'), 2)), b(f(m5(k, 'val1'), 2))]) + r'\\')
rows.append(r'\midrule ' + ' & '.join(['No reference'] + ['--'] * 6 + [f(RF[t]['none']['val2'], 1) for t in TAGS] + [f(m5('none', 'val2'), 2), f(m5('none', 'val1'), 2)]) + r'\\\bottomrule'); open(out('supp_maps.tex'), 'w').write('\n'.join(rows) + '\n')
n1, n2 = m5('none', 'val1'), m5('none', 'val2'); allm = ['st_' + o for o in MV['ori']] + ['quad', 'patch', 'inv', 'pix']; up = [k for k in allm if m5(k, 'val1') > n1 and m5(k, 'val2') > n2]; assert sorted(up) == ['st_atransp', 'st_rot270', 'st_rot90', 'st_transp'], up
four = [t for t in TAGS if t != 'fmnist']; m4 = lambda k, v: mean([RF[t][k][v] for t in four]); assert m4('chan', 'val1') < m4('none', 'val1') and m4('chan', 'val2') < m4('none', 'val2')
mac('akMapN', str(len(allm) + 1)); mac('akMapAxOneLo', f(min(m5(k, 'val1') for k in up), 2)); mac('akMapAxOneHi', f(max(m5(k, 'val1') for k in up), 2)); mac('akMapAxTwoLo', f(min(m5(k, 'val2') for k in up), 2)); mac('akMapAxTwoHi', f(max(m5(k, 'val2') for k in up), 2))
oth = ['quad', 'patch', 'inv', 'pix']; gt = [m5(k, 'val2') - n2 for k in oth]; go = [n1 - m5(k, 'val1') for k in oth]; assert min(gt) > 0 and min(go) > 0; mac('akMapOthTwoLo', f(min(gt), 1)); mac('akMapOthTwoHi', f(max(gt), 1)); mac('akMapOthOneLo', f(min(go), 1)); mac('akMapOthOneHi', f(max(go), 1)); mac('akMapPixGain', f(m5('pix', 'val2') - n2, 1))
mac('akMapChanOne', f(m4('chan', 'val1'), 2)); mac('akMapChanTwo', f(m4('chan', 'val2'), 2)); mac('akMapChanNoOne', f(m4('none', 'val1'), 2)); mac('akMapChanNoTwo', f(m4('none', 'val2'), 2)); mac('akMapPixDisc', f(min(RD[t]['pix'] for t in TAGS), 1))
for t, n in (('edmc10', 'Cten'), ('l6svhn', 'Svhn'), ('in64', 'In')): ks = ['st_' + o for o in MV['ori']] + ['quad', 'patch', 'inv', 'chan']; mac(f'akMapRho{n}', f(float(spearmanr([dm(t, k) for k in ks], [RF[t][k]['val2'] for k in ks])[0]), 2))
mrel = lambda k: [RJ[t]['rel'][n][k] for t in SMALL for n in RJ[t]['rel'] if isnat(t, n) and k in RJ[t]['rel'][n]]
for k, n in (('transp', 'Tr'), ('quad', 'Quad'), ('patch', 'Patch'), ('inv', 'Inv'), ('pix', 'Pix'), ('chan', 'Chan')): v = mrel(k); mac(f'akMapRel{n}Lo', f(min(v), 2)); mac(f'akMapRel{n}Hi', f(max(v), 2))
print('maps', {k: (round(m5(k, 'val1'), 2), round(m5(k, 'val2'), 2)) for k in allm}, 'relative distances of OOD sets', {k: (round(min(mrel(k)), 2), round(max(mrel(k)), 2)) for k in ('transp', 'quad', 'patch', 'inv', 'pix', 'chan')})
# ------------------------------------------------------------------ further statements of the text
h1 = [p for p in PR if p['split'] == 'val1' and p['none'] < 95]; assert all(p in h1 for p in bad); mac('akHardOneN', str(len(h1))); mac('akHardOneNone', f(mean([p['none'] for p in h1]), 1)); mac('akHardOneTrd', f(mean([p['trd'] for p in h1]), 1))      # val1: the pairs with the distance alone below 95 %
bg = [p for p in PR if abs(p['trd'] - p['none']) > 0.5]; mac('akBigN', str(len(bg))); mac('akBigOk', str(sum(np.sign(p['trd'] - p['none']) == np.sign(p['own']) for p in bg)))      # pairs whose AUROC changes, and those that change in the direction of the input's own separation
fg = [p['trd'] - p['none'] for p in PR if p['split'] == 'val1' and p['tag'] in ('edmc10', 'in64') and ('caltech101' in p['set'] or 'imagenette' in p['set'])]; assert min(fg) > 0 and len(fg) == 3; mac('akFamGainLo', f(min(fg), 1)); mac('akFamGainHi', f(max(fg), 1))      # sets that also show ID classes and gain
one = {t: (100 * float((np.exp(-logdist(t, 'fresh-' + IDN[t], 's', True)) > 1).mean()), 100 * mean([float((np.exp(-logdist(t, n, 's', True)) > 1).mean()) for n in NM[t] if isnat(t, n)])) for t in TAGS}
mac('akOneIdLo', f(min(one[t][0] for t in SMALL), 0)); mac('akOneIdHi', f(max(one[t][0] for t in SMALL), 0)); mac('akOneOodLo', f(min(one[t][1] for t in SMALL), 0)); mac('akOneOodHi', f(max(one[t][1] for t in SMALL), 0))      # shares beyond a relative distance of 1
def beyond(g):                                                       # natural val2 sets whose median lies beyond that of the transposed ID test images
    c = 0
    for t in TAGS:
        d = Z[f'{t}|d']; tr = med(T[f'{t}|transp|{g}']) if g != 's' else med(np.exp((d[0] * np.log(T[f'{t}|transp|f']) + d[1] * np.log(T[f'{t}|transp|z'])) / d.sum())); c += sum(med(np.exp(-logdist(t, n, g, True))) > tr for n in NM[t] if isnat(t, n))
    return c
mac('akBeyondF', str(beyond('f'))); mac('akBeyondZ', str(beyond('z'))); mac('akBeyondS', str(beyond('s')))
sb = {t: {n: max(B[t][N][n][0][0] for N in B[t]) - min(B[t][N][n][0][0] for N in B[t]) for n in B[t]['500'] if isnat(t, n) or n == 'fresh-' + IDN[t]} for t in SMALL}; si = [sb[t]['fresh-' + IDN[t]] for t in SMALL]; so = [v for t in SMALL for n, v in sb[t].items() if isnat(t, n)]
mac('akBkShIdLo', f(min(si), 2)); mac('akBkShIdHi', f(max(si), 2)); mac('akBkShOodLo', f(min(so), 2)); mac('akBkShOodHi', f(max(so), 2)); assert max(so) < max(si)      # how far the medians move from 500 bank images to all
SR = json.load(open(result('main', 'sum_tra.json')))['test2']['rows']; sv = [SR[k]['ids'][1] for k in ('o:hflip', 'o:vflip', 'o:rot180')]; assert max(sv) < SR['no orbit']['ids'][1]; mac('akSvLo', f(min(sv), 1)); mac('akSvHi', f(max(sv), 1))      # SVHN, test images: the symmetries that are hard to tell apart
NT = {t: json.load(open(result('reference', f'nearest_transposed_{t}.json'))) for t in TAGS}; sh = lambda k: [100 * NT[t]['share'][k]['test'] for t in TAGS]; mac('akNearPixLo', f(min(sh('pix_full')), 1)); mac('akNearPixHi', f(max(sh('pix_full')), 1)); mac('akNearFLo', f(min(sh('f')), 1)); mac('akNearFHi', f(max(sh('f')), 1)); mac('akNearZLo', f(min(sh('z')), 1)); mac('akNearZHi', f(max(sh('z')), 1))      # AK10: the nearest transposed image is the copy of the nearest image
for v, n in (('val1', 'One'), ('val2', 'Two')): mac(f'akNear{n}', f(mean([NT[t]['auroc']['nearest'][v] for t in TAGS]), 2)); assert abs(mean([NT[t]['auroc']['own'][v] for t in TAGS]) - m5('st_transp', v)) < 0.02
print('hard val1', len(h1), 'changed', len(bg), 'beyond 1', {t: tuple(round(x, 1) for x in v) for t, v in one.items()}, 'nearest', sh('pix_full'), sh('f'), sh('z'))
# ------------------------------------------------------------------ the reference inside CFS-kNN (AK7): each of the ten neighbour distances divided by the transposition distance of that neighbour
PL = {t: json.load(open(result('reference', f'cfs_knn_{t}.json')))['res'] for t in TAGS if os.path.exists(result('reference', f'cfs_knn_{t}.json'))}
if len(PL) == 5:
    for k, a in (('none', 'No'), ('transp', 'Tr'), ('hflip', 'Hf')):
        for s_, o in (('val1', 'One'), ('val2', 'Two')): mac(f'akPlug{a}{o}', f(mean([PL[t][k][s_] for t in TAGS]), 2))
    pw = [(t, n, PL[t]['transp'][v][n] - PL[t]['none'][v][n]) for t in TAGS for v in ('v1', 'v2') for n in PL[t]['none'][v]]; air = {t: PL[t]['none']['v1'][n] - PL[t]['transp']['v1'][n] for t, n in (('edmc10', 'sel-aircraft_test'), ('in64', 'sel-in64_aircraft_test'))}; mac('akPlugAirCten', f(air['edmc10'], 1)); mac('akPlugAirIn', f(air['in64'], 1)); mac('akPlugPairs', str(len(pw))); mac('akPlugUp', str(sum(x[2] > 0 for x in pw))); mac('akPlugGainTwo', f(mean([PL[t]['transp']['val2'] - PL[t]['none']['val2'] for t in TAGS]), 1)); print('plug', {t: {k: (round(PL[t][k]['val1'], 2), round(PL[t][k]['val2'], 2)) for k in PL[t]} for t in TAGS}, 'pairs raised', sum(x[2] > 0 for x in pw), 'of', len(pw), 'lowest', sorted(pw, key=lambda x: x[2])[:5])
else: print('no plug results yet', list(PL))
# ------------------------------------------------------------------ public encoders
EN = {}
for e, n in (('dinov2', 'Dino'), ('clip', 'Clip'), ('vgg', 'Vgg')):
    q = result('reference', f'encoder_{e}.json')
    if not os.path.exists(q): print('no', q); continue
    R = json.load(open(q)); EN[e] = R
    for k, a in (('none', 'No'), ('transp', 'Tr'), ('hflip', 'Hf')):
        for s, o in (('val1', 'One'), ('val2', 'Two')): mac(f'akEnc{n}{a}{o}', f(mean([R[t]['res'][k][s] for t in TAGS]), 2))
W = json.load(open(result('reference', 'encoder_own_dinov2.json'))); v = [W[t][n]['auc'] for t in TAGS for n in W[t] if n != 'fresh-' + IDN[t]]; mac('akEncOwnN', str(sum(x > 50 for x in v))); mac('akEncOwnAll', str(len(v))); print('encoder own', {t: round(mean([W[t][n]['auc'] for n in W[t] if n != 'fresh-' + IDN[t]]), 1) for t in TAGS})
ET = {}
for e, n in (('dinov2', 'Dino'), ('clip', 'Clip')):
    q = result('reference', f'encoder_test_{e}.json')
    if not os.path.exists(q): print('no', q); continue
    R = json.load(open(q)); KS = ['k1', 'k5', 'k10', 'k50', 'k100', 'k200', 'all']; tab = {k: [mean([R[t]['sets'][s][k][0] for s in R[t]['nat']]) for t in TAGS] for k in KS}; fp = {k: mean([mean([R[t]['sets'][s][k][1] for s in R[t]['nat']]) for t in TAGS]) for k in KS}
    best = max(KS[:-1], key=lambda k: mean(tab[k])); ET[e] = (tab, fp, best, {k: mean([R[t]['sets'][s][k][0] for t in TAGS for s in R[t]['sets'] if s.endswith('__vflip')]) for k in KS}); mac(f'akTest{n}', f(mean(tab[best]), 1)); mac(f'akTest{n}K', best[1:]); mac(f'akTest{n}All', f(mean(tab['all']), 1)); mac(f'akTest{n}Min', f(min(mean(tab[k]) for k in KS[:-1]), 1))
    for t, a in zip(TAGS, ('Cten', 'Svhn', 'Celeb', 'In', 'Fm')): mac(f'akTest{n}{a}', f(tab[best][TAGS.index(t)], 1))
    print('test', e, {k: [round(x, 2) for x in v] + [round(mean(v), 2)] for k, v in tab.items()}, 'FPR', {k: round(x, 1) for k, x in fp.items()}, 'best', best)
if 'dinov2' in ET:
    tab, fp, best, vf = ET['dinov2']; ST = json.load(open(result('main', 'sum_tra.json')))['test2']['ours']
    r1 = ' & '.join(f(x, 1) for x in tab[best] + [mean(tab[best]), vf[best], fp[best]])
    open(out('tab_main_ext.tex'), 'w').write('% written by tables/reference.py from reference/encoder_test_dinov2.json (test images; the best k on these images)\n' + ('Nearest neighbor on DINOv2 features (external data)') + ' & ' + r1 + ' & 1 & --\\\\\\bottomrule\n')
# ------------------------------------------------------------------ tables of the appendix
head = lambda what: f'% written by tables/reference.py from {what} (do not edit by hand)\n'
bk = lambda t: {'500': '500', '5000': '5{,}000', '10000': '10{,}000', '50000': '50{,}000'}
rows = []
for a, en in (('f', 'Descriptor $f_1$'), ('z', 'Descriptor $f_2$')):
    rows.append('\\multicolumn{8}{@{}l}{\\emph{' + en + '}}\\\\')
    for t in TAGS:
        o = [med(rel(t, n, a)) for n in NM[t] if isnat(t, n)]; rows.append(f'\\quad {NAME[t]} & ' + ' & '.join(f(med(T[f"{t}|{k}|{a}"]), 2) for k in ('id', 'hflip', 'rot180', 'vflip', 'transp')) + f' & {f(min(o), 2)}--{f(max(o), 2)} & {len(o)}\\\\')
open(out('supp_unitval.tex'), 'w').write(head('reference/transformed_id.npz and figx2.npz') + '\n'.join(rows) + '\n')
rows = []
for t in TAGS:
    c = []
    for N in sorted(B[t], key=int): o = [B[t][N][n][0][0] for n in B[t][N] if isnat(t, n)]; c.append(f'{f(B[t][N]["fresh-" + IDN[t]][0][0], 2)} & {f(min(o), 2)}--{f(max(o), 2)}')
    assert len(c) == 3, t; rows.append(NAME[t] + ' & ' + ' & '.join(c) + '\\\\')
open(out('supp_unitbank.tex'), 'w').write(head('reference/bank_size.json') + '\n'.join(rows) + '\n')
rows = []
for t in TAGS + [None]:
    q = [p for p in PR if t is None or p['tag'] == t]; o_ = np.array([p['own'] for p in q]); r_ = np.array([p['ref'] for p in q]); z_ = np.array([p['ref_self'] for p in q]); n1 = [p for p in q if p['split'] == 'val1']; n2 = [p for p in q if p['split'] == 'val2']
    rows.append(('\\midrule ' if t is None else '') + ('All' if t is None else NAME[t]) + f' & {sum(p["own"] > 0 for p in n1)}/{len(n1)} & {sum(p["own"] > 0 for p in n2)}/{len(n2)} & {int((np.sign(o_) == np.sign(r_)).sum())}/{len(q)} & {sg(float(spearmanr(o_, z_)[0]), 2)} & {sg(float(spearmanr(o_, r_)[0]), 2)} & ' + ('--' if t is None else f(E['tag'][t]['rho_id']['fresh-' + IDN[t]]['t_st'], 2)) + '\\\\')
open(out('supp_mech.tex'), 'w').write(head('reference/per_pair.json') + '\n'.join(rows) + '\n')
SHOW = {'aircraft_test': 'FGVC-Aircraft', 'pets_test': 'Oxford-IIIT Pets', 'stl10_test': 'STL-10'}; CL = json.load(open(result('reference', 'classes.json'))); rows = []
for t in ('edmc10', 'in64'):
    for s_ in ('aircraft_test', 'pets_test', 'stl10_test'):
        p = [p for p in bad if p['tag'] == t and p['set'].endswith(s_)][0]; k = {'aircraft_test': 'aircraft', 'pets_test': 'pets', 'stl10_test': 'stl10'}[s_]; c = CL[t]['f'].get(k)
        rows.append(f'{NAME[t]} & {SHOW[s_]} & {f(p["none"], 1)} & {f(p["trd"], 1)} & {sg(p["own"], 2)} & ' + (f'{100 * c["share"]:.0f} ({100 * c["base"]:.0f})' if c and c['base'] > 0.01 else f'{100 * c["share"]:.0f} ({100 * c["base"]:.1f})' if c else '--') + '\\\\' + ('\\addlinespace[2pt]' if (t, s_) == ('edmc10', 'stl10_test') else ''))
open(out('supp_lose.tex'), 'w').write(head('reference/per_pair.json and cls.json') + '\n'.join(rows) + '\n')
rows = []
for k, en in (('none', 'Distance to the training images (no reference)'), ('trd', '\\quad divided by the reference distance (\\method)'), ('llr', 'Distances to the two banks compared'), ('none+llr', '\\quad plus the distance to the training images'), ('own_only', "Input's own transposition distance"), ('dist+own', '\\quad as the reference of the distance'), ('ref_only', 'Reference part alone')):
    a, b = F5(k); rows.append(en + f' & {f(a, 2)} & {f(b, 2)} & ' + ' & '.join(f(E['tag'][t]['forms'][k][1], 1) for t in TAGS) + '\\\\')
open(out('supp_uses.tex'), 'w').write(head('reference/per_pair.json') + '\n'.join(rows) + '\n')
VIEW = (('none', 'none'), ('transp', 'transposition'), ('hflip', 'left--right flip'))
if len(PL) == 5:
    rows = [en + ' & ' + ' & '.join(f(PL[t][k][v], 1) for t in TAGS for v in ('val1', 'val2')) + f' & {f(mean([PL[t][k]["val1"] for t in TAGS]), 2)} & {f(mean([PL[t][k]["val2"] for t in TAGS]), 2)}\\\\' for k, en in VIEW]
    open(out('supp_plug.tex'), 'w').write(head('reference/cfs_knn_*.json') + '\n'.join(rows) + '\n')
ENAME = {'dinov2': 'DINOv2 ViT-B/14', 'clip': 'CLIP ViT-L/14', 'vgg': 'VGG-16'}; rows = []
for e in ('vgg', 'clip', 'dinov2'):
    if e not in EN: continue
    W_ = json.load(open(result('reference', f'encoder_own_{e}.json'))); npos = sum(W_[t][n]['auc'] > 50 for t in TAGS for n in W_[t] if n != 'fresh-' + IDN[t])
    rows.append(('\\midrule ' if rows else '') + '\\multicolumn{14}{@{}l}{\\emph{' + ENAME[e] + '} ' + f'(OOD images move less when transposed: {npos} of the 38 pairs of val2)' + '}\\\\'); mac('akEncOwn' + {'dinov2': 'Dino', 'clip': 'Clip', 'vgg': 'Vgg'}[e], str(npos))
    for k, en in VIEW + (('rot180', 'rotation by $180^{\\circ}$'), ('vflip', 'vertical flip'), ('shuf', 'transposition, shuffled')):
        g_ = lambda t, v: EN[e][t]['res'][k][v] if k != 'shuf' else mean([EN[e][t]['res'][f'shuf{i}'][v] for i in range(5)]); dc = [EN[e][t]['disc'][k] for t in TAGS] if k in EN[e]['edmc10']['disc'] else None
        rows.append('\\quad ' + en + ' & ' + (f(mean(dc), 1) if dc else '--') + ' & ' + ' & '.join(f(g_(t, v), 1) for t in TAGS for v in ('val1', 'val2')) + f' & {f(mean([g_(t, "val1") for t in TAGS]), 2)} & {f(mean([g_(t, "val2") for t in TAGS]), 2)}\\\\')
open(out('supp_enc.tex'), 'w').write(head('reference/encoder_*.json, encown_*.json') + '\n'.join(rows) + '\n')
rows = []
for e in ('dinov2', 'clip'):
    if e not in ET: continue
    tab, fp, best, vf = ET[e]; rows.append(('\\midrule ' if rows else '') + '\\multicolumn{9}{@{}l}{\\emph{' + ENAME[e] + '}}\\\\')
    for k in KS: rows.append('\\quad ' + (f'$k={k[1:]}$' if k != 'all' else 'all, weights of \\cref{eq:B}') + ' & ' + ' & '.join(f(x, 1) for x in tab[k]) + f' & {f(mean(tab[k]), 1)} & {f(vf[k], 1)} & {f(fp[k], 1)}\\\\')
rows.append('\\midrule \\method & ' + ' & '.join(f(x, 1) for x in ST['ids'] + [ST['mean'], ST['vflip_mean'], ST['fpr_mean']]) + '\\\\')
open(out('supp_enctest.tex'), 'w').write(head('reference/encoder_test_*.json and main/sum_tra.json') + '\n'.join(rows) + '\n')
# DINOv2: pairs of val2 on which OOD images move less than ID images when transposed, and yet the reference lowers the AUROC by more than 0.5 points
W_ = json.load(open(result('reference', 'encoder_own_dinov2.json'))); dn = [EN['dinov2'][t]['res']['transp']['v2'][n] - EN['dinov2'][t]['res']['none']['v2'][n] for t in TAGS for n in W_[t] if n != 'fresh-' + IDN[t] and W_[t][n]['auc'] > 50]; lo_ = [-x for x in dn if x < -0.5]; mac('akDinoLose', str(len(lo_))); mac('akDinoLoseLo', f(min(lo_), 1)); mac('akDinoLoseHi', f(max(lo_), 1))
# lead of the method over CFS-kNN, bank of 5,000
for v, n in (('val1', 'One'), ('val2', 'Two')): mac(f'akLead{n}', f(m5('st_transp', v) - mean([PL[t]['none'][v] for t in TAGS]), 1))
open(out('numbers_ak.tex'), 'w').write('% written by tables/reference.py from reference/* and main/testd_pairs.json (do not edit by hand)\n' + ''.join(f'\\newcommand{{\\{n}}}{{{v}}}\n' for n, v in M))
for n, v in M: print(n, v, end=' | ')
print()
