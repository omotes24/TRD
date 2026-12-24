# addenda.py -- the final numbers.tex (from the numbers of main_results.py and other_denoisers.py), the final form of three tables, and the tables of the later analyses:
#   effect of the reference distance per ID dataset, defect of the denoiser outputs, EigenScore with more repetitions, CFS-kNN to TRD in single steps, 20 pairs with
#   OOD datasets not used before, the OOD sets of val1, the benchmark of published tables, the two readout rules.  Input: results/addenda, results/main.
import json, os, re
from paths import OUT, STAGE, load, out, result, revise


def write(name, text): open(out(name), 'w').write(revise(text))


# ---------------------------------------------------------------- numbers
COMMA = {'xDitNid', 'xDitNoodMin', 'xDitNoodMax', 'xEdmN'}
DROP = re.compile(r'^(x(Ab|Ac)\w+Verdict\w+|xAc\w+SameU|xAcCatText|xAcCatMain)$')
lines, seen = [], set()
for f in ('numbers_main.tex', 'numbers2.tex'):
    for l in open(os.path.join(STAGE, f)).read().split('\n'):
        m = re.match(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', l)
        if not m:
            lines.append(l); continue
        name, val = m.group(1), m.group(2)
        assert name not in seen, name; seen.add(name)
        if name in COMMA: assert re.fullmatch(r'\d{4,6}', val), (name, val); val = '{:,}'.format(int(val))          # counts of images: 5160 -> 5,160
        elif DROP.match(name): continue
        lines.append('\\newcommand{\\%s}{%s}' % (name, val))
src_val = {}
for f in ('numbers_main.tex', 'numbers2.tex'):
    for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{(.*)\}', open(os.path.join(STAGE, f)).read()): src_val[m.group(1)] = m.group(2)
assert (src_val['xGenModels'], src_val['xGenUnitHelps'], src_val['xGenCfsRun'], src_val['xGenCfsAbove'], src_val['xGenModelsAll'], src_val['xGenUnitHelpsAll']) == ('7', '6', '6', '4', '10', '8')   # written as words in the text: seven further denoisers, six of the seven, four of the six; ten, eight
assert src_val['nUtRatioCfs'] == '3'          # the appendix says 'about one third of that of CFS'
# derived macros (differences of two stored values, to their printed precision)
DERIVED = {'nValGainOne': '%.2f' % (float(src_val['nValTrOne']) - float(src_val['nValNoneOne'])),       # gain of the unit on val1
           'nValGainTwo': '%.2f' % (float(src_val['nValTrTwo']) - float(src_val['nValNoneTwo'])),       # gain of the unit on val2
           # confirmation pairs with images used before: the natural pairs that are not fresh, the V-flip pair of CIFAR-10 (its ID images) and the eight synthetic pairs
           'nConfReusedNat': str(38 - int(src_val['nConfFreshPairs'])), 'nConfReusedPairs': str(38 - int(src_val['nConfFreshPairs']) + 1 + 8)}
for k, v in DERIVED.items():
    assert k not in seen; seen.add(k); lines.append('\\newcommand{\\%s}{%s}' % (k, v))
open(out('numbers.tex'), 'w').write('% written by tables/addenda.py from the stored results\n' + '\n'.join(lines) + '\n')
n_files = 0
for b in ('tab_ctrl.tex', 'tab_gen.tex', 'tab_main.tex', 'tab_unit.tex'):
    s = open(os.path.join(STAGE, b)).read()
    if b == 'tab_gen.tex':          # the resolution goes with the model, the dagger (corrected readout rule) with the DDPM models; shorter labels so that the table fits one column
        rows = []
        for l in s.strip().split('\n'):
            f = l.split(' & '); m = re.match(r'^(.*?) (\d+)(\$\^\{\\dagger\}\$)?$', f[1]) if f[1].strip() else None
            if m:
                f[1] = m.group(1)
                if f[0].strip(): f[0] = f[0] + ', ' + m.group(2) + (m.group(3) or '')
                else: assert (m.group(3) is not None) == cur_dag, l
                if f[0].strip(): cur_dag = m.group(3) is not None
            f[2] = f[2].replace(' categories', ' cat.')
            rows.append(' & '.join(f))
        s = '\n'.join(rows) + '\n'; assert s.count('dagger') == 1 and 'DDPM, 256$^{\\dagger}$' in s, s
        s = s.replace('DDPM, 256$^{\\dagger}$', 'DDPM, 256$^{\\star}$')          # the dagger marks the best prior value in Table 1: another symbol for the readout rule
    if b == 'tab_main.tex':         # one more row in the confirmation block: TRD without the unit (main/testd.json), so that the table shows what the unit adds
        nu = load('main', 'testd.json')['rows']['no unit']; ls = s.split('\n')
        i = [k for k, l in enumerate(ls) if l.startswith('\\textbf{\\method{} (ours)}')]; assert len(i) == 1 and ls[i[0] - 1].startswith('CFS-kNN & '), i
        tail = ls[i[0]].split(' & ')[-2:]; tail[1] = tail[1].replace('\\midrule', ''); assert tail[0].startswith('0.') and tail[1].startswith('0.0020'), tail
        row = ' & '.join(['\\method{} without the unit'] + ['%.1f' % v for v in nu['ids']] + ['%.1f' % nu['mean'], '%.1f' % nu['vflip_mean'], '%.1f' % nu['fpr_mean'], tail[0], tail[1].rstrip('\\') + '\\\\'])
        assert '%.1f' % nu['mean'] == src_val['nNoUnitD'] and '%.1f' % nu['fpr_mean'] == src_val['nNoUnitFprD'], row
        ls.insert(i[0], row); s = '\n'.join(ls)
    if b == 'tab_unit.tex':         # the pairs are named by letters (numbers would read as counts)
        for a, r in ((' & 4 & ', ' & D & '), (' & 3 & ', ' & C & '), (' & 2 & ', ' & B & '), (' & 1 & ', ' & A & ')):
            assert s.count(a) in (1, 2), (a, s.count(a)); s = s.replace(a, r)
    if b == 'tab_unit.tex':         # the geometric means over two subsets of the symmetries go to the appendix (supp_unit_geo.tex)
        ls = s.split('\n'); geo = [l for l in ls if 'The four axis-swapping symmetries (geometric mean)' in l or 'The three rotations (geometric mean)' in l]; assert len(geo) == 2
        s = '\n'.join(l for l in ls if l not in geo)
        write('supp_unit_geo.tex', '\n'.join(g.replace('\\multicolumn{7}{@{}l}', '\\multicolumn{1}{@{}l}') for g in geo) + '\n')
    write(b, s); n_files += 1
# ---------------------------------------------------------------- the unit per ID dataset on val1 and val2 (main/devslim.json): supp_perid.tex
DV = load('main', 'devslim.json')['res']; NO, TR = DV['none|fz'], DV['e:transp|fz']
IDN = ['CIFAR-10', 'SVHN', 'CelebA', 'ImageNet-64', 'FashionMNIST']; SUF = ['Cten', 'Svhn', 'Celeb', 'In', 'Fm']
L = ['% written by tables/addenda.py from main/devslim.json: mean AUROC (%) over the natural OOD sets of val1 and val2, bank of 5,000 training images, noise seed 0']
for i, nm in enumerate(IDN):
    assert '%.2f' % NO['id1'][i] == src_val['nValOneNone' + SUF[i]] and '%.2f' % TR['id1'][i] == src_val['nValOneTr' + SUF[i]], nm
    L.append('%s & %.2f & %.2f & $%+.2f$ & %.2f & %.2f & $%+.2f$\\\\' % (nm, NO['id1'][i], TR['id1'][i], TR['id1'][i] - NO['id1'][i], NO['id2'][i], TR['id2'][i], TR['id2'][i] - NO['id2'][i]))
assert '%.2f' % NO['v1'] == src_val['nValNoneOne'] and '%.2f' % TR['v2'] == src_val['nValTrTwo']
L.append('\\midrule Mean & %.2f & %.2f & $%+.2f$ & %.2f & %.2f & $%+.2f$\\\\\\bottomrule' % (NO['v1'], TR['v1'], TR['v1'] - NO['v1'], NO['v2'], TR['v2'], TR['v2'] - NO['v2']))
write('supp_perid.tex', '\n'.join(L).replace('$-', '${-}') + '\n'); n_files += 1
# ---------------------------------------------------------------- defect of the outputs of the trained denoisers (main/eqsum.json): supp_eq.tex
EQ = load('main', 'eqsum.json'); assert EQ['ori'] == ['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp']
ORD = [5, 2, 6, 0, 1, 4, 3]         # the order of the symmetries in the table of the main text: transposition, rotation by 270, anti-transposition, rotation by 90, rotation by 180, vertical flip, horizontal flip
NAME = [('edmc10', 'CIFAR-10'), ('l6svhn', 'SVHN'), ('dpceleba', 'CelebA'), ('in64', 'ImageNet-64'), ('fmnist', 'FashionMNIST')]
L = ['% written by tables/addenda.py from main/eqsum.json: median over 2,000 training images of |H^T D(Hy) - D(y)| / |D(y) - y|; last two columns: rank correlation of the log defect under the transposition with tau_f and tau_z']
rf, rz, hf = [], [], {}
for sg, lab in (('0.2512', '0.25'), ('0.01', '0.01')):
    for t, nm in NAME:
        r = EQ['res'][t]; assert r['n'] == 2000; q = r['sig'][sg]
        L.append(' & '.join([nm if True else '', lab] + ['%.3f' % q['rel'][i] for i in ORD] + [('$%+.2f$' % q['tf'][5]).replace('-', '{-}'), ('$%+.2f$' % q['tz'][5]).replace('-', '{-}')]) + '\\\\')
        rf.append(q['tf'][5]); rz.append(q['tz'][5]); hf.setdefault(sg, []).append((q['rel'][5], q['rel'][3]))
    L[-1] += '\\addlinespace[2pt]' if sg == '0.2512' else '\\bottomrule'
write('supp_eq.tex', '\n'.join(L) + '\n'); n_files += 1
# the numbers quoted in the text of the appendix must agree with the table
assert '%.3f' % min(a for a, b in hf['0.2512']) == src_val['nEqTrMin'] and '%.3f' % max(a for a, b in hf['0.2512']) == src_val['nEqTrMax'], (hf, src_val['nEqTrMin'], src_val['nEqTrMax'])
assert '%.2f' % min(a / b for a, b in hf['0.2512']) == src_val['nEqTrHfMin'] and '%.2f' % max(a / b for a, b in hf['0.2512']) == src_val['nEqTrHfMax']
assert '%.2f' % min(a / b for a, b in hf['0.01']) == src_val['nEqLowTrHfMin'] and '%.2f' % max(a / b for a, b in hf['0.01']) == src_val['nEqLowTrHfMax']
extra = {'nEqLowTrMin': '%.2f' % min(a for a, b in hf['0.01']), 'nEqLowTrMax': '%.2f' % max(a for a, b in hf['0.01']), 'nEqHfLo': '%.2f' % min(b for a, b in hf['0.2512']), 'nEqHfHi': '%.2f' % max(b for a, b in hf['0.2512']),
         'nEqRhoFMin': ('$%+.2f$' % min(rf)).replace('+', ''), 'nEqRhoFMax': ('$%+.2f$' % max(rf)).replace('+', ''), 'nEqRhoZMin': ('$%+.2f$' % min(rz)).replace('+', ''), 'nEqRhoZMax': ('$%+.2f$' % max(rz)).replace('+', '')}
with open(os.path.join(OUT, 'numbers.tex'), 'a') as fh:
    for k, v in extra.items(): fh.write('\\newcommand{\\%s}{%s}\n' % (k, v))
# ---------------------------------------------------------------- EigenScore with 2 and with 20 repetitions (addenda/ad_eval.json)
AD = load('addenda', 'ad_eval.json'); ad = {}
for tag, key in (('Two', 'I2'), ('Twenty', 'I20')):
    r = AD['runs'][key]; assert r['seeds'] == ([0, 1, 2] if key == 'I2' else [0]) and all(v['nfe'] == (180 if key == 'I2' else 1800) for v in r['per_seed'].values())
    for nm, k in (('Svhn', 'svhn'), ('Chund', 'cifar100'), ('Celeb', 'celeba')): ad['nAd%s%s' % (tag, nm)] = '%.1f' % r['mean'][k]
    ad['nAd%sMean' % tag] = '%.1f' % r['mean3']
for nm, k in (('Svhn', 'svhn'), ('Chund', 'cifar100'), ('Celeb', 'celeba')): ad['nAdPub%s' % nm] = '%.1f' % AD['published_I20'][k]
assert AD['runs']['I20']['mean3'] - AD['runs']['I2']['mean3'] < 3          # the registered threshold: with 20 repetitions the mean of the three pairs is not more than 3 points higher
with open(os.path.join(OUT, 'numbers.tex'), 'a') as fh:
    for k, v in ad.items(): fh.write('\\newcommand{\\%s}{%s}\n' % (k, v))
# ---------------------------------------------------------------- CFS-kNN to TRD in single steps, new OOD datasets, val1 pair by pair (addenda/chain.json, addenda/af.json, addenda/valpairs.json)
from decimal import Decimal, ROUND_HALF_UP
import math
from statistics import NormalDist
def r1(v): return str(Decimal(repr(float(v))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))
def sg(v, nd=1):                       # signed, with the minus of math mode
    q = Decimal(repr(float(v))).quantize(Decimal('0.1') if nd == 1 else Decimal('0.01'), rounding=ROUND_HALF_UP); return ('$+$' if q >= 0 else '$-$') + str(abs(q))
D = lambda n: load('addenda', n)
CH = D('chain.json'); assert CH['split'] == 'test2' and CH['seeds'] == [0, 1, 2] and len(CH['steps']) == 7 and all(max(v) < 1e-3 for v in CH['code_path_check'].values())
LAB = ['CFS-kNN', '$+$ log-distances to all training images, weights $1/k$', '$+$ noise of \\method{} ($\\sigma_1=0.01$, shared draw)', '$+$ descriptor of unit length', '$+$ readout block U (descriptor $f$)',
       '$+$ amplitude profile $z$ (the no-unit score)', '$+$ unit (\\method)']
L = ['% written by tables/addenda.py from addenda/chain.json (test split, mean of three noise seeds)']; mch = {}
for i, st in enumerate(CH['steps']):
    d = '' if i == 0 else sg(CH['mean'][st] - CH['mean'][CH['steps'][i - 1]])
    L.append(' & '.join([LAB[i]] + [r1(v) for v in CH['ids'][st]] + [r1(CH['mean'][st]), d]) + '\\\\')
write('supp_chain.tex', '\n'.join(L) + '\n'); n_files += 1
dl = lambda i: CH['mean'][CH['steps'][i]] - CH['mean'][CH['steps'][i - 1]]
mch.update(nChKnn=r1(CH['mean'][CH['steps'][0]]), nChNoUnit=r1(CH['mean'][CH['steps'][5]]), nChBurst=r1(CH['mean'][CH['steps'][6]]), nChRank=sg(dl(1)), nChNoise=sg(dl(2)), nChNorm=sg(dl(3)), nChBlock=sg(dl(4)), nChZ=sg(dl(5)), nChUnit=sg(dl(6)),
           nChRest=r1(CH['mean'][CH['steps'][5]] - CH['mean'][CH['steps'][0]]), nChBlockCten=sg(CH['ids'][CH['steps'][4]][0] - CH['ids'][CH['steps'][3]][0]), nChBlockIn=sg(CH['ids'][CH['steps'][4]][3] - CH['ids'][CH['steps'][3]][3]),
           nChZIn=sg(CH['ids'][CH['steps'][5]][3] - CH['ids'][CH['steps'][4]][3]))
assert r1(CH['mean'][CH['steps'][6]]) == src_val['nOursT'] and r1(CH['mean'][CH['steps'][0]]) == src_val['nPriorT'], (CH['mean'], src_val['nOursT'], src_val['nPriorT'])     # the two ends are rows of the test evaluation
AF = D('af.json'); assert AF['n_pairs'] == 20 and AF['seeds'] == [0, 1, 2] and all(v[1] < 0.02 for v in AF['code_path_check'].values())
IDN = [('edmc10', 'CIFAR-10'), ('l6svhn', 'SVHN'), ('dpceleba', 'CelebA'), ('in64', 'ImageNet-64')]; ON = dict(inaturalist='iNaturalist', openimage_o='OpenImage-O', ninco='NINCO', ssb_hard='SSB-hard', sun='SUN', imagenet_o='ImageNet-O')
L = ['% written by tables/addenda.py from addenda/af.json (500 ID and 500 OOD images per pair, mean of three noise seeds)']
ci = lambda g: '[%s, %s]' % (sg(g[1], 2).replace('$+$', ''), sg(g[2], 2).replace('$+$', ''))
for j, (t, nm) in enumerate(IDN):
    for i, o in enumerate(AF['sets'][t]):
        p = AF['pairs'][t][o]; a = p['auroc']; best = max(a.values())
        cell = lambda r: ('\\textbf{%s}' % r1(a[r])) if r1(a[r]) == r1(best) else r1(a[r])
        L.append(' & '.join([nm if i == 0 else '', ON[o], cell('CFS'), cell('CFS-kNN'), cell('no unit'), cell('TRD'), sg(p['gain'][0], 2), ci(p['gain'])]) + '\\\\')
    L.append(' & '.join(['', 'Mean'] + [r1(AF['ids'][r][j]) for r in ('CFS', 'CFS-kNN', 'no unit', 'TRD')] + [sg(AF['rows']['no unit']['d_ids'][j][0], 2), ci(AF['rows']['no unit']['d_ids'][j])]) + '\\\\' + ('\\addlinespace[2pt]' if j < 3 else '\\midrule'))
L.append(' & '.join(['\\multicolumn{2}{@{}l}{Mean of the four ID datasets}'] + [r1(AF['mean'][r]) for r in ('CFS', 'CFS-kNN', 'no unit', 'TRD')] + [sg(AF['rows']['no unit']['d_mean'][0], 2), ci(AF['rows']['no unit']['d_mean'])]) + '\\\\')
write('supp_af.tex', '\n'.join(L) + '\n'); n_files += 1
RK, RU, RC = AF['rows']['CFS-kNN'], AF['rows']['no unit'], AF['rows']['CFS']; sun = AF['pairs']['in64']['sun']; ino = AF['pairs']['in64']['imagenet_o']
maf = dict(nAfPairs='20', nAfBurst=r1(AF['mean']['TRD']), nAfNoUnit=r1(AF['mean']['no unit']), nAfCfs=r1(AF['mean']['CFS']), nAfKnn=r1(AF['mean']['CFS-kNN']), nAfGain=r1(RU['d_mean'][0]), nAfGainLo=r1(RU['d_mean'][1]), nAfGainHi=r1(RU['d_mean'][2]),
           nAfKnnGap=r1(RK['d_mean'][0]), nAfKnnGapLo=r1(RK['d_mean'][1]), nAfKnnGapHi=r1(RK['d_mean'][2]), nAfKnnWin=str(RK['wtl'][0]), nAfKnnTie=str(RK['wtl'][1]), nAfKnnLoss=str(RK['wtl'][2]),
           nAfCfsWin=str(RC['wtl'][0]), nAfUnitWin=str(RU['wtl'][0]), nAfUnitTie=str(RU['wtl'][1]), nAfUnitLoss=str(RU['wtl'][2]), nAfSunLoss=r1(-sun['gain'][0]), nAfSunBurst=r1(sun['auroc']['TRD']), nAfSunNoUnit=r1(sun['auroc']['no unit']),
           nAfInoGain=r1(ino['gain'][0]), nAfInBurst=r1(AF['ids']['TRD'][3]), nAfInKnn=r1(AF['ids']['CFS-kNN'][3]))
assert RK['wtl'][2] == 0 and RU['wtl'][2] == 1 and sun['verdict']['no unit'] == 'l' and all(AF['pairs']['dpceleba'][o]['verdict']['no unit'] == 't' for o in AF['sets']['dpceleba'])
VP = D('valpairs.json'); Phi = NormalDist().cdf; SN = dict(aircraft_test='FGVC-Aircraft', caltech101='Caltech-101', eurosat='EuroSAT', flowers102_test='Flowers-102', food101_test='Food-101', gtsrb_test='GTSRB', imagenette_val='Imagenette',
                                                          mnist_rgb32='MNIST', mnist_rgb='MNIST', pets_test='Oxford-IIIT Pets', sst2_test='Rendered SST-2', stl10_test='STL-10')
def pair(t, split, s):
    V = VP[t]; M = V['mom']; a0, v0, t0, w0, c0 = M[V['idv'] if split == 'v1' else V['idf']]; a1, v1, t1, w1, c1 = M[s]; mr, mt, vr, vt, c = a0 - a1, t0 - t1, v0 + v1, w0 + w1, c0 + c1
    n, b = V['none'][split][s], V['trd'][split][s]; return dict(n=n, g=b - n, f=100 * (Phi((mr + mt) / math.sqrt(vr + vt + 2 * c)) - Phi(mr / math.sqrt(vr))), mt=mt / math.sqrt(vr), mr=mr / math.sqrt(vr), cond=(mt / mr > math.sqrt((vr + vt + 2 * c) / vr) - 1) if mr > 0 else None)
key = lambda s: s.split('-', 1)[1].replace('in64_', ''); PV = {(t, sp, key(s)): pair(t, sp, s) for t in VP for sp, ss in (('v1', VP[t]['sel']), ('v2', VP[t]['nat'])) for s in ss}
order = ['aircraft_test', 'pets_test', 'stl10_test', 'caltech101', 'eurosat', 'flowers102_test', 'food101_test', 'gtsrb_test', 'imagenette_val', 'mnist', 'sst2_test']
L = ['% written by tables/addenda.py from addenda/valpairs.json (bank of 5,000 training images, noise seed 0)']
for i, o in enumerate(order):
    row = [SN.get(o, 'MNIST')]
    for t in ('edmc10', 'l6svhn', 'in64'):
        q = PV.get((t, 'v1', o if o != 'mnist' else ('mnist_rgb32' if t != 'in64' else 'mnist_rgb')))
        row += ['--', '--', '--', '--'] if q is None else [r1(q['n']), sg(q['g']), sg(q['f']), sg(q['mt'], 2)]
    L.append(' & '.join(row) + '\\\\' + ('\\addlinespace[2pt]' if i == 2 else ''))
write('supp_valpairs.tex', '\n'.join(L).replace('$-$', '${-}$') + '\n'); n_files += 1
six = [(t, o) for t in ('edmc10', 'in64') for o in order[:3]]; v1 = [k for k in PV if k[1] == 'v1']; rest = [k for k in v1 if (k[0], k[2]) not in six]; big = lambda sp: [k for k in PV if k[1] == sp and abs(PV[k]['g']) >= 0.5]
assert len(v1) == 49 and len(rest) == 43 and all(PV[(t, 'v1', o)]['g'] < -2 for t, o in six) and min(PV[k]['g'] for k in rest) > -0.2 and all(PV[(t, 'v1', o)]['cond'] is not True for t, o in six)
assert all((PV[k]['f'] > 0) == (PV[k]['g'] > 0) for sp in ('v1', 'v2') for k in big(sp)) and all(PV[('in64', 'v1', o)]['mt'] < 0 for o in order[:3]) and all(PV[('edmc10', 'v1', o)]['mt'] > 0 for o in order[:3])
mvp = dict(nVpOther=str(len(rest)), nVpOtherMin=r1(-min(PV[k]['g'] for k in rest)), nVpOtherMax=r1(max(PV[k]['g'] for k in rest)), nVpSignOne=str(len(big('v1'))), nVpSignTwo=str(len(big('v2'))), nVpWorst=r1(-min(PV[(t, 'v1', o)]['g'] for t, o in six)))
for t, T_ in (('edmc10', 'C'), ('in64', 'I'), ('l6svhn', 'S')):
    for o, O_ in zip(order[:3], ('Air', 'Pets', 'Stl')): mvp['nVp%s%s' % (T_, O_)] = r1(abs(PV[(t, 'v1', o)]['g']))
assert all(PV[('l6svhn', 'v1', o)]['g'] > 0 for o in order[:3])
# ---------------------------------------------------------------- the benchmark of the published tables (addenda/ag_eval.json; addenda/published.json: the published tables)
mag = {}; AGF = result('addenda', 'ag_eval.json')
if os.path.exists(AGF):
    AG = json.load(open(AGF)); PUB = D('published.json'); keys = AG['pairs']; assert len(keys) == 12 and keys[0] == 'c10>svhn' and keys[3] == 'c10>dtd' and keys[4] == 'svhn>c10' and keys[11] == 'celeba>dtd' and AG['seeds'] == [0, 1, 2]
    pc = lambda v: '--' if v is None else r1(100 * v); L = ['% written by tables/addenda.py from addenda/ag_eval.json and addenda/published.json']
    OURS = [('DiffPath-6D', 'DiffPath-6D'), ('CFS l5', 'CFS, $\\lambda=5$'), ('CFS-kNN l5', 'CFS-kNN, $\\lambda=5$'), ('CFS l7', 'CFS, $\\lambda=7$'), ('CFS-kNN l7', 'CFS-kNN, $\\lambda=7$'), ('no unit', 'No unit'), ('TRD', '\\method'), ('TRD (transp. rule)', '\\method, transposition-only rule')]
    for b, title, pubs in (('celeba', 'Shared model: CelebA, improved-diffusion (the model released with DiffPath)', (('DiffPath-6D', 'DiffPath-6D'), ('GEPC', 'GEPC'), ('CFS', 'CFS'))),
                           ('c10', 'Shared model: CIFAR-10, EDM', (('MSMA', 'MSMA'), ('DiffPath', 'DiffPath'), ('GEPC', 'GEPC'), ('CFS', 'CFS'), ('CFS-kNN', 'CFS-kNN')))):
        R = AG['res'][b]; L.append('\\multicolumn{14}{@{}l}{\\emph{%s}}\\\\' % title)
        for k, lab in pubs:
            q = PUB[b][k]; v = q['v']
            if v is not None and all(x is not None for x in v): assert abs(sum(v) / 12 - q.get('mean', sum(v) / 12)) < 6e-4, (b, k)
            m = q.get('mean', None if v is None or any(x is None for x in v) else sum(v) / 12)
            L.append(' & '.join(['%s$^{\\dagger}$ \\citep{%s}' % (lab, q['src'])] + ([pc(x) for x in v] if v is not None else ['--'] * 12) + [pc(m) if m is not None else ('(%s)' % pc(q['mean9']))]) + '\\\\')
        L[-1] += '\\addlinespace[2pt]'
        best = {k: max(R['pairs'][r][k] for r, _ in OURS) for k in keys}
        for r, lab in OURS:
            if r == 'TRD (transp. rule)' and all(AG['rules'][t]['same'] for t in AG['tags'] if t.endswith('_by_' + b)): continue
            L.append(' & '.join([lab] + [('\\textbf{%s}' % r1(R['pairs'][r][k])) if r1(R['pairs'][r][k]) == r1(best[k]) else r1(R['pairs'][r][k]) for k in keys] + [r1(R['mean'][r])]) + '\\\\')
        L[-1] += '\\midrule' if b == 'celeba' else ''
        B_ = 'Cel' if b == 'celeba' else 'Cten'
        for r, nm in (('TRD', 'Burst'), ('TRD (transp. rule)', 'BurstT'), ('no unit', 'NoUnit'), ('DiffPath-6D', 'Dp'), ('CFS l5', 'CfsFive'), ('CFS-kNN l5', 'KnnFive'), ('CFS l7', 'CfsSeven'), ('CFS-kNN l7', 'KnnSeven')):
            mag['nAg%s%s' % (B_, nm)] = r1(R['mean'][r]); mag['nAg%s%sNine' % (B_, nm)] = r1(R['mean9'][r]); mag['nAg%s%sWorst' % (B_, nm)] = r1(R['mean_worst'][r])
        for r, nm in (('no unit', 'NoUnit'), ('CFS-kNN l5', 'KnnFive'), ('CFS-kNN l7', 'KnnSeven'), ('DiffPath-6D', 'Dp'), ('CFS l5', 'CfsFive'), ('TRD (transp. rule)', 'BurstT')):
            d = R['diff'][r]; mag['nAg%sGap%s' % (B_, nm)] = sg(d[0]); mag['nAg%sGap%sLo' % (B_, nm)] = sg(d[1]).replace('$+$', ''); mag['nAg%sGap%sHi' % (B_, nm)] = sg(d[2]).replace('$+$', ''); mag['nAg%sGap%sAbs' % (B_, nm)] = r1(abs(d[0]))
        for k, nm in (('c10>celeba', 'CtenCeleba'), ('c10>c100', 'CtenChund')): mag['nAg%sPair%s' % (B_, nm)] = r1(R['pairs']['TRD'][k]); mag['nAg%sPair%sKnn' % (B_, nm)] = r1(R['pairs']['CFS-kNN l7'][k])
        for k, q in PUB[b].items():
            if 'mean' in q: mag['nAg%sPub%s' % (B_, k.replace('-', '').replace('6D', 'Six'))] = pc(q['mean'])
    mag['nAgCelPubGepcNine'] = pc(PUB['celeba']['GEPC']['mean9']); mag['nAgCelPubCfs'] = pc(sum(PUB['celeba']['CFS']['v']) / 12); mag['nAgCtenPubCfsWorst'] = pc(PUB['c10']['CFS']['worst']); mag['nAgCtenPubKnnWorst'] = pc(PUB['c10']['CFS-kNN']['worst'])
    for t in AG['tags']:
        ru = AG['rules'][t]; nm = ''.join(w.capitalize() for w in t.replace('c10', 'cten').split('_by_')); mag['nAgA%s' % nm] = r1(ru['main']['value']); mag['nAgT%s' % nm] = r1(ru['transp']['value'])
    mag['nAgSame'] = str(sum(AG['rules'][t]['same'] for t in AG['tags']))
    A_, B_ = AG['res']['celeba'], AG['res']['c10']; dev = lambda b, row, pub: max(abs(AG['res'][b]['pairs'][row][k] - 100 * v) for k, v in zip(keys, PUB[b][pub]['v']) if v is not None)
    assert dev('celeba', 'DiffPath-6D', 'DiffPath-6D') < 0.4 and dev('c10', 'CFS l5', 'CFS') < 0.4 and abs(B_['mean']['CFS-kNN l5'] - 95.0) < 0.05 and abs(B_['mean_worst']['CFS-kNN l5'] - 90.4) < 0.06     # the runs agree with the published rows
    loss = [A_['pairs']['no unit'][k] - A_['pairs']['TRD'][k] for k in ('c10>svhn', 'c10>celeba', 'c10>dtd')]; gain = [A_['pairs']['TRD'][k] - A_['pairs']['no unit'][k] for k in ('svhn>c10', 'svhn>c100', 'svhn>dtd')]; assert min(loss) > 0.5 and min(gain) > 0.5
    diffr = [t for t in AG['tags'] if not AG['rules'][t]['same']]; assert len(diffr) == 3 and 'celeba_by_celeba' in diffr
    mag.update(nAgCelUnitLossMin=r1(min(loss)), nAgCelUnitLossMax=r1(max(loss)), nAgCelUnitGainMin=r1(min(gain)), nAgCelUnitGainMax=r1(max(gain)), nAgRuleDiff=str(len(diffr)),
               nAgRuleMaxDiff='%.2f' % max(abs(R_['mean']['TRD'] - R_['mean']['TRD (transp. rule)']) for R_ in (A_, B_)), nAgCelChundKnnFive=r1(A_['pairs']['CFS-kNN l5']['c10>c100']),
               nAgCtenCelebaNoUnit=r1(B_['pairs']['no unit']['c10>celeba']), nAgCtenChundNoUnit=r1(B_['pairs']['no unit']['c10>c100']), nAgCtenCelebaCfs=r1(B_['pairs']['CFS l5']['c10>celeba']),
               nAgCelOwn=r1(sum(A_['pairs']['TRD'][k] for k in keys if k.startswith('celeba>')) / 4), nAgCelOwnT=r1(sum(A_['pairs']['TRD (transp. rule)'][k] for k in keys if k.startswith('celeba>')) / 4))
    assert all(R_['diff'][r][1] > 0 for R_ in (A_, B_) for r in ('CFS-kNN l5', 'CFS-kNN l7', 'DiffPath-6D', 'CFS l5', 'no unit'))          # TRD is above these rows on both models (intervals above zero)
    write('supp_ag.tex', '\n'.join(L) + '\n'); n_files += 1
# ---------------------------------------------------------------- the two readout rules (addenda/bundle1.json, addenda/ah_cat.json)
mah = {}; BF = result('addenda', 'bundle1.json'); CF = result('addenda', 'ah_cat.json')
if os.path.exists(BF) and os.path.exists(CF) and os.path.exists(AGF):
    B1 = json.load(open(BF)); C1 = json.load(open(CF)); C0 = B1['ab_cat_eval']; V1, V0, RV, RC, RU = B1['ah_uvit_eval'], B1['w_eval'], B1['ah_uvit_rule'], C1['rule'], B1['ag_rules']['celeba_by_celeba']
    assert RC['U'] == B1['ah_cat_rule']['U'] == 24 and C0['rule']['U'] == RC['U_main_rule'] == 32 and V1['U'] == RV['U'] == 10 and V0['U'] == RV['U_main_rule'] == 5 and RU['main']['U'] == 20 and RU['transp']['U'] == 21
    assert abs(C1['R']['cfsknn']['natural'] - C0['R']['cfsknn']['natural']) < 1e-9 and abs(C1['R']['cfs']['natural'] - C0['R']['cfs']['natural']) < 1e-9 and C1['seeds'] == C0['seeds'] == [0, 1, 2]       # the same CFS scores, the same images
    Rc = AG['res']['celeba']; ck = [k for k in keys if k.startswith('celeba>')]; cel = lambda r: sum(Rc['pairs'][r][k] for k in ck) / 4
    gci = lambda d, c: '%s & [%s, %s]' % (sg(d, 2), sg(c[0], 2).replace('$+$', ''), sg(c[1], 2).replace('$+$', ''))
    cat = lambda C: [r1(C['R']['nounit']['natural']), r1(C['R']['trd']['natural']), gci(C['R']['trd']['natural'] - C['R']['nounit']['natural'], C['ci']['trd - nounit']), r1(C['R']['cfsknn']['natural'])]
    uv = lambda V: [r1(V['V1']['R']['nounit']['natural']), r1(V['V1']['R']['trd']['natural']), gci(V['V1']['diff'], V['V1']['ci']), '--']
    L = ['% written by tables/addenda.py from addenda/ag_eval.json, addenda/bundle1.json and addenda/ah_cat.json']
    L.append(' & '.join(['Improved DDPM, CelebA (4 pairs)', 'Main', r1(RU['T'][20]), r1(cel('no unit')), r1(cel('TRD')), '-- & --', r1(sum(Rc['pairs']['CFS-kNN l7'][k] for k in ck) / 4)]) + '\\\\')
    L.append(' & '.join(['', 'Transposition', r1(RU['T'][21]), '--', r1(cel('TRD (transp. rule)')), '-- & --', '']) + '\\\\\\addlinespace[2pt]')
    L.append(' & '.join(['ADM, LSUN cat (6 categories)', 'Main', r1(C0['rule']['transp_at_U'])] + cat(C0)) + '\\\\')
    L.append(' & '.join(['', 'Transposition', r1(RC['transp_at_U'])] + cat(C1)) + '\\\\\\addlinespace[2pt]')
    L.append(' & '.join(['U-ViT-S/2, CIFAR-10 (9 sets)', 'Main', r1(RV['transp_at_main'])] + uv(V0)) + '\\\\')
    L.append(' & '.join(['', 'Transposition', r1(RV['transp_at_U'])] + uv(V1)) + '\\\\')
    write('supp_ah.tex', '\n'.join(L) + '\n'); n_files += 1
    mah = dict(nAhCatBurst=r1(C1['R']['trd']['natural']), nAhCatNoUnit=r1(C1['R']['nounit']['natural']), nAhCatMain=r1(C0['R']['trd']['natural']), nAhCatKnn=r1(C0['R']['cfsknn']['natural']), nAhCatT=r1(RC['transp_at_U']), nAhCatTMain=r1(C0['rule']['transp_at_U']),
               nAhCatGain=sg(C1['R']['trd']['natural'] - C1['R']['nounit']['natural']), nAhCatGainLo=sg(C1['ci']['trd - nounit'][0]).replace('$+$', ''), nAhCatGainHi=sg(C1['ci']['trd - nounit'][1]).replace('$+$', ''),
               nAhCatKnnGap=sg(C1['R']['trd']['natural'] - C1['R']['cfsknn']['natural']), nAhCatKnnGapLo=sg(C1['ci']['trd - cfsknn'][0]).replace('$+$', ''), nAhCatKnnGapHi=sg(C1['ci']['trd - cfsknn'][1]).replace('$+$', ''),
               nAhCatF=r1(C1['R']['fonly']['natural']), nAhCatZ=r1(C1['R']['zonly']['natural']), nAhCatUd=r1(C1['R']['trd']['updown']),
               nAhUvitBurst=r1(V1['V1']['R']['trd']['natural']), nAhUvitMain=r1(V0['V1']['R']['trd']['natural']), nAhUvitGain=r1(V1['V1']['diff']), nAhUvitGainLo=r1(V1['V1']['ci'][0]), nAhUvitGainHi=r1(V1['V1']['ci'][1]),
               nAhUvitTrunc=r1(V1['V2']['R']['trd']['natural']), nAhUvitTruncGain=r1(V1['V2']['diff']), nAhUvitTruncMain=r1(V0['V2']['R']['trd']['natural']), nAhUvitTruncGainMain=r1(V0['V2']['diff']), nAhUvitT=r1(RV['transp_at_U']), nAhUvitTMain=r1(RV['transp_at_main']),
               nAhCelT=r1(RU['T'][21]), nAhCelTMain=r1(RU['T'][20]))
    assert r1(V0['V1']['R']['trd']['natural']) == '85.1' and r1(C0['R']['trd']['natural']) == '62.9'          # the values of Table 2 of the main text
with open(os.path.join(OUT, 'numbers.tex'), 'a') as fh:
    for k, v in list(mch.items()) + list(maf.items()) + list(mvp.items()) + list(mag.items()) + list(mah.items()): fh.write('\\newcommand{\\%s}{%s}\n' % (k, v))
print('written numbers.tex (%d macros) and %d table files' % (len(seen) + len(extra) + len(ad) + len(mch) + len(maf) + len(mvp) + len(mag), n_files))
