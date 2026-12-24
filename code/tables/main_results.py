# main_results.py -- numbers, table bodies and two figures of the main experiments: the five ID datasets on val1, val2, test and the confirmation split, the prior
#   detectors, the symmetries, the design choices, the computation time, and ImageNet-1K at 256x256.  Input: results/main.
#   Rows of the files: test2 = test split, testc = second test set, testd = confirmation split; "ours" = the score with the reference distance made by the
#   transposition; "no orbit", "no unit" = no reference; "A trained", "RotCls4" = classifiers trained on labelled transformations (not part of the paper).
#   The assertions check statements of the text and that tables made from different files agree.
import json, os, math
from decimal import Decimal, ROUND_HALF_UP
from paths import RESULTS, STAGE, load, out, revise
J = lambda n: load('main', f'{n}.json')
S = J('sum_tra'); P = J('sum_tra_pairs2'); FD = J('fig_tra'); DV = J('devslim'); MV2 = J('mv2'); EQ = J('eqsum'); BLK = J('blkslim'); SK = J('fullval'); SM = J('summary_m'); B = J('bench'); PASS = J('sum_pass')
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
NAME = {'edmc10': 'CIFAR-10', 'l6svhn': 'SVHN', 'dpceleba': 'CelebA', 'in64': 'ImageNet-64', 'fmnist': 'FashionMNIST'}; SID = {'edmc10': 'Cten', 'l6svhn': 'Svhn', 'dpceleba': 'Celeb', 'in64': 'In', 'fmnist': 'Fm'}
IDD = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
NAT = {'edmc10': ['svhn_test', 'textures', 'celeba_test', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val', 'cifar100_test'],
       'l6svhn': ['cifar10_test', 'cifar100_test', 'celeba_test', 'textures', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val'],
       'dpceleba': ['cifar10_test', 'cifar100_test', 'svhn_test', 'textures', 'tin_val', 'lsun_fix', 'imagenet_fix', 'imagenet32_val', 'places365_val'],
       'in64': ['in64_ssb_hard', 'in64_ninco', 'in64_inaturalist', 'in64_textures', 'in64_openimage_o', 'in64_places365', 'in64_celeba_test'],
       'fmnist': ['g32_mnist_test', 'g32_kmnist_test', 'g32_omniglot_eval', 'g32_notmnist']}
SETN = {'svhn_test': 'SVHN', 'textures': 'Textures', 'celeba_test': 'CelebA', 'tin_val': 'Tiny-ImageNet', 'lsun_fix': 'LSUN', 'imagenet_fix': 'ImageNet',
        'imagenet32_val': 'ImageNet32', 'places365_val': 'Places365', 'cifar100_test': 'CIFAR-100', 'cifar10_test': 'CIFAR-10',
        'in64_ssb_hard': 'SSB-hard', 'in64_ninco': 'NINCO', 'in64_inaturalist': 'iNaturalist', 'in64_textures': 'Textures', 'in64_openimage_o': 'OpenImage-O',
        'in64_places365': 'Places365', 'in64_celeba_test': 'CelebA', 'g32_mnist_test': 'MNIST', 'g32_kmnist_test': 'KMNIST', 'g32_omniglot_eval': 'Omniglot',
        'g32_notmnist': 'notMNIST', 'synth_noise': 'Uniform noise', 'synth_const': 'Constant images', 'g32_synth_noise': 'Uniform noise', 'g32_synth_const': 'Constant images'}
PRIOR = ['NLL', 'IC-png', 'IC-j2k', 'TT', 'MSMA*', 'DiffPath', 'GEPC', 'EigenScore', 'CFS', 'CFS-kNN']
LABEL = {'NLL': 'NLL', 'IC-png': 'IC (PNG)', 'IC-j2k': 'IC (JPEG2000)', 'TT': 'TT', 'MSMA*': 'MSMA-style', 'DiffPath': 'DiffPath', 'GEPC': 'GEPC', 'EigenScore': 'EigenScore',
         'CFS': 'CFS', 'CFS-kNN': 'CFS-kNN'}
SHORT = {'NLL': 'NLL', 'IC-png': 'IC-PNG', 'IC-j2k': 'IC-J2K', 'TT': 'TT', 'MSMA*': 'MSMA', 'DiffPath': 'DiffPath', 'GEPC': 'GEPC', 'EigenScore': 'EigenScore', 'CFS': 'CFS', 'CFS-kNN': 'CFS-kNN'}
CITE = {'NLL': 'song2021score', 'IC-png': 'serra2020input', 'IC-j2k': 'serra2020input', 'TT': 'nalisnick2019typ', 'MSMA*': 'mahmood2021msma', 'DiffPath': 'heng2024diffpath',
        'GEPC': 'alexis2026gepc', 'EigenScore': 'shoushtari2026eigenscore', 'RotCls4': 'hendrycks2019ss', 'CFS': 'rouzoumka2026cfs', 'CFS-kNN': 'rouzoumka2026cfs'}
PASSES = {'NLL': '128+128', 'IC-png': '128+128', 'IC-j2k': '128+128', 'TT': '128+128', 'MSMA*': '20', 'DiffPath': '10', 'GEPC': '14', 'EigenScore': '180', 'RotCls4': '4', 'CFS': '1', 'CFS-kNN': '1'}

def rd(v, n=1): return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))
def sg(v, n=1): s = rd(abs(v), n); return s if float(s) == 0 else ('+' if v > 0 else '-') + s
f2 = lambda v: rd(v, 2); mean = lambda v: sum(v) / len(v)
def sig2(v):                                         # two significant digits, no exponent (seconds per image)
    d = Decimal(repr(float(v))); return format(d.quantize(Decimal(1).scaleb(d.adjusted() - 1), rounding=ROUND_HALF_UP), 'f')
W = {}; NUM = {}
def num(name, val): assert name.isalpha() and name not in NUM, name; NUM[name] = val
T = S['test2']['rows']; O = S['test2']['ours']; TC = S['testc']['rows']; OC = S['testc']['ours']

# ---------------------------------------------------------------- numbers of the text: test and test'
for q, o, R in (('T', O, T), ('C', OC, TC)):
    num(f'Ours{q}', rd(o['mean'])); num(f'OursLo{q}', rd(o['ci'][0])); num(f'OursHi{q}', rd(o['ci'][1])); num(f'Ud{q}', rd(o['vflip_mean'])); num(f'Hf{q}', rd(o['hflip_mean'])); num(f'Fpr{q}', rd(o['fpr_mean']))
    for nm, r in (('Prior', 'CFS-kNN'), ('Diag', 'CFS'), ('Trained', 'A trained'), ('NoUnit', 'no orbit'), ('Seven', 'all7'), ('Local', 'nn10'), ('LocalH', 'nnh'), ('UHf', 'o:hflip'), ('UVf', 'o:vflip'), ('URot', 'o:rot180'), ('UCfour', 'o:C4'), ('USwap', 'o:swap')):
        x = R[r]; num(f'{nm}{q}', rd(x['mean'])); num(f'{nm}Ud{q}', rd(x['vflip_mean'])); num(f'{nm}Fpr{q}', rd(x['fpr_mean'])); num(f'{nm}Hf{q}', rd(x['hflip_mean']))
        num(f'Gap{nm}{q}', rd(abs(x['d5'][0]))); num(f'Gap{nm}Lo{q}', rd(x['d5'][1])); num(f'Gap{nm}Hi{q}', rd(x['d5'][2])); w = x['wtl']; num(f'{nm}Win{q}', str(w[0])); num(f'{nm}Tie{q}', str(w[1])); num(f'{nm}Loss{q}', str(w[2]))
    for i, t in enumerate(TAGS):
        num(f'Ours{SID[t]}{q}', rd(o['ids'][i])); num(f'Trained{SID[t]}{q}', rd(R['A trained']['ids'][i])); num(f'Ud{SID[t]}{q}', rd(o['vflip'][i])); num(f'Hf{SID[t]}{q}', rd(o['hflip'][i])); num(f'NoUnit{SID[t]}{q}', rd(R['no orbit']['ids'][i]))
assert T['all7']['d5'][1] > 0 and T['all7']['mean'] < O['mean'] and T['no orbit']['mean'] < O['mean'] and T['o:hflip']['mean'] < T['no orbit']['mean']
num('RotT', rd(T['RotCls4']['mean'])); num('RotUdT', rd(T['RotCls4']['vflip_mean'])); num('EigenUdT', rd(T['EigenScore']['vflip_mean'])); num('PriorFprBestT', rd(min(T[r]['fpr_mean'] for r in PRIOR))); num('GepcT', rd(T['GEPC']['mean']))
for i, t in enumerate(TAGS): num(f'PriorBest{SID[t]}T', rd(max(T[r]['ids'][i] for r in PRIOR)))
num('DiffPathSvhnT', rd(T['DiffPath']['ids'][1])); num('DiffPathInT', rd(T['DiffPath']['ids'][3])); num('NllFmT', rd(T['NLL']['ids'][4])); num('UVfSvhnT', rd(T['o:vflip']['ids'][1])); num('UHfFmT', rd(T['o:hflip']['ids'][4]))
assert O['fpr_mean'] < 0.5 * min(T[r]['fpr_mean'] for r in PRIOR)
LOSS = [(t, o, e['b']) for t in TAGS for o, e in P[t].items() if o != '__hflip' and e['b'][2] in ('l', 'x')]; num('NLossPairs', str(len(LOSS))); num('NLossSvhn', str(sum(1 for t, o, b in LOSS if t == 'l6svhn')))
num('CfsKnnCelebInT', rd(P['in64']['in64_celeba_test']['k'][0])); assert P['in64']['in64_celeba_test']['k'][0] < 50   # the kNN head of CFS ranks CelebA as more in-distribution than ImageNet-64
for nm, (t, o) in (('PairCHund', ('edmc10', 'cifar100_test')), ('PairSsb', ('in64', 'in64_ssb_hard')), ('PairNinco', ('in64', 'in64_ninco')), ('PairInat', ('in64', 'in64_inaturalist'))): num(f'{nm}T', rd(P[t][o]['o']))
# time (GPU, ms per image, batch 128): the pass and the search do not depend on which transformation gave the unit
sr = lambda t: B[t]['f'] + B[t]['z']
TT2 = J('t2time'); FR2 = TT2['fraction_mean']                                                     # TRD and CFS under the same conditions
assert all(c['stop_vs_full_diag_maxabs'] == 0 and c['stop_vs_full_knn_maxabs'] == 0 for c in TT2['check'].values())                  # CFS stopped = CFS with the full pass
assert all(TT2['runs'][t]['env']['fp16'] == '0' and TT2['runs'][t]['env']['gpu'] == 'NVIDIA GeForce RTX 2080 Ti' for t in TAGS) and TT2['runs']['u256']['env']['fp16'] == '1'
assert all(abs(FR2[k] - mean([TT2['fraction'][t][k] for t in TAGS])) < 1e-12 for k in FR2) and all(abs(TT2['mean'][k] - mean([TT2['sec'][t][k] for t in TAGS])) < 1e-12 for k in TT2['mean'])
num('PassX', rd(FR2['bpass_over_full'], 2)); num('PassXMin', rd(min(TT2['fraction'][t]['bpass_over_full'] for t in TAGS), 2)); num('PassXMax', rd(max(TT2['fraction'][t]['bpass_over_full'] for t in TAGS), 2))
num('AllX', rd(FR2['trd_over_full'], 2)); num('PassCfs', rd(FR2['cpass_over_full'], 2))
num('AllKnn', rd(mean([B[t]['knn_full'] / B[t]['full'] for t in TAGS]), 2)); num('SearchShareMax', rd(100 * max(sr(t) / B[t]['ours_X'] for t in TAGS), 0)); num('SearchShareMin', rd(100 * min(sr(t) / B[t]['ours_X'] for t in TAGS), 0))
num('DimFMin', rd(min(S['dims'][t]['f'] for t in TAGS), 0)); num('DimFMax', rd(max(S['dims'][t]['f'] for t in TAGS), 0)); num('DimZMin', rd(min(S['dims'][t]['z'] for t in TAGS), 0)); num('DimZMax', rd(max(S['dims'][t]['z'] for t in TAGS), 0))
num('NzMin', str(min(S['blocks'][t][2] + 1 for t in TAGS))); num('NzMax', str(max(S['blocks'][t][2] + 1 for t in TAGS)))

# ---------------------------------------------------------------- Table 1: top, the confirmation split (images unused in the study, one evaluation: the two heads of CFS and TRD); bottom, the other eight prior methods and the trained reference (test split only)
CDm = J('testd'); ODm = CDm['TRD']; OTH = PRIOR[:8]; assert PRIOR[8:] == ['CFS', 'CFS-kNN'] and CDm['n_pairs'] == 51
COLS = [('ids', 0), ('ids', 1), ('ids', 2), ('ids', 3), ('ids', 4), ('mean', None), ('vflip_mean', None), ('fpr_mean', None)]
def col(r, c): x = (ODm if r is None else (CDm['rows'][r] if r in ('CFS', 'CFS-kNN') else T[r]))[c[0]]; return float(x if c[1] is None else x[c[1]])
best = {c: (min if c[0] == 'fpr_mean' else max)(col(r, c) for r in PRIOR) for c in COLS}        # best prior value of a column: CFS on the confirmation split, the other eight methods on the test split
def cell(r, c, mark):
    v = col(r, c); s = rd(v)
    if r is None: lower = c[0] == 'fpr_mean'; return f'\\cellcolor{{firstblue}}\\textbf{{{s}}}' if ((v <= best[c]) if lower else (v >= best[c])) else s
    return s + ('$^{\\dagger}$' if mark and v == best[c] else '')
TT1 = J('t1time'); SEC = dict(TT1['mean'])                                                       # seconds per image, mean over the five ID models
assert set(SEC) == set(PRIOR) | {'TRD'} and all(abs(TT1['nfe'][t]['dp'] - 10) < 1e-9 and abs(TT1['nfe'][t]['ms'] - 20) < 1e-9 and abs(TT1['nfe'][t]['gepc'] - 14) < 1e-9 and abs(TT1['nfe'][t]['eig'] - 180) < 1e-9 and abs(TT1['nfe'][t]['nll'] - 128) < 1e-9 and abs(TT1['vjp'][t] - 128) < 1e-9 and abs(TT1['nfe'][t]['diag'] - 1) < 1e-9 for t in TAGS)
assert all(abs(TT1['sec'][t]['TRD'] - B[t]['ours_X'] / 1000) < 1e-12 for t in TAGS)
SEC.update({'CFS': TT2['mean']['cfs_diag'], 'CFS-kNN': TT2['mean']['cfs_knn'], 'TRD': TT2['mean']['trd']})                        # fp32 like every other row; CFS as proposed (the whole pass)
sec_ = lambda r: sig2(SEC[r])
L = ['% written by tables/main_results.py: AUROC (%); top: confirmation split (main/testd.json); bottom: test split (main/sum_tra.json); the last column: seconds per image, mean over the five ID models, fp32 (main/t1time.json; TRD and CFS: main/t2time.json)']
L.append('\\multicolumn{11}{@{}l}{Confirmation split: images drawn after the method was fixed, evaluated once}\\\\')
for r in ('CFS', 'CFS-kNN'): L.append(f'{LABEL[r]} & ' + ' & '.join(cell(r, c, True) for c in COLS) + f' & {PASSES[r]} & {sec_(r)}\\\\')
L.append('\\textbf{\\method{} (ours)} & ' + ' & '.join(cell(None, c, False) for c in COLS) + f' & {NUM["PassX"]}$^{{\\ddagger}}$ & {sec_("TRD")}\\\\\\midrule')
L.append(f"\\multicolumn{{11}}{{@{{}}l}}{{Test split: the other eight prior detectors (on this split, \\method{{}} {NUM['OursT']}, CFS {NUM['DiagT']}, CFS-kNN {NUM['PriorT']})}}\\\\")
for r in OTH: L.append(f'{LABEL[r]} & ' + ' & '.join(cell(r, c, True) for c in COLS) + f' & {PASSES[r]} & {sec_(r)}\\\\' + ('\\midrule' if r == OTH[-1] else ''))
W['tab_main.tex'] = '\n'.join(L) + '\n'          # the trained rotation classifier (a reference outside the diffusion models) is not shown in this version
w = CDm['rows']['CFS-kNN']['cmp']; num('PriorUpD', str(w[0])); num('PriorSameD', str(w[1])); num('PriorDownD', str(w[2])); assert sum(w) == 51
ob = max(OTH, key=lambda r: T[r]['mean']); num('OtherBestT', rd(T[ob]['mean'])); assert ob == 'MSMA*' and T[ob]['mean'] < T['CFS']['mean'] < T['CFS-kNN']['mean']        # on the test split CFS is the strongest of the ten
assert ODm['mean'] > max(col(r, ('mean', None)) for r in PRIOR) + 8 and ODm['fpr_mean'] < 0.5 * min(col(r, ('fpr_mean', None)) for r in PRIOR)
CPm = J('testd_pairs')
for nm, (t, o) in (('PairCHund', ('edmc10', 'cifar100_test')), ('PairSsb', ('in64', 'in64_ssb_hard')), ('PairNinco', ('in64', 'in64_ninco'))): num(f'{nm}D', rd(CPm[t][o]['o']))
v1n, v1t = DV['res']['none|fz'], DV['res']['e:transp|fz']; num('ValOneGain', f2(v1t['v1'] - v1n['v1'])); assert 0 < v1t['v1'] - v1n['v1'] < 0.5 and v1t['v2'] - v1n['v2'] > 2.5     # on val1 the unit adds little
for i, t in enumerate(TAGS): num(f'ValOneNone{SID[t]}', f2(v1n['id1'][i])); num(f'ValOneTr{SID[t]}', f2(v1t['id1'][i]))
assert v1t['id1'][0] < v1n['id1'][0] and v1t['id1'][1] > v1n['id1'][1] and v1t['id1'][3] > v1n['id1'][3]
num('CfsKnnCelebInD', rd(CPm['in64']['in64_celeba_test']['k'][0])); num('DiffPathSvhnGapT', rd(T['DiffPath']['ids'][1] - O['ids'][1]))
w = T['CFS-kNN']['cmp']; num('PriorUpT', str(w[0])); num('PriorSameT', str(w[1])); num('PriorDownT', str(w[2]))

# ---------------------------------------------------------------- the symmetries of the square: train-only structure and each of them as the unit
ORI = MV2['ori']; ix = ORI.index
JN = {'rot90': 'Rotation by $90^{\\circ}$', 'rot180': 'Rotation by $180^{\\circ}$', 'rot270': 'Rotation by $270^{\\circ}$', 'hflip': 'Left--right flip', 'vflip': 'Vertical flip', 'transp': 'Transposition', 'atransp': 'Anti-transposition'}
ORD = ['transp', 'rot270', 'atransp', 'rot90', 'rot180', 'vflip', 'hflip']
CLS = {'hflip': '1', 'rot180': '2', 'vflip': '2', 'rot90': '3', 'atransp': '3', 'rot270': '4', 'transp': '4'}                      # the four sets of Figure 4b (cosets of {identity, hflip})
PARTNER = {'rot90': 'atransp', 'atransp': 'rot90', 'rot270': 'transp', 'transp': 'rot270', 'rot180': 'vflip', 'vflip': 'rot180'}; SWAP = ['rot90', 'rot270', 'transp', 'atransp']; KEEP = ['rot180', 'hflip', 'vflip']; NATID = ['edmc10', 'dpceleba', 'in64']
auc_ = lambda t, k: MV2['res'][t]['ori']['auroc'][ix(k)]; gm = lambda t, g, a, b='transp': math.exp(MV2['res'][t][g]['mlog'][ix(a)] - MV2['res'][t][g]['mlog'][ix(b)])
tr = [auc_(t, 'transp') for t in TAGS]; num('AucTrMin', rd(min(tr))); num('AucTrMax', rd(max(tr))); assert min(tr) > 76
for t in TAGS: num(f'AucTr{SID[t]}', rd(auc_(t, 'transp'))); num(f'AucHf{SID[t]}', rd(auc_(t, 'hflip')))
num('AucSwapMin', rd(min(auc_(t, k) for t in TAGS for k in SWAP))); num('AucKeepSvhnMin', rd(min(auc_('l6svhn', k) for k in KEEP))); num('AucKeepSvhnMax', rd(max(auc_('l6svhn', k) for k in KEEP)))
assert all(auc_(t, 'hflip') < 54 for t in NATID) and max(auc_('l6svhn', k) for k in KEEP) < 65
for k in SWAP: assert min(auc_(t, k) for t in TAGS) > 76, k
for k in KEEP: assert min(auc_(t, k) for t in TAGS) < 65, k                       # every other symmetry fails on at least one ID data set
nrow = 0; win = []
for t in NATID:
    for g in 'fz':
        R_ = MV2['res'][t][g]['rho']
        for k, p in PARTNER.items():
            r_ = {o: R_[ix(k)][ix(o)] for o in ORI if o != k}; assert max(r_, key=r_.get) == p, (t, g, k); nrow += 1; win.append(r_[p])
num('RhoRows', str(nrow)); num('RhoInMin', f2(min(win))); num('RhoInMax', f2(max(win)))
sw = [gm(t, g, k) for t in TAGS for g in 'fz' for k in SWAP if k != 'transp']; num('SwapRatioMin', f2(min(sw))); num('SwapRatioMax', f2(max(sw))); assert 0.96 < min(sw) and max(sw) < 1.05, (min(sw), max(sw))
rs = [MV2['res'][t][g]['rho'][ix('transp')][ix(k)] for t in TAGS for g in 'fz' for k in SWAP if k != 'transp']; num('SwapRhoMin', f2(min(rs))); num('SwapRhoMax', f2(max(rs)))
dv = lambda k, c: DV['res'][k + '|fz'][c]; two = lambda k, c: DV['two'][k][c]; TST = {'hflip': 'o:hflip', 'vflip': 'o:vflip', 'rot180': 'o:rot180'}
L = ['% written by tables/main_results.py from main/mv2.json (train images), main/devslim.json (val1 | val2, bank of 5,000 train images) and main/sum_tra.json (test)']
for k in ORD:
    b0, b1 = ('\\textbf{', '}') if k == 'transp' else ('', ''); tv = rd(O['mean']) if k == 'transp' else (rd(T[TST[k]]['mean']) if k in TST else '--')
    L.append(f"{b0}{JN[k]}{' (\\method)' if k == 'transp' else ''}{b1} & {CLS[k]} & " + ' & '.join(rd(auc_(t, k)) for t in TAGS) + f" & {b0}{f2(dv('e:' + k, 'v1'))}{b1} & {b0}{f2(dv('e:' + k, 'v2'))}{b1} & ${sg(two('e:' + k, 'zT'), 2)}$ & {b0}{tv}{b1}\\\\" + ('\\addlinespace[1.5pt]' if k in ('rot270', 'rot90', 'vflip') else ''))
L.append('\\midrule')
for lab, kk, tv in (('All seven (geometric mean)', 'D4', T['all7']['mean']), ('The four axis-swapping symmetries (geometric mean)', 'side', T['o:swap']['mean']), ('The three rotations (geometric mean)', 'rot', T['o:C4']['mean'])):
    L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{{lab}}} & {f2(dv(kk, 'v1'))} & {f2(dv(kk, 'v2'))} & ${sg(two(kk, 'zT'), 2)}$ & {rd(tv)}\\\\")
L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{No unit (distance only)}} & {f2(dv('none', 'v1'))} & {f2(dv('none', 'v2'))} & -- & {rd(T['no orbit']['mean'])}\\\\\\bottomrule"); W['tab_unit.tex'] = '\n'.join(L) + '\n'
n1, n2 = dv('none', 'v1'), dv('none', 'v2')
assert dv('e:hflip', 'v1') < n1 and dv('e:hflip', 'v2') < n2 and all(dv('e:' + k, 'v1') > n1 and dv('e:' + k, 'v2') > n2 for k in SWAP)
assert dv('D4', 'v1') <= dv('e:transp', 'v1') and dv('D4', 'v2') <= dv('e:transp', 'v2') and dv('side', 'v2') <= dv('e:transp', 'v2') + 0.05
for nm, k in (('None', 'none'), ('Tr', 'e:transp'), ('Seven', 'D4'), ('Hf', 'e:hflip'), ('Vf', 'e:vflip'), ('Rot', 'e:rot180'), ('Shuf', 'shuf'), ('Nn', 'nn10'), ('Qswap', 't:qswap'), ('Hshift', 't:hshift'), ('Neg', 't:neg'),
               ('Fonly', None), ('Zonly', None), ('NoD', 'nod'), ('Rone', 'R1'), ('Rten', 'R10'), ('Rhund', 'R100'), ('Rthou', 'R1000'), ('ExpTwoOne', 'exp21'), ('ExpOneTwo', 'exp12'), ('UnitOnly', 'unit only')):
    r = DV['res']['e:transp|f'] if nm == 'Fonly' else (DV['res']['e:transp|z'] if nm == 'Zonly' else DV['res'][k + '|fz']); num(f'Val{nm}One', f2(r['v1'])); num(f'Val{nm}Two', f2(r['v2']))
num('ValNoneFpr', rd(dv('none', 'f2'))); num('ValTrFpr', rd(dv('e:transp', 'f2')))
v1s = [dv('e:' + k, 'v1') for k in SWAP]; v2s = [dv('e:' + k, 'v2') for k in SWAP]; num('ValSwapOneMin', f2(min(v1s))); num('ValSwapOneMax', f2(max(v1s))); num('ValSwapTwoMin', f2(min(v2s))); num('ValSwapTwoMax', f2(max(v2s)))
num('ZtTr', f2(two('e:transp', 'zT'))); num('ZA', f2(two('e:transp', 'zA'))); num('VrTr', f2(two('e:transp', 'vr'))); num('ZtHf', sg(two('e:hflip', 'zT'), 2)); num('ZtShuf', sg(two('shuf', 'zT'), 2)); num('ZtNn', sg(two('nn10', 'zT'), 2)); num('CorrNn', sg(two('nn10', 'corr'), 2)); num('CorrTr', sg(two('e:transp', 'corr'), 2))
bn_gap = max(abs(two(k, 'bnS') - dv(k, 'v2')) for k in DV['two']); num('BnGapMax', rd(math.ceil(bn_gap * 10 - 1e-9) / 10, 1)); assert two('e:transp', 'zS') > two('e:transp', 'zA') and two('shuf', 'zS') < two('shuf', 'zA') and two('e:hflip', 'zS') < two('e:hflip', 'zA')
# controls (val1 | val2)
CTRL = [('\\textbf{Transposition (\\method)}', 'e:transp', 'o', 'o'), ('Swap of diagonal quadrants', 't:qswap', 'o', 'x'), ('Cyclic shift by half the width', 't:hshift', 'o', 'x'), ('Sign flip of the pixel values', 't:neg', 'x', '--'), ('$2{\\times}2$ average pooling', 't:blur', 'x', '--'), ('Central zoom', 't:zoom', 'x', '--'),
        ('Grayscale conversion', 't:grey', 'x', '--'), ('Another noise draw', 't:noise', 'x', '--')]
MK = {'o': '$\\checkmark$', 'x': '$\\times$', '--': '--'}
crow_ = lambda lab, k, a, b: f"{lab} & {MK[a]} & {MK[b]} & {f2(dv(k, 'v1'))} & {f2(dv(k, 'v2'))} & {f2(two(k, 'bnS'))} & ${sg(two(k, 'zT'), 2)}$ & {f2(two(k, 'vr'))}\\\\"
L = ['% written by tables/main_results.py from main/devslim.json (val1 | val2; bank of 5,000 train images)'] + [crow_(*c) for c in CTRL] + ['\\midrule', crow_('Transposition units shuffled among training images', 'shuf', '--', '--'), crow_('Distance to the 10th neighbor in the bank', 'nn10', '--', '--'),
     f"No unit (distance only) & -- & -- & {f2(n1)} & {f2(n2)} & {f2(two('e:transp', 'bnA'))} & -- & 1\\\\\\bottomrule"]
C5 = SM['col5']; assert abs(C5['tr|fz'][1] - dv('e:transp', 'v2')) < 0.006 and abs(C5['none|fz'][1] - n2) < 0.006                    # the colour runs reproduce the reference rows
colrow = lambda lab, k, a: f"{lab} & {MK['x']} & {MK['--']} & {f2(C5[k][0])} & {f2(C5[k][1])} & -- & -- & --\\\\"            # a colour map changes the value of every pixel: not a permutation of the pixels
i_ = L.index('\\midrule'); L[i_:i_] = ['\\addlinespace[1.5pt]', colrow('Color: cyclic shift of the channels', 'gbr|fz', 'o'), colrow('Color: the five channel permutations', 'col|fz', 'o'), colrow('Color: hue rotation by $180^{\\circ}$', 'h180|fz', 'x')]
W['tab_ctrl.tex'] = '\n'.join(L) + '\n'
for nm, k in (('ColAll', 'col|fz'), ('ColCyc', 'gbr|fz'), ('ColHue', 'h180|fz'), ('ColF', 'col|f'), ('ColZ', 'col|z')): num(nm + 'One', f2(C5[k][0])); num(nm + 'Two', f2(C5[k][1]))
assert C5['col|fz'][0] < n1 and C5['col|fz'][1] < n2 and C5['col|f'][1] < C5['none|f'][1] - 10 and abs(C5['col|z'][1] - C5['none|z'][1]) < 0.5
nonperm = ['t:blur', 't:zoom', 't:grey', 't:noise']; assert all(dv(k, 'v1') < n1 and dv(k, 'v2') < n2 for k in nonperm) and dv('shuf', 'v1') < n1 and dv('shuf', 'v2') < n2 and dv('nn10', 'v1') < n1 and dv('nn10', 'v2') < n2
assert all(n2 < dv(k, 'v2') < dv('e:transp', 'v2') and dv(k, 'v1') < n1 for k in ['t:qswap', 't:hshift', 't:neg'])
num('ValNonPermTwoMin', f2(min(dv(k, 'v2') for k in nonperm))); num('ValNonPermTwoMax', f2(max(dv(k, 'v2') for k in nonperm)))
# the parts of the score with the transposed unit (val1 | val2)
R_ = DV['res']
assert R_['e:transp|f']['v2'] < R_['e:transp|fz']['v2'] and R_['e:transp|z']['v2'] < R_['e:transp|fz']['v2'] and R_['R1|fz']['v2'] < R_['e:transp|fz']['v2'] and R_['nod|fz']['v2'] < R_['e:transp|fz']['v2']
idg = lambda k, i: DV['res'][k + '|fz']['id2'][i]
for nm, i in (('Cten', 0), ('Svhn', 1), ('In', 3)): g_ = [idg('e:' + k, i) - idg('none', i) for k in SWAP]; assert min(g_) > 1.5; num(f'SymidSwapGain{nm}Min', rd(math.floor(min(g_) * 10 + 1e-6) / 10))
assert all(idg('e:' + k, 2) == idg('none', 2) == 100.0 for k in SWAP); fd_ = [idg('none', 4) - idg('e:' + k, 4) for k in SWAP]; assert 0 < min(fd_) and max(fd_) < 0.2; num('SymidFmDropMin', f2(min(fd_))); num('SymidFmDropMax', f2(max(fd_)))
assert idg('e:vflip', 1) < idg('none', 1) and idg('e:hflip', 1) < idg('none', 1)
assert R_['R100|fz']['v1'] > R_['e:transp|fz']['v1'] and max(R_[k + '|fz']['v2'] for k in ('R1', 'R10', 'R100', 'R1000')) < R_['e:transp|fz']['v2']
assert R_['exp12|fz']['v1'] < R_['e:transp|fz']['v1'] and R_['exp12|fz']['v2'] < R_['e:transp|fz']['v2'] and R_['exp21|fz']['v1'] > R_['e:transp|fz']['v1'] and R_['exp21|fz']['v2'] < R_['e:transp|fz']['v2']
num('GainFonly', f2(R_['e:transp|fz']['v2'] - R_['e:transp|f']['v2'])); num('ValNoneFOne', f2(R_['none|f']['v1'])); num('ValNoneFTwo', f2(R_['none|f']['v2'])); num('ValNoneZOne', f2(R_['none|z']['v1'])); num('ValNoneZTwo', f2(R_['none|z']['v2']))
# full bank on val: the transposed unit, no unit, seven copies, the input's own transposed copy (two passes)
F_ = SK
for nm, k in (('FullTr', 'tr'), ('FullNone', 'none'), ('FullSeven', 'seven'), ('Own', 'own')): num(f'Val{nm}One', f2(F_[k]['v1'])); num(f'Val{nm}Two', f2(F_[k]['v2']))
assert F_['own']['v1'] < F_['tr']['v1'] and F_['own']['v2'] < F_['tr']['v2'] and F_['seven']['v2'] < F_['tr']['v2']

# ---------------------------------------------------------------- the output of the trained denoiser (train images)
r25 = lambda t: dict(zip(ORI, EQ['res'][t]['sig']['0.2512']['rel'])); r01 = lambda t: dict(zip(ORI, EQ['res'][t]['sig']['0.01']['rel'])); EQT = [t for t in TAGS if t != 'l6svhn']
assert all(min(r25(t), key=r25(t).get) == 'hflip' for t in EQT) and all(r25(t)['transp'] > 1.25 * r25(t)['hflip'] for t in TAGS)
num('EqTrMin', rd(min(r25(t)['transp'] for t in TAGS), 3)); num('EqTrMax', rd(max(r25(t)['transp'] for t in TAGS), 3)); num('EqHfMin', rd(min(r25(t)['hflip'] for t in EQT), 3)); num('EqHfMax', rd(max(r25(t)['hflip'] for t in EQT), 3))
num('EqTrHfMin', f2(min(r25(t)['transp'] / r25(t)['hflip'] for t in TAGS))); num('EqTrHfMax', f2(max(r25(t)['transp'] / r25(t)['hflip'] for t in TAGS)))
num('EqLowTrHfMin', f2(min(r01(t)['transp'] / r01(t)['hflip'] for t in TAGS))); num('EqLowTrHfMax', f2(max(r01(t)['transp'] / r01(t)['hflip'] for t in TAGS))); assert all(r01(t)['transp'] > r01(t)['hflip'] for t in TAGS)

# ---------------------------------------------------------------- supplement: configuration, time, test', every pair
MODEL = {'edmc10': ('EDM (VP, DDPM++)', 34, 'decoder, $8{\\times}8$'), 'l6svhn': ('VP-SDE', 13, 'decoder, $8{\\times}8$'),
         'dpceleba': ('iDDPM', 33, 'decoder, $8{\\times}8$'), 'in64': ('EDM2-XS (unconditional)', 37, 'decoder, $8{\\times}8$'), 'fmnist': ('U-Net with EDM preconditioning (trained by us)', 29, 'encoder, $8{\\times}8$')}
NTR = {'edmc10': '50,000', 'l6svhn': '50,000', 'dpceleba': '50,000', 'in64': '10,000', 'fmnist': '50,000'}; RES = {'edmc10': '$32{\\times}32$', 'l6svhn': '$32{\\times}32$', 'dpceleba': '$32{\\times}32$', 'in64': '$64{\\times}64$', 'fmnist': '$32{\\times}32$'}
L = ['% written by tables/main_results.py']
for t in TAGS:
    m, nb, part = MODEL[t]; u, a, x = S['blocks'][t]; d = S['dims'][t]; assert BLK[t]['iu'] == u and BLK[t]['ix'] == x and len(BLK[t]['lab']) == nb
    L.append(f"{NAME[t]} & {RES[t]} & {m} & {NTR[t]} & {nb} & {u + 1} ({part}) & {rd(auc_(t, 'transp'))} & {x + 1} & {rd(d['f'])} & {rd(d['z'])}\\\\" + ('\\bottomrule' if t == TAGS[-1] else ''))
W['supp_models.tex'] = '\n'.join(L) + '\n'
BR = J('blkrule')                                                                         # full-precision record of the block rule with the transposition alone (main/blkrule.json)
for t in TAGS: assert BR[t]['iu'] == BLK[t]['iu'] and rd(BR[t]['tr_iu']) == rd(BLK[t]['tr'][BLK[t]['iu']]) and rd(BR[t]['tr_max']) == rd(max(BLK[t]['tr'])), t
same_u = [t for t in TAGS if BR[t]['tr_argmax'] == BR[t]['iu']]; num('NSameU', str(len(same_u))); assert [t for t in TAGS if t not in same_u] == ['dpceleba'] and abs(BR['dpceleba']['tr_argmax'] - BR['dpceleba']['iu']) == 1
num('CelebTrAtU', rd(BR['dpceleba']['tr_iu'], 2)); num('CelebTrBest', rd(BR['dpceleba']['tr_max'], 2))

# ---------------------------------------------------------------- the confirmation split (main/testd*.json): TRD, the same without the unit, and the two heads of CFS
CD = J('testd'); CP = J('testd_pairs'); CS = J('testd_sets')['data']; OD = CD['TRD']; assert CD['n_pairs'] == 51 and CD['seeds'] == [0, 1, 2] and max(max(v) for v in CD['code_path_check'].values()) == 0
for t in TAGS: assert set(CP[t]) == set(P[t]), t
num('OursD', rd(OD['mean'])); num('OursLoD', rd(OD['ci'][0])); num('OursHiD', rd(OD['ci'][1])); num('UdD', rd(OD['vflip_mean'])); num('HfD', rd(OD['hflip_mean'])); num('FprD', rd(OD['fpr_mean']))
for nm, r in (('Prior', 'CFS-kNN'), ('Diag', 'CFS'), ('NoUnit', 'no unit')):
    x = CD['rows'][r]; num(f'{nm}D', rd(x['mean'])); num(f'{nm}UdD', rd(x['vflip_mean'])); num(f'{nm}FprD', rd(x['fpr_mean'])); num(f'Gap{nm}D', rd(x['d5'][0])); num(f'Gap{nm}LoD', rd(x['d5'][1])); num(f'Gap{nm}HiD', rd(x['d5'][2]))
    w = x['wtl']; num(f'{nm}WinD', str(w[0])); num(f'{nm}TieD', str(w[1])); num(f'{nm}LossD', str(w[2])); assert sum(w) == 51 and x['d5'][1] > 0 and x['mean'] < OD['mean'], r     # the interval of every difference excludes zero
assert CD['rows']['CFS-kNN']['wtl'][2] == 0 and CD['rows']['no unit']['wtl'][2] == 0 and abs(OD['mean'] - O['mean']) <= 0.15 and OD['fpr_mean'] < 0.5 * CD['rows']['CFS-kNN']['fpr_mean']
for i, t in enumerate(TAGS): num(f'Ours{SID[t]}D', rd(OD['ids'][i]))
num('ConfFiles', str(len(CS))); num('ConfImages', f"{sum(v['n'] for v in CS.values()):,}".replace(',', '{,}')); REU = {n: v['reused'] for n, v in CS.items() if v['reused']}; num('ConfReuseChund', str(REU['cifar100_test']))
assert all(v['n'] == 500 for v in CS.values()) and REU == {'cifar10_test': 500, 'textures': 500, 'synth_noise': 500, 'synth_const': 500, 'g32_synth_noise': 500, 'g32_synth_const': 500, 'cifar100_test': REU['cifar100_test']}
FRESH = {t: [o for o in NAT[t] if o not in REU] for t in TAGS if IDD[t] not in REU}; assert list(FRESH) == ['l6svhn', 'dpceleba', 'in64', 'fmnist'] and [len(v) for v in FRESH.values()] == [6, 6, 7, 4]   # natural pairs with no reused image
num('ConfFreshPairs', str(sum(len(v) for v in FRESH.values())))
for nm, j in (('Ours', 0), ('NoUnit', 1), ('Prior', 3)): num(f'ConfFresh{nm}', rd(mean([mean([CP[t][o]['full'][j] for o in FRESH[t]]) for t in FRESH])))
assert float(NUM['ConfFreshOurs']) > float(NUM['ConfFreshNoUnit']) > float(NUM['ConfFreshPrior'])
rest = mean([T['A trained']['ids'][i] - O['ids'][i] for i in (0, 1, 2, 4)]); assert rest > 0 and O['ids'][3] - T['A trained']['ids'][3] > 5 and T['A trained']['vflip_mean'] > O['vflip_mean']; num('TrainedRestGap', rd(rest))   # the higher mean of TRD comes from ImageNet-64 alone

def cc(x, v): return ('\\cellcolor{firstblue}' if v in ('w', 'h') else ('\\cellcolor{lossred}' if v in ('l', 'x') else '')) + rd(x)

for nm, k in (('HistInDist', 'in64|logr'), ('HistInOurs', 'in64|tra'), ('HistCtenDist', 'edmc10|logr'), ('HistCtenOurs', 'edmc10|tra')): num(nm, rd(FD['hist'][k]['auroc']))

# ---------------------------------------------------------------- Figure: per block, how well the copies under three symmetries are told from the upright train images (train images only)
L = ['% written by tables/main_results.py from main/blkslim.json (5,000 train images per ID data set, noise seed 0; maximum over the neighbour rank R)', '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=5 by 1, horizontal sep=7.5mm}, width=41mm, height=33mm, clip mode=individual, tick label style={font=\\figlab}, title style={font=\\scriptsize, yshift=0.3mm, text height=1.6ex, text depth=0.3ex},',
     '  xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={Block (input $\\rightarrow$ output)}, every axis plot/.append style={line width=0.7pt},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=3, /tikz/every even column/.append style={column sep=3mm}}]']
cs = lambda v: ' '.join(f'({i + 1},{x})' for i, x in enumerate(v))
for j, t in enumerate(TAGS):
    b = BLK[t]; L.append(f"\\nextgroupplot[title={{{NAME[t]}}}" + (', ylabel={Discriminability (AUROC, \\%)}, legend to name=blkleg' if j == 0 else '') + ']')
    L.append(f"\\draw[black!55, densely dotted, line width=0.6pt] (axis cs:{b['iu'] + 1},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{b['iu'] + 1},\\pgfkeysvalueof{{/pgfplots/ymax}}) node[pos=1, above, inner sep=1pt, font=\\figlab, text=black!75] {{$b_1$}};")
    L.append(f"\\addplot[navyc] coordinates {{{cs(b['tr'])}}};"); L.append(f"\\addplot[black, densely dashed] coordinates {{{cs(b['r2'])}}};"); L.append(f"\\addplot[redc] coordinates {{{cs(b['hf'])}}};")
    if j == 0: L.append('\\legend{transposition, rotation by $180^{\\circ}$, left--right flip}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{blkleg}']; W['figs/fig_blk.tex'] = '\n'.join(L) + '\n'

VS = ['s002', 's005', 's010', 's020', 's050']; assert max(VS, key=lambda v: SM['sig5'][v][1]) == 's010' and all(SM['sig'][t]['s050'][3] >= SM['sig'][t]['s002'][3] for t in TAGS) and abs(SM['sig5']['s010'][1] - dv('e:transp', 'v2')) < 0.006
PQ = SM['pairs']['in64']; num('SsbLo', rd(PQ['in64_ssb_hard'][0])); num('SsbRef', rd(PQ['in64_ssb_hard'][2])); num('SsbHi', rd(PQ['in64_ssb_hard'][4])); num('InatLo', rd(PQ['in64_inaturalist'][0])); num('InatRef', rd(PQ['in64_inaturalist'][2])); num('InatHi', rd(PQ['in64_inaturalist'][4]))
# colour units per ID data set (main/col_ids.json): they reproduce the five-data-set means of summary_m.json; the unit is void on the single-channel FashionMNIST
CI = J('col_ids')
for k in ('none|fz', 'tr|fz', 'gbr|fz', 'col|fz', 'h180|fz', 'none|f', 'col|f', 'none|z', 'col|z'):
    for i in (0, 1): assert abs(sum(CI[t][k][i] for t in TAGS) / 5 - C5[k][i]) < 0.006, k
for t in ('edmc10', 'l6svhn', 'in64'):
    for k in ('gbr|fz', 'col|fz', 'h180|fz'): assert CI[t][k][0] < CI[t]['none|fz'][0] and CI[t][k][1] < CI[t]['none|fz'][1], (t, k)
    assert CI[t]['col|f'][0] < CI[t]['none|f'][0] and CI[t]['col|f'][1] < CI[t]['none|f'][1], t
for k in ('gbr|fz', 'col|fz', 'h180|fz'): assert CI['fmnist'][k] == CI['fmnist']['none|fz'] and abs(CI['dpceleba'][k][1] - CI['dpceleba']['none|fz'][1]) < 0.01, k
assert CI['in64']['col|z'][1] > CI['in64']['none|z'][1] and CI['edmc10']['col|z'][1] < CI['edmc10']['none|z'][1] and CI['l6svhn']['col|z'][1] < CI['l6svhn']['none|z'][1]     # the effect on z is mixed
assert CI['edmc10']['tr|fz'][0] < CI['edmc10']['none|fz'][0] and all(CI[t]['tr|fz'][1] > CI[t]['none|fz'][1] - 0.02 for t in TAGS)                                                      # val1 of CIFAR-10 is the one case where the transposed unit is below no unit
# ---------------------------------------------------------------- numbers under the eight symmetries of Figure 4b: lowest train-only discriminability over the five ID data sets
for nm, k in (('Hflip', 'hflip'), ('Vflip', 'vflip'), ('RotA', 'rot90'), ('RotB', 'rot180'), ('RotC', 'rot270'), ('Transp', 'transp'), ('Atransp', 'atransp')): num(f'SymMin{nm}', rd(min(auc_(t, k) for t in TAGS)))
assert all(float(NUM[f'SymMin{k}']) > 76 for k in ('RotA', 'RotC', 'Transp', 'Atransp')) and all(float(NUM[f'SymMin{k}']) < 65 for k in ('Hflip', 'Vflip', 'RotB'))

# ---------------------------------------------------------------- supplement: every pair.  (1) confirmation split: AUROC and FPR95 of the four rows evaluated there
L = ['% written by tables/main_results.py from main/testd_pairs.json (the confirmation split; mean of three noise seeds)']
for t in TAGS:
    order = NAT[t] + [k for k in CP[t] if 'synth' in k] + [IDD[t] + '__vflip', '__hflip']; assert set(order) == set(CP[t]), t
    for j, o in enumerate(order):
        c = CP[t][o]; name = 'Vertical flip' if o.endswith('__vflip') else ('Left--right flip$^{\\S}$' if o == '__hflip' else SETN[o]); assert rd(c['full'][0]) == rd(c['o']) and [rd(c['full'][i]) for i in (1, 2, 3)] == [rd(c[k][0]) for k in 'nck'], (t, o)
        cells = [f"\\textbf{{{rd(c['o'])}}}", cc(*c['n']), cc(*c['c']), cc(*c['k'])] + [rd(v) for v in c['fpr']]
        L.append((f'\\multirow{{{len(order)}}}{{*}}{{{NAME[t]}}}' if j == 0 else '') + f' & {name} & ' + ' & '.join(cells[:4]) + ' & & ' + ' & '.join(cells[4:]) + '\\\\')
    L.append('\\bottomrule' if t == TAGS[-1] else '\\midrule')
W['supp_pairs_conf.tex'] = '\n'.join(L) + '\n'
for i, r in ((0, None), (1, 'no unit'), (2, 'CFS'), (3, 'CFS-kNN')):                                  # the per-pair values reproduce the rows of the main table
    ids = [mean([CP[t][o]['full'][i] for o in NAT[t]]) for t in TAGS]; x = OD if r is None else CD['rows'][r]; fp = mean([mean([CP[t][o]['fpr'][i] for o in NAT[t]]) for t in TAGS])
    assert [rd(v) for v in ids] == [rd(v) for v in x['ids']] and rd(mean(ids)) == rd(x['mean']) and abs(fp - x['fpr_mean']) < 0.06, (r, ids, x['ids'], fp, x['fpr_mean'])
# (2) test split: TRD, the score without the unit, the ten prior methods and the trained configuration (AUROC and FPR95)
PQ2 = J('prior_pairs_test'); CQ2 = J('cfs_pairs_test'); UQ2 = J('trd_pairs_test'); assert PQ2['split'] == CQ2['split'] == UQ2['split'] == 'test2'
def pv(t, o, m, q='auroc'):                                                                               # CFS: the re-run with per-image scores (the rows of the paper); the other eight and the trained configuration: stored values
    return UQ2[q][t][o][m] if m in ('TRD', 'no unit') else (CQ2[q][t][o][m] if m in ('CFS', 'CFS-kNN') else PQ2[q][t][o][m])
COLS = ['TRD', 'no unit'] + PRIOR + ['A trained']; nloss = {m: 0 for m in PRIOR + ['A trained']}; nwin = dict(nloss); losspairs = set()
LA = ['% written by tables/main_results.py from main/trd_pairs_test.json, main/prior_pairs_test.json and main/cfs_pairs_test.json (the test split): AUROC']; LF = [LA[0].replace('AUROC', 'FPR95')]
for t in TAGS:
    order = NAT[t] + [k for k in P[t] if 'synth' in k] + [IDD[t] + '__vflip']; assert set(order) == set(PQ2['auroc'][t]) == set(k for k in P[t] if k != '__hflip'), t
    for j, o in enumerate(order):
        e = P[t][o]; name = 'Vertical flip' if o.endswith('__vflip') else SETN[o]; ours = pv(t, o, 'TRD'); best = max(float(rd(pv(t, o, m))) for m in PRIOR); top = max(best, float(rd(ours)))
        assert rd(ours) == rd(e['o']) and rd(pv(t, o, 'no unit')) == rd(e['n'][0]) and rd(pv(t, o, 'CFS-kNN')) == rd(e['k'][0]) and rd(pv(t, o, 'A trained')) == rd(e['a'][0]) and rd(best) == rd(e['b'][0]), (t, o)
        cells = [(f"\\textbf{{{rd(ours)}}}" if float(rd(ours)) == top else rd(ours)), rd(pv(t, o, 'no unit'))]
        for m in PRIOR + ['A trained']:
            v = pv(t, o, m); d = ours - v; lose = d <= -0.05; nloss[m] += lose; nwin[m] += d >= 0.05; r_ = float(rd(v))
            if m in PRIOR: losspairs |= {(t, o)} if lose else set()
            cells.append(('\\cellcolor{lossred}' if lose and m in PRIOR else '') + (f'\\textbf{{{rd(v)}}}' if r_ == top and m in PRIOR else rd(v)) + ('$^{\\dagger}$' if r_ == best and m in PRIOR else ''))
        head = (f'\\multirow{{{len(order)}}}{{*}}{{{NAME[t]}}}' if j == 0 else '') + f' & {name} & '
        LA.append(head + ' & '.join(cells[:-1]) + '\\\\'); LF.append(head + ' & '.join(rd(pv(t, o, m, 'fpr')) for m in COLS[:-1]) + '\\\\')
    LA.append('\\bottomrule' if t == TAGS[-1] else '\\midrule'); LF.append(LA[-1])
W['supp_pairs_test.tex'] = '\n'.join(LA) + '\n'; W['supp_pairs_testf.tex'] = '\n'.join(LF) + '\n'
for m in PRIOR + ['A trained']:                                                                           # the cells reproduce the rows of Table 1 (per-ID means, FPR95) and its win/tie/loss counts
    ids = [mean([pv(t, o, m) for o in NAT[t]]) for t in TAGS]; fp = mean([mean([pv(t, o, m, 'fpr') for o in NAT[t]]) for t in TAGS])
    assert [rd(v) for v in ids] == [rd(v) for v in T[m]['ids']] and abs(fp - T[m]['fpr_mean']) < 0.06, (m, ids, T[m]['ids'], fp, T[m]['fpr_mean'])
    assert [nwin[m], 51 - nwin[m] - nloss[m], nloss[m]] == T[m]['cmp'], (m, nwin[m], nloss[m], T[m]['cmp'])
for m, x in (('TRD', O), ('no unit', T['no orbit'])):
    ids = [mean([pv(t, o, m) for o in NAT[t]]) for t in TAGS]; fp = mean([mean([pv(t, o, m, 'fpr') for o in NAT[t]]) for t in TAGS]); assert [rd(v) for v in ids] == [rd(v) for v in x['ids']] and abs(fp - x['fpr_mean']) < 0.06, m
# pairs on which some prior method is at least 0.05 points above TRD (plain rule, no interval): all but two have SVHN as the ID data set; the two others are FashionMNIST pairs on which the kNN head of CFS is higher within the bootstrap interval
rest = sorted(k for k in losspairs if k[0] != 'l6svhn'); num('NLossPlain', str(len(losspairs))); num('NLossPlainSvhn', str(len(losspairs) - len(rest))); num('NLossPlainRest', str(len(rest)))
assert int(NUM['NLossPlainSvhn']) == int(NUM['NLossPairs']) == int(NUM['NLossSvhn']) and len(rest) == 2 and all(t == 'fmnist' and P[t][o]['b'][1:] == ['CFS-kNN', 't'] and P[t][o]['k'][1] == 't' for t, o in rest), rest
assert all(sum(UQ2['auroc'][t][o]['TRD'] - pv(t, o, m) <= -0.05 for m in PRIOR) == 1 for t, o in rest)                                    # on these two pairs the kNN head of CFS is the only prior method above TRD
gp = sorted(pv(t, o, 'CFS-kNN') - UQ2['auroc'][t][o]['TRD'] for t, o in rest); num('LossFmGapMin', rd(gp[0])); num('LossFmGapMax', rd(gp[1]))
# ---------------------------------------------------------------- supplement S.4: ImageNet-1K at 256x256 with the ADM model; main/u256.json
Q = J('u256'); QC, QF, QT = Q['cmp'], Q['full'], Q['time']; TR = dict(QT['rows'])
U2 = TT2['u256']                                                                                   # CFS with the fp16 network like every other row
TR['CFS (diag)'] = dict(TR['CFS (diag)'], sec_per_image=U2['sec']['cfs_diag']); TR['CFS (kNN head)'] = dict(TR['CFS (kNN head)'], sec_per_image=U2['sec']['cfs_knn'])   # the whole pass, as proposed
QCFS = rd(U2['fraction']['cpass_over_full'], 2)
QSETS = ['ssb_hard', 'ninco', 'inaturalist', 'textures', 'openimage_o']; QPRIOR = ['CFS (diag)', 'CFS (kNN head)', 'MSMA*', 'DiffPath', 'GEPC']
QLAB = {'CFS (diag)': 'CFS', 'CFS (kNN head)': 'CFS-kNN', 'MSMA*': 'MSMA-style',
        'DiffPath': 'DiffPath', 'GEPC': 'GEPC'}
QCOLS = [('pairs', 'ssb_hard'), ('pairs', 'ninco'), ('near', None), ('pairs', 'inaturalist'), ('pairs', 'textures'), ('pairs', 'openimage_o'), ('far', None), ('near_fpr95', None), ('far_fpr95', None)]
qv = lambda r, c: float(QC['R'][r][c[0]] if c[1] is None else QC['R'][r][c[0]][c[1]]); qlow = lambda c: c[0].endswith('fpr95')
qbest = {c: (min if qlow(c) else max)(qv(r, c) for r in QPRIOR) for c in QCOLS}
assert all(abs(QC['R'][r]['near'] - mean([QC['R'][r]['pairs'][k] for k in QSETS[:2]])) < 1e-9 and abs(QC['R'][r]['far'] - mean([QC['R'][r]['pairs'][k] for k in QSETS[2:]])) < 1e-9 for r in QC['R'])
assert set(QC['n'].values()) == {1000} and QC['R']['TRD']['seeds'] == QC['R']['CFS (diag)']['seeds'] == [0, 1, 2] and QC['R']['GEPC']['seeds'] == [0]
def qcell(r, c):
    v = qv(r, c); s = rd(v)
    if r == 'TRD': return f'\\cellcolor{{firstblue}}\\textbf{{{s}}}' if ((v <= qbest[c]) if qlow(c) else (v >= qbest[c])) else s
    return s + ('$^{\\dagger}$' if r in QPRIOR and v == qbest[c] else '')
QFRAC = rd(QT['trd_fraction']['stopped_over_full'], 2)
def qpass(r):
    if r in ('TRD', 'no unit'): return f'{QFRAC}$^{{\\ddagger}}$'
    n = TR[r]['nfe_per_image']; assert abs(n - round(n)) < 1e-9, (r, n); return str(int(round(n)))
qsec = lambda r: sig2(TR[r]['sec_per_image'])
assert TR['TRD']['nfe_per_image'] == TR['no unit']['nfe_per_image'] == 1 and TR['DiffPath']['nfe_per_image'] == TR['MSMA*']['nfe_per_image'] == 10 and TR['CFS (diag)']['nfe_per_image'] == 1
assert all(e['gpu'] == 'NVIDIA GeForce RTX 2080 Ti' for e in QT['env'].values())
L = ['% written by tables/main_results.py from main/u256.json: ImageNet-1K at 256x256 (ADM), 1,000 images per set, the same images for every row; seconds per image on one RTX 2080 Ti']
for r in QPRIOR: L.append(f'{QLAB[r]} & ' + ' & '.join(qcell(r, c) for c in QCOLS) + f' & {qpass(r)} & {qsec(r)}\\\\' + ('\\midrule' if r == QPRIOR[-1] else ''))
L.append('No unit (distance only) & ' + ' & '.join(qcell('no unit', c) for c in QCOLS) + f" & {qpass('no unit')} & {qsec('no unit')}\\\\")
L.append('\\textbf{\\method{} (ours)} & ' + ' & '.join(qcell('TRD', c) for c in QCOLS) + f" & {qpass('TRD')} & {qsec('TRD')}\\\\\\bottomrule")
W['supp_u256.tex'] = '\n'.join(L) + '\n'
man = lambda n: f'{n:,}'
QG = Q['cfg']; num('UtNb', str(QG['n_blocks'])); num('UtU', str(QG['i_U'] + 1)); num('UtX', str(QG['i_X'] + 1)); num('UtResU', str(QG['res_U'])); assert QG['n_bank'] == 10000 and QG['sigma'] == 0.01
num('UtDf', rd(QF['d_g']['0'][0])); num('UtDz', rd(QF['d_g']['0'][1])); num('UtTrU', rd(Q['sym']['at_U'][Q['sym']['order'].index('transp')])); assert Q['sym']['upright'] == QG['i_U']
for nm, r in (('Knn', 'CFS (kNN head)'), ('Diag', 'CFS (diag)'), ('Ms', 'MSMA*'), ('Dp', 'DiffPath'), ('Gp', 'GEPC'), ('Nu', 'no unit')):
    for h in ('near', 'far'): lo, hi = QC['ci'][f'TRD - {r} {h}']; num(f'UtCi{nm}{h.capitalize()}Lo', rd(lo)); num(f'UtCi{nm}{h.capitalize()}Hi', rd(hi))
assert all(v[0] > 0 for v in QC['ci'].values()) and max(QPRIOR, key=lambda r: QC['R'][r]['near']) == 'CFS (kNN head)' and max(QPRIOR, key=lambda r: QC['R'][r]['far']) == 'CFS (diag)'
assert [c for c in QCOLS if qcell('TRD', c).startswith('\\cellcolor')] == [c for c in QCOLS if c != ('pairs', 'openimage_o')] and max(QPRIOR, key=lambda r: QC['R'][r]['pairs']['openimage_o']) == 'CFS (diag)'
num('UtSecBurst', qsec('TRD')); num('UtSecFull', sig2(QT['full_pass_fp16']['sec_per_image'])); num('UtFrac', QFRAC); num('UtSecCfsHalf', sig2(QT['cfs_fp16']['diag']['sec_per_image'])); num('UtSecCfs', qsec('CFS (diag)')); num('UtFracCfs', QCFS)
rat = lambda r: TR[r]['sec_per_image'] / TR['TRD']['sec_per_image']; SLOW = ('MSMA*', 'DiffPath', 'GEPC')
num('UtRatioCfs', rd(rat('CFS (diag)'), 0)); num('UtRatioMin', rd(min(rat(r) for r in SLOW), 0)); num('UtRatioMax', rd(max(rat(r) for r in SLOW), 0)); num('UtGepcNfe', qpass('GEPC'))
num('UtGepcT', ', '.join(str(t) for t in QC['cost']['GEPC']['t'])); num('UtGepcKept', ', '.join(str(t) for t in QC['cost']['GEPC']['kept_t']))
assert QC['cost']['DiffPath']['gmm'] == {'GMM__covariance_type': 'diag', 'GMM__max_iter': 200, 'GMM__n_components': 50} and QC['cost']['MSMA*']['gmm'] == {'GMM__covariance_type': 'tied', 'GMM__max_iter': 200, 'GMM__n_components': 50}
FR = QF['R']; num('UtFullNear', rd(FR['trd']['near'])); num('UtFullFar', rd(FR['trd']['far'])); num('UtFullNuNear', rd(FR['nounit']['near'])); num('UtFullNuFar', rd(FR['nounit']['far']))
for h in ('near', 'far'): lo, hi = QF['ci'][f'trd - nounit {h}']; num(f'UtFullGain{h.capitalize()}Lo', rd(lo)); num(f'UtFullGain{h.capitalize()}Hi', rd(hi))
num('UtFullNid', man(QF['n']['imagenet'])); no = [QF['n'][k] for k in QSETS]; num('UtFullNoodMin', man(min(no))); num('UtFullNoodMax', man(max(no))); assert QF['seeds'] == [0, 1, 2]
num('UtFreshNear', rd(QF['fresh']['trd']['near'])); num('UtFreshFar', rd(QF['fresh']['trd']['far']))
ns = [1000, 2000, 5000, 10000, 20000, 50000, 100000]; BK = Q['bank']; bn = [BK[f'N={n} trd']['near'] for n in ns]; bf_ = [BK[f'N={n} trd']['far'] for n in ns]; uf = [BK[f'N={n} nounit']['far'] for n in ns]
num('UtBankNearMin', rd(min(bn))); num('UtBankNearMax', rd(max(bn))); num('UtBankFarMin', rd(min(bf_))); num('UtBankFarMax', rd(max(bf_))); num('UtBankNuFarFirst', rd(uf[0])); num('UtBankNuFarLast', rd(uf[-1]))
CT = Q['ctl']['R']; num('UtHalfSsbNone', rd(CT['none']['trd']['pairs']['ssb_hard'])); num('UtHalfSsb', rd(CT['half']['trd']['pairs']['ssb_hard']))
num('UtHalfNincoNone', rd(CT['none']['trd']['pairs']['ninco'])); num('UtHalfNinco', rd(CT['half']['trd']['pairs']['ninco'])); assert CT['half']['trd']['n_id'] == 5000
PB = Q['ctl']['probe']; num('UtProbeSsb', rd(PB['ssb_hard'])); num('UtProbeMin', rd(min(PB[k] for k in QSETS[1:]))); num('UtProbeMax', rd(max(PB[k] for k in QSETS[1:])))
HD = Q['ctl']['header']; num('UtSsbShortMax', rd(HD['ssb_hard']['short_pct'][4], 0)); num('UtInShortGe', rd(100 * HD['imagenet']['frac_short_ge_256'])); assert HD['ssb_hard']['frac_short_ge_256'] == 0
# ---------------------------------------------------------------- supplement S.4, figure: the amplitude profile of the 256x256 model (main/u256_amp.json:
#   the mean over images of the amplitude of every block up to X, from the stored E3 features; 1,000 images per set, noise seed 0; ID test images as given and transposed, the five OOD sets as given)
QA = J('u256_amp'); QAR = QA['rows']; NB_ = len(QA['labels']); assert NB_ == QA['i_X'] + 1 == 27 and all(v['n'] == 1000 for v in QAR.values())
REG = [l.split('_')[1][0] for l in QA['labels']]; IM = REG.index('m'); assert REG == ['e'] * IM + ['m'] + ['d'] * (NB_ - IM - 1)          # encoder blocks, the middle block, decoder blocks up to X
avg = lambda ks, f: [mean([QAR[k][f][i] for k in ks]) for i in range(NB_)]
CURV = {f: [QAR['id'][f], QAR['transp'][f], avg(['ssb_hard', 'ninco'], f), avg(['inaturalist', 'textures', 'openimage_o'], f)] for f in ('raw_mean', 'z_mean')}
STY = ['black', 'navyc', 'redc', 'redc, densely dashed']
crd = lambda v: ' '.join(f'({i + 1},{x:.3f})' for i, x in enumerate(v))
def bline(x): return f'\\draw[black!40, densely dashed, line width=0.6pt] (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymax}});'   # the encoder / decoder boundary
def vline(x, lab, pos): return (f'\\draw[black!55, densely dotted, line width=0.6pt] (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{x},\\pgfkeysvalueof{{/pgfplots/ymax}})'
                                + (f' node[pos={pos}, {"above" if pos == 1 else "right"}, inner sep=1pt, font=\\figlab, text=black!75] {{{lab}}};' if lab else ';'))
L = ['% written by tables/main_results.py from main/u256_amp.json (ImageNet-1K at 256x256, ADM: the mean over images of the amplitude of every block up to X; 1,000 images per set, noise seed 0)',
     '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=17mm}, width=79mm, height=47mm, tick label style={font=\\figlab}, title style={font=\\scriptsize, yshift=-1.5mm, text height=1.6ex, text depth=0.3ex},',
     '  xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={Block (input $\\rightarrow$ $b_2$)}, every axis plot/.append style={line width=0.7pt},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=4, /tikz/every even column/.append style={column sep=3mm}}]']
for j, (f, title, yl) in enumerate((('raw_mean', '(a) Amplitude $a_b$', 'Mean over images'), ('z_mean', '(b) Standardized amplitude $(a_b-\\bar{a}_b)/\\mathrm{sd}_b$', None))):
    L.append(f'\\nextgroupplot[title={{{title}}}' + (f', ylabel={{{yl}}}, legend to name=ampleg]' if yl else ']'))
    L.append(bline(IM + 1)); L.append(vline(QA['i_U'] + 1, '$b_1$', 0.08))
    for v, st in zip(CURV[f], STY): L.append(f'\\addplot[{st}] coordinates {{{crd(v)}}};')
    if j == 0: L.append('\\legend{ID (test images), the same images transposed, OOD (mean of near), OOD (mean of far)}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{ampleg}']
W['figs/fig_amp256.tex'] = '\n'.join(L) + '\n'
dz = [QAR['transp']['z_mean'][i] - QAR['id']['z_mean'][i] for i in range(NB_)]
num('UtAmpTrEnc', rd(max(abs(x) for x in dz[:IM]), 2)); num('UtAmpTrDec', rd(max(abs(x) for x in dz[IM + 1:]), 2)); num('UtAmpNb', str(NB_)); num('UtAmpMid', str(IM + 1))
nz = CURV['z_mean'][2]; fz = CURV['z_mean'][3]; num('UtAmpOodPos', str(sum(1 for i in range(NB_) if nz[i] > 0 or fz[i] > 0)))
assert max(abs(x) for x in dz[:IM]) < 0.1 < max(abs(x) for x in dz[IM + 1:])
# ---------------------------------------------------------------- supplement S.2, figure: the amplitude profiles of the five ID models (main/prof5.json:
#   noise seed 0; ID test images (test2), train images transposed, natural OOD sets of the test split (mean of the set means))
PF = J('prof5')
def bound(t):                                        # x of the encoder / decoder boundary: the middle block if the model has one, else between the last encoder block and the first decoder block
    lab = BLK[t]['lab']; reg = [l[0] for l in lab]
    return (reg.index('m') + 1) if 'm' in reg else (reg.index('d') + 0.5)
cz = lambda v: ' '.join(f'({i + 1},{"nan" if x is None else f"{x:.3f}"})' for i, x in enumerate(v))
L = ['% written by tables/main_results.py from main/prof5.json (the five ID models of the main text: mean over images of the amplitude of every block up to X; noise seed 0)',
     '\\begin{tikzpicture}',
     '\\begin{groupplot}[group style={group size=5 by 2, horizontal sep=7.5mm, vertical sep=5mm}, width=41mm, height=31mm, clip mode=individual, unbounded coords=discard, tick label style={font=\\figlab}, title style={font=\\scriptsize, yshift=0.3mm, text height=1.6ex, text depth=0.3ex},',
     '  xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={Block (input $\\rightarrow$ $b_2$)}, every axis plot/.append style={line width=0.7pt},',
     '  legend style={font=\\figlab, draw=none, fill=none, legend columns=3, /tikz/every even column/.append style={column sep=3mm}}]']
for row, (suf, yl) in enumerate((('raw', 'Amplitude $a_b$'), ('z', '$(a_b-\\bar{a}_b)/\\mathrm{sd}_b$'))):
    for k, t in enumerate(TAGS):
        v = PF[t]; assert len(v['id_z']) == v['n_profile'] == v['i_X'] + 1 and BLK[t]['iu'] == v['i_U'] and BLK[t]['ix'] == v['i_X'] and v['n_id'] == 500 and v['n_bank'] == (10000 if t == 'in64' else 50000)
        L.append('\\nextgroupplot[' + (f'title={{{NAME[t]}}}, xlabel={{}}' if row == 0 else '') + (f', ylabel={{{yl}}}' if k == 0 else '') + (', legend to name=profleg' if row == 0 and k == 0 else '') + ']')
        L.append(bline(bound(t))); L.append(vline(v['i_U'] + 1, '$b_1$' if row == 0 else '', 1))
        msk = lambda w: [None if zz is None else x for x, zz in zip(w, v['id_z'])]          # the 1x1 blocks of the SVHN model (the same amplitude for every image) carry no point in either row; the line joins the blocks before and after them (unbounded coords=discard), so that the curve is not cut
        for key, st in (('id', 'black'), ('tr', 'navyc'), ('ood', 'redc')): L.append(f'\\addplot[{st}] coordinates {{{cz(msk(v[key + "_" + suf]))}}};')
        if row == 0 and k == 0: L.append('\\legend{ID test images, transposed training images, natural OOD sets (mean)}')
L += ['\\end{groupplot}', '\\end{tikzpicture}\\\\[-0.5mm]', '\\pgfplotslegendfromname{profleg}']
W['figs/fig_prof5.tex'] = '\n'.join(L) + '\n'
early = max(abs(x) for t in TAGS for x in PF[t]['tr_z'][:3] if x is not None); num('ProfTrEarlyMax', rd(early, 2)); assert early < 0.25
for t in TAGS:                                       # the largest shift of the transposed train images is in a decoder block, and there the OOD sets are shifted to the same (lower) side
    v = PF[t]; zz = [abs(x) if x is not None else -1 for x in v['tr_z']]; j = zz.index(max(zz))
    assert BLK[t]['lab'][j][0] == 'd' and v['tr_z'][j] < 0 and v['ood_z'][j] < 0, (t, j, v['tr_z'][j], v['ood_z'][j])
assert [i for i, x in enumerate(PF['l6svhn']['id_z']) if x is None] == [4, 5, 6] and all(x is not None for t in TAGS if t != 'l6svhn' for x in PF[t]['id_z'])
num('PriorHead', ' & '.join(SHORT[m] for m in PRIOR))                                                  # the column heads of the per-pair tables of the test split
open(os.path.join(STAGE, 'numbers_main.tex'), 'w').write(''.join(f'\\newcommand{{\\n{k}}}{{{v}}}\n' for k, v in NUM.items()))
for fn in W: open(os.path.join(STAGE, os.path.basename(fn)) if fn.startswith('tab_') else out(fn), 'w').write(W[fn] if fn.startswith('tab_') else revise(W[fn]))
print(len(W), 'files,', len(NUM), 'numbers')
