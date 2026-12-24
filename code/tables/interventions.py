# interventions.py -- numbers and table bodies of Sections 6.4 and 6.5 and of Appendix I: the data symmetrized (ID data of the detector, training data of the CIFAR-10
#   denoisers) and the weights permuted; also the shares beyond the relative distance 1 and the rank correlations within the OOD sets (Sections 6.2 and 6.3).
#   Input: results/interventions, results/reference, results/rv.
import json, os, re, sys, glob, numpy as np
from scipy.stats import spearmanr
from paths import OUT, out, result
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; SMALL = [t for t in TAGS if t != 'in64']
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
M = {}; mac = lambda k, v: M.__setitem__(k, str(v)); f = lambda x, n: f'{x:.{n}f}'; pm = lambda x, n: f'{0:.{n}f}' if round(abs(x), n) == 0 else ('$+$' if x >= 0 else '$-$') + f'{abs(x):.{n}f}'   # a value that rounds to zero carries no sign
Z = np.load(result('reference', 'per_image.npz')); Z2 = np.load(result('reference', 'score_parts.npz')); E = json.load(open(result('reference', 'per_pair.json'))); PR = E['pairs']
names = lambda t: sorted({k.split('|')[1] for k in Z.files if k.startswith(t + '|')}); isnat = lambda t, n: n.startswith('fresh-') and n != 'fresh-' + IDN[t] and '__' not in n and 'synth' not in n

# ---- the threshold 1 for ImageNet-64 (both descriptors, val2; as akOne* of tables/reference.py for the four 32x32 data sets)
def ld(t, n): d = Z2[f'{t}|d']; return (d[0] * (Z2[f'{t}|{n}|A_f'] + Z2[f'{t}|{n}|U_f']) + d[1] * (Z2[f'{t}|{n}|A_z'] + Z2[f'{t}|{n}|U_z'])) / float(d.sum())
one = {t: (100 * float((np.exp(-ld(t, 'fresh-' + IDN[t])) > 1).mean()), 100 * float(np.mean([(np.exp(-ld(t, n)) > 1).mean() for n in names(t) if isnat(t, n)]))) for t in TAGS}
mac('rwOneIdIn', f(one['in64'][0], 0)); mac('rwOneOodIn', f(one['in64'][1], 0)); print('beyond 1 (ID, OOD):', {t: tuple(round(v) for v in one[t]) for t in TAGS})

# ---- within one OOD set: rank correlation of the input's own transposition distance t(x) with the reference part s_tau(x) (val2, the 38 natural sets)
rho = [float(spearmanr(Z[f'{t}|{n}|t'], Z[f'{t}|{n}|st'])[0]) for t in TAGS for n in names(t) if isnat(t, n)]; assert len(rho) == 38
mac('rwRhoOodLo', f(min(rho), 2)); mac('rwRhoOodMed', f(float(np.median(rho)), 2)); mac('rwRhoOodHi', f(max(rho), 2)); print('rho within OOD sets: min %.2f median %.2f max %.2f' % (min(rho), np.median(rho), max(rho)))

# ---- val1 and val2: pairs that gain, and the mean gain of val1 without the six pairs that lose
for sp, a in (('val1', 'One'), ('val2', 'Two')):
    g = np.array([p['trd'] - p['none'] for p in PR if p['split'] == sp]); mac(f'rwVal{a}N', len(g)); mac(f'rwVal{a}Pos', int((g > 0).sum())); mac(f'rwVal{a}Med', f(float(np.median(g)), 1))
    if sp == 'val1': lose = g < -1; assert lose.sum() == 6; mac('rwValOneRestN', int((~lose).sum())); mac('rwValOneRestGain', f(float(g[~lose].mean()), 1))
    print(sp, 'pairs', len(g), 'gain > 0:', int((g > 0).sum()), 'median %.2f' % np.median(g), 'mean %.2f' % g.mean(), '| without the pairs that lose %.2f' % g[g > -1].mean())

# ---- shuffled weights: the transposition and the left-right flip as references (val1 | val2; means of the five denoisers)
pf = sorted(glob.glob(result('interventions', 'weights_*.json'))); assert len(pf) == 5, pf
P = {os.path.basename(p)[8:-5]: json.load(open(p)) for p in pf}; pv = lambda t, k, i: P[t]['up']['mean'][k][i]; mean5 = lambda k, i: float(np.mean([pv(t, k, i) for t in TAGS]))
old = {t: json.load(open(result('rv', f'random_{t}.json')))['TRD'] for t in TAGS}; assert all(max(abs(np.array(old[t]['tau']) - np.array(P[t]['up']['mean']['T']))) < 1e-6 for t in TAGS), 'differs from results/rv'
REF = {t: json.load(open(result('reference', f'maps_{t}.json')))['res'] for t in TAGS}; au = lambda g, v: float(np.mean([REF[t][g][v] for t in TAGS]))
for i, a in ((0, 'One'), (1, 'Two')):
    v = 'val1' if i == 0 else 'val2'
    for k, b in (('T', 'T'), ('flip', 'Flip'), ('shuf', 'Shuf')): mac(f'rwPerm{b}Gain{a}', pm(mean5(k, i) - mean5('none', i), 1)); mac(f'rwPerm{b}{a}', f(mean5(k, i), 1))
    mac(f'rwPermNone{a}', f(mean5('none', i), 1)); mac(f'rwPermFT{a}', pm(mean5('f_T', i) - mean5('f_none', i), 1)); mac(f'rwPermFFlip{a}', pm(mean5('f_flip', i) - mean5('f_none', i), 1))
    mac(f'rwPermTAbs{a}', f(mean5('T', i) - mean5('none', i), 1)); mac(f'rwPermFlipAbs{a}', f(mean5('none', i) - mean5('flip', i), 1)); mac(f'rwPermShufAbs{a}', f(mean5('none', i) - mean5('shuf', i), 1))          # sizes without sign, for running text
    mac(f'rwPermTUpN{a}', sum(pv(t, 'T', i) > pv(t, 'none', i) for t in TAGS)); mac(f'rwPermTOverFlipN{a}', sum(pv(t, 'T', i) > pv(t, 'flip', i) for t in TAGS)); mac(f'rwPermFlipDownN{a}', sum(pv(t, 'flip', i) < pv(t, 'none', i) for t in TAGS))
    mac(f'rwPermTSigN{a}', sum(P[t]['up']['gains']['T-none'][v]['ci'][0] > 0 for t in TAGS))                                                 # denoisers whose interval of the gain lies above 0
    mac(f'rwTrFlipAbs{a}', f(au('none', v) - au('st_hflip', v), 1)); mac(f'rwTrTGain{a}', f(au('st_transp', v) - au('none', v), 1)); mac(f'rwTrNone{a}', f(au('none', v), 1))    # the trained denoisers, for comparison
mac('rwCtenNoneTwo', f(REF['edmc10']['none']['val2'], 1)); mac('rwCtenGainTwo', f(REF['edmc10']['st_transp']['val2'] - REF['edmc10']['none']['val2'], 1))
names5 = dict(zip(TAGS, ['CIFAR-10', 'SVHN', 'CelebA', 'ImageNet-64', 'FashionMNIST']))
print('shuffled weights, per denoiser (val1|val2): ' + '; '.join(f"{t} T {pv(t, 'T', 0) - pv(t, 'none', 0):+.1f}|{pv(t, 'T', 1) - pv(t, 'none', 1):+.1f} flip {pv(t, 'flip', 0) - pv(t, 'none', 0):+.1f}|{pv(t, 'flip', 1) - pv(t, 'none', 1):+.1f}" for t in TAGS))
print('   means:', {k: v for k, v in M.items() if k.startswith(('rwPerm', 'rwTr'))})
LB = [('none', 'No reference'), ('T', 'Transposition'), ('flip', 'Left--right flip'), ('shuf', 'Transposition, shuffled among images')]
rows = [('val1' if (j == 0 and i == 0) else 'val2' if j == 0 else '') + f' & {lab} & ' + ' & '.join(f(pv(t, k, i), 1) for t in TAGS) + f' & {mean5(k, i):.1f}\\\\' + ('\\addlinespace[2pt]' if (j == 3 and i == 0) else '\\bottomrule' if (j == 3 and i == 1) else '')
        for i in (0, 1) for j, (k, lab) in enumerate(LB)]
open(out('supp_permref.tex'), 'w').write('% written by tables/interventions.py from interventions/weights_*.json (do not edit by hand)\n' + '\n'.join(rows) + '\n'); print('supp_permref.tex'); print('\n'.join(rows))

# ---- the symmetry intervention on CIFAR-10: cells A (c000, upright ID), B (c050, upright ID), C (c050, symmetrised ID), D (c000, symmetrised ID)
SYF = {}
for p in sorted(glob.glob(result('interventions', 'training_data_*.json'))):
    m = re.match(r'training_data_(p00|p50)_(snap_(\d+)M|final)$', os.path.basename(p)[:-5]); assert m, p; SYF[(m.group(1), 'final' if m.group(2) == 'final' else int(m.group(3)))] = p
common = [k for k in ['final', 10, 8, 6, 4, 2, 1] if all((x, k) in SYF for x in ('p00', 'p50'))]; print('intervention files:', sorted(map(str, SYF)), '| used:', common[:1])
if common:
    k = common[0]; J0, J5 = json.load(open(SYF[('p00', k)])), json.load(open(SYF[('p50', k)])); CELL = {'A': (J0, 'up'), 'B': (J5, 'up'), 'C': (J5, 'sym'), 'D': (J0, 'sym')}
    mac('rwSymMimg', 10 if k == 'final' else k); mac('rwSymFinal', 1 if k in ('final', 10) else 0)
    blk = lambda J, b: {'enc': 'encoder', 'dec': 'decoder'}.get(J['part'][b], J['part'][b]) + f" ${J['res'][b]}{{\\times}}{J['res'][b]}$"
    for nm, J in (('Zero', J0), ('Half', J5)): mac(f'rwSymDisc{nm}', f(J['transp_at_b1'], 1)); mac(f'rwSymDiscFlip{nm}', f(J['hflip_at_b1'], 1)); mac(f'rwSymBone{nm}', blk(J, J['b1'])); mac(f'rwSymBtwo{nm}', blk(J, J['b2']))
    G = {}
    for c, (J, dsg) in CELL.items():
        R = J[dsg]
        for i, a in ((0, 'One'), (1, 'Two')):
            v = 'val1' if i == 0 else 'val2'; g = R['gains']['T-none'][v]; G[(c, v)] = (g['gain'], g['ci'][0], g['ci'][1])
            mac(f'rwSym{c}None{a}', f(R['mean']['none'][i], 1)); mac(f'rwSym{c}T{a}', f(R['mean']['T'][i], 1)); mac(f'rwSym{c}Gain{a}', pm(g['gain'], 1)); mac(f'rwSym{c}Lo{a}', pm(g['ci'][0], 1)); mac(f'rwSym{c}Hi{a}', pm(g['ci'][1], 1))
            mac(f'rwSym{c}Flip{a}', pm(R['gains']['flip-none'][v]['gain'], 1)); mac(f'rwSym{c}Shuf{a}', pm(R['gains']['shuf-none'][v]['gain'], 1))
        mac(f'rwSym{c}TauF', f(R['tau_median']['f'], 2)); mac(f'rwSym{c}TauZ', f(R['tau_median']['z'], 2)); mac(f'rwSym{c}Far', f(R['disc_bank']['T'], 1))
    for c, d, nm in (('C', 'B', 'CB'), ('D', 'A', 'DA'), ('B', 'A', 'BA')): mac(f'rwSymTauF{nm}', f(100 * CELL[c][0][CELL[c][1]]['tau_median']['f'] / CELL[d][0][CELL[d][1]]['tau_median']['f'], 0)); mac(f'rwSymTauZ{nm}', f(100 * CELL[c][0][CELL[c][1]]['tau_median']['z'] / CELL[d][0][CELL[d][1]]['tau_median']['z'], 0))
    for c in 'ABCD':                                           # sizes without sign, for running text
        R = CELL[c][0][CELL[c][1]]
        for i, a2 in ((0, 'One'), (1, 'Two')): v = 'val1' if i == 0 else 'val2'; mac(f'rwSym{c}Abs{a2}', f(abs(R['gains']['T-none'][v]['gain']), 1)); mac(f'rwSym{c}FlipAbs{a2}', f(abs(R['gains']['flip-none'][v]['gain']), 1))
    go = [G[(c, 'val2')][0] for c in 'BCD']; sh = [CELL[c][0][CELL[c][1]]['gains']['shuf-none']['val2']['gain'] for c in 'ABCD']
    if min(go) > 0: mac('rwSymRatioLo', f(G[('A', 'val2')][0] / max(go), 1)); mac('rwSymRatioHi', f(G[('A', 'val2')][0] / min(go), 1))
    mac('rwSymShufLo', pm(min(sh), 1)); mac('rwSymShufHi', pm(max(sh), 1))
    print(f'intervention at {k} Mimg, val2 gains: ' + ' '.join(f"{c} {G[(c, 'val2')][0]:+.2f} [{G[(c, 'val2')][1]:+.2f},{G[(c, 'val2')][2]:+.2f}]" for c in 'ABCD') + ' | val1: ' + ' '.join(f"{c} {G[(c, 'val1')][0]:+.2f} [{G[(c, 'val1')][1]:+.2f},{G[(c, 'val1')][2]:+.2f}]" for c in 'ABCD'))
    print('   blocks:', {n: (J['b1_name'], J['b2_name'], round(J['transp_at_b1'], 1)) for n, J in (('p00', J0), ('p50', J5))}, '| median tau f:', {c: round(CELL[c][0][CELL[c][1]]['tau_median']['f'], 3) for c in 'ABCD'}, 'z:', {c: round(CELL[c][0][CELL[c][1]]['tau_median']['z'], 2) for c in 'ABCD'})
    ci = lambda c, a: f'\\rwSym{c}Gain{a}{{}} [\\rwSym{c}Lo{a}, \\rwSym{c}Hi{a}]'; up, sy = 'upright', 'symmetrized'; bk, mx = 'upright', 'half transposed'
    DS = {'A': (bk, up), 'B': (mx, up), 'C': (mx, sy), 'D': (bk, sy)}
    rows = [f'{c} & {DS[c][0]} & {DS[c][1]} & \\rwSym{c}NoneOne & \\rwSym{c}TOne & {ci(c, "One")} & \\rwSym{c}NoneTwo & \\rwSym{c}TTwo & {ci(c, "Two")} & \\rwSym{c}FlipTwo & \\rwSym{c}ShufTwo & \\rwSym{c}TauF & \\rwSym{c}TauZ\\\\' for c in 'ABCD']
    open(out('supp_sym.tex'), 'w').write('% written by tables/interventions.py from interventions/training_data_*.json (do not edit by hand)\n' + '\n'.join(rows) + '\n'); print('supp_sym.tex')
# ---- the four cells at every stored state of the training (supp_symtrend.tex)
if common:
    rows = []
    for kk in [x for x in [1, 2, 4, 6, 8, 10, 'final'] if all((m, x) in SYF for m in ('p00', 'p50'))]:
        if kk == 10 and all((m, 'final') in SYF for m in ('p00', 'p50')): continue                     # the final state is the one after 10 million images
        Q0, Q5 = json.load(open(SYF[('p00', kk)])), json.load(open(SYF[('p50', kk)])); CC = {'A': Q0['up'], 'B': Q5['up'], 'C': Q5['sym'], 'D': Q0['sym']}
        g = lambda c: CC[c]['gains']['T-none']['val2']
        rows.append(f"{10 if kk == 'final' else kk} & {CC['A']['mean']['none'][1]:.1f} & " + ' & '.join(f"{pm(g(c)['gain'], 1)} [{pm(g(c)['ci'][0], 1)}, {pm(g(c)['ci'][1], 1)}]" for c in 'ABCD') + '\\\\')
    open(out('supp_symtrend.tex'), 'w').write('% written by tables/interventions.py from interventions/training_data_*.json (do not edit by hand)\n' + '\n'.join(rows) + '\n'); print('supp_symtrend.tex'); print('\n'.join(rows)); mac('rwSymStates', len(rows))

# ---- the detector-side cells with the five public models: A' upright ID data, D' symmetrised ID data
pb = sorted(glob.glob(result('interventions', 'id_data_*.json'))); print('public models in the two ID designs:', [os.path.basename(p)[8:-5] for p in pb])
if len(pb) == 5:
    U = {os.path.basename(p)[8:-5]: json.load(open(p)) for p in pb}; gv = lambda t, d, v: U[t][d]['gains']['T-none'][v]; mv = lambda d, k, i: float(np.mean([U[t][d]['mean'][k][i] for t in TAGS]))
    assert all(abs(U[t]['up']['mean']['none'][i] - REF[t]['none'][v]) < 0.006 and abs(U[t]['up']['mean']['T'][i] - REF[t]['st_transp'][v]) < 0.006 for t in TAGS for i, v in ((0, 'val1'), (1, 'val2'))), 'the upright design differs from reference/maps_*.json'
    for i, a in ((0, 'One'), (1, 'Two')):
        v = 'val1' if i == 0 else 'val2'
        for d, b in (('up', 'Up'), ('sym', 'Sym')):
            mac(f'rwPub{b}None{a}', f(mv(d, 'none', i), 1)); mac(f'rwPub{b}T{a}', f(mv(d, 'T', i), 1)); mac(f'rwPub{b}Gain{a}', pm(mv(d, 'T', i) - mv(d, 'none', i), 1)); mac(f'rwPub{b}Flip{a}', pm(mv(d, 'flip', i) - mv(d, 'none', i), 1)); mac(f'rwPub{b}Shuf{a}', pm(mv(d, 'shuf', i) - mv(d, 'none', i), 1))
            mac(f'rwPub{b}PosN{a}', sum(gv(t, d, v)['ci'][0] > 0 for t in TAGS)); mac(f'rwPub{b}NegN{a}', sum(gv(t, d, v)['ci'][1] < 0 for t in TAGS))      # models whose interval lies above 0 / below 0
        mac(f'rwPubDrop{a}', f((mv('up', 'T', i) - mv('up', 'none', i)) - (mv('sym', 'T', i) - mv('sym', 'none', i)), 1)); mac(f'rwPubSymAbs{a}', f(abs(mv('sym', 'T', i) - mv('sym', 'none', i)), 1))
        mac(f'rwPubBelowN{a}', sum(gv(t, 'sym', v)['ci'][1] < gv(t, 'up', v)['ci'][0] for t in TAGS))                                                   # models whose interval in D' lies entirely below that of A'
    SH = {'edmc10': 'Cten', 'l6svhn': 'Svhn', 'dpceleba': 'Celeb', 'in64': 'In', 'fmnist': 'Fm'}
    for t in TAGS:
        for d, bb in (('up', 'Up'), ('sym', 'Sym')):
            for i, a2 in ((0, 'One'), (1, 'Two')):
                g = gv(t, d, 'val1' if i == 0 else 'val2'); mac(f'rwPub{SH[t]}{bb}Gain{a2}', pm(g['gain'], 1)); mac(f'rwPub{SH[t]}{bb}Lo{a2}', pm(g['ci'][0], 1)); mac(f'rwPub{SH[t]}{bb}Hi{a2}', pm(g['ci'][1], 1)); mac(f'rwPub{SH[t]}{bb}None{a2}', f(U[t][d]['mean']['none'][i], 1))
    for t in TAGS:                                              # per OOD set of val2: the gain with symmetrised ID data
        gs = [U[t]['sym']['pairs']['T']['val2'][n] - U[t]['sym']['pairs']['none']['val2'][n] for n in U[t]['sets']['val2']]
        mac(f'rwPub{SH[t]}SetN', len(gs)); mac(f'rwPub{SH[t]}SetPosN', sum(g > 0 for g in gs)); mac(f'rwPub{SH[t]}SetLo', pm(min(gs), 1)); mac(f'rwPub{SH[t]}SetHi', pm(max(gs), 1))
    print('   val2 gains up | sym: ' + '; '.join(f"{t} {gv(t, 'up', 'val2')['gain']:+.2f} [{gv(t, 'up', 'val2')['ci'][0]:+.2f},{gv(t, 'up', 'val2')['ci'][1]:+.2f}] | {gv(t, 'sym', 'val2')['gain']:+.2f} [{gv(t, 'sym', 'val2')['ci'][0]:+.2f},{gv(t, 'sym', 'val2')['ci'][1]:+.2f}]" for t in TAGS))
    print('   means (val1|val2): up none %.2f|%.2f T %.2f|%.2f ; sym none %.2f|%.2f T %.2f|%.2f flip %.2f|%.2f shuf %.2f|%.2f' % (mv('up', 'none', 0), mv('up', 'none', 1), mv('up', 'T', 0), mv('up', 'T', 1), mv('sym', 'none', 0), mv('sym', 'none', 1), mv('sym', 'T', 0), mv('sym', 'T', 1), mv('sym', 'flip', 0), mv('sym', 'flip', 1), mv('sym', 'shuf', 0), mv('sym', 'shuf', 1)))
    mac('rwPubTauF', f(100 * float(np.mean([U[t]['sym']['tau_median']['f'] / U[t]['up']['tau_median']['f'] for t in TAGS])), 0))
    cell = lambda t, d, v: f"{U[t][d]['mean']['none'][0 if v == 'val1' else 1]:.1f} & {U[t][d]['mean']['T'][0 if v == 'val1' else 1]:.1f} & {pm(gv(t, d, v)['gain'], 1)} [{pm(gv(t, d, v)['ci'][0], 1)}, {pm(gv(t, d, v)['ci'][1], 1)}]"
    mrow = lambda v, i: 'Mean' + ' & ' + ' & '.join(f"{mv(d, 'none', i):.1f} & {mv(d, 'T', i):.1f} & {pm(mv(d, 'T', i) - mv(d, 'none', i), 1)}" for d in ('up', 'sym'))
    rows = []
    for i, v in ((1, 'val2'), (0, 'val1')):
        rows += [(v if j == 0 else '') + f' & {names5[t]} & {cell(t, "up", v)} & {cell(t, "sym", v)}\\\\' for j, t in enumerate(TAGS)] + [' & ' + mrow(v, i) + '\\\\' + ('\\addlinespace[2pt]' if v == 'val2' else '')]
    open(out('supp_sympub.tex'), 'w').write('% written by tables/interventions.py from interventions/id_data_*.json (do not edit by hand)\n' + '\n'.join(rows) + '\n'); print('supp_sympub.tex'); print('\n'.join(rows))
open(out('numbers_rev.tex'), 'w').write('% numbers_rev.tex -- written by tables/interventions.py from reference and interventions (do not edit by hand)\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))
print('wrote numbers_rev.tex:', len(M), 'macros')
