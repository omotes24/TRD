# outputs_and_orientation.py -- numbers, table bodies and the figure of Appendices M (scores made from the outputs of the denoiser alone) and N (the geometry of
#   orientation), and the column of descriptor displacements in the full table of the symmetries (tab_unit.tex).
#   Input: results/denoiser_outputs, results/orientation, results/addenda/valpairs.json.
import os, re, json
import numpy as np
from scipy.stats import spearmanr
from paths import out, result
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
NAME = {'edmc10': 'CIFAR-10', 'l6svhn': 'SVHN', 'dpceleba': 'CelebA', 'in64': 'ImageNet-64', 'fmnist': 'FashionMNIST'}
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
M = []                                                                       # (name, value) of the macros
def mac(name, val):
    assert re.fullmatch(r'[A-Za-z]+', name), name; assert name not in [m[0] for m in M], name; M.append((name, val))
def f(x, d): return f'{x:.{d}f}'
def sg(x, d):                                                                # signed number for running text: $-$0.29, $+$0.10
    s = f(abs(x), d); return ('$-$' if x < 0 and float(s) != 0 else '') + s
def ms(x, d):                                                                # signed number inside math or a table cell
    s = f(abs(x), d); return ('$-$' if x < 0 and float(s) != 0 else '') + s
mean = lambda v: float(np.mean(v))

# ------------------------------------------------------------------ appendix M: the data-space forms built from the two outputs of the denoiser
A = json.load(open(result('denoiser_outputs', 'denoiser_outputs.json'))); V = json.load(open(result('addenda', 'valpairs.json')))
SIG = A['sig']; assert len(SIG) == 10 and abs(SIG[0] - 0.0125) < 1e-12
FORMS = [('Def', 'ratio noisy sum'), ('Cln', 'ratio clean sum'), ('Err', 'err noisy sum'), ('Erc', 'err clean sum'), ('Lam', 'lam noisy sum')]
five = lambda lab, sp: mean([A['forms'][lab][t][sp] for t in TAGS])
for key, lab in FORMS:
    for sp, s in (('val1', 'One'), ('val2', 'Two')):
        mac(f'xm{key}{s}', f(five(lab, sp), 2)); lo, hi = A['boot'][lab][sp]
        assert lo <= five(lab, sp) <= hi; mac(f'xm{key}{s}Lo', f(lo, 2)); mac(f'xm{key}{s}Hi', f(hi, 2))
    mac(f'xm{key}Ud', f(mean([A['forms'][lab][t]['ud'] for t in TAGS]), 1))
best2 = max(five(lab, 'val2') for _, lab in FORMS); mac('xmBestTwo', f(best2, 2))
# the definition with a noisy input on SVHN: every natural OOD set of val2 is ranked above the in-distribution images
sv = A['forms']['ratio noisy sum']['l6svhn']['val2_pairs']; assert all(v < 50 for v in sv.values())
mac('xmSvhnDefN', str(len(sv))); mac('xmSvhnDefMin', f(min(sv.values()), 1)); mac('xmSvhnDefMax', f(max(sv.values()), 1))
mac('xmSvhnCln', f(A['forms']['ratio clean sum']['l6svhn']['val2'], 1))
# ImageNet-64 against CelebA (val2): every form ranks the faces above the ImageNet test images
ce = {key: A['forms'][lab]['in64']['val2_pairs']['fresh-in64_celeba_test'] for key, lab in FORMS}
assert all(v < 50 for v in ce.values())
mac('xmCelebMin', f(min(ce.values()), 1)); mac('xmCelebMax', f(max(ce.values()), 1)); mac('xmCelebLam', f(ce['Lam'], 1))
mac('xmCelebTrd', f(V['in64']['trd']['v2']['fresh-in64_celeba_test'], 1)); mac('xmCelebNone', f(V['in64']['none']['v2']['fresh-in64_celeba_test'], 1))
# the val2 pairs below 50, per form, outside that one pair
for key, lab in FORMS:
    low = [(t, k) for t in TAGS for k, v in A['forms'][lab][t]['val2_pairs'].items() if v < 50]
    if key != 'Def': assert low == [('in64', 'fresh-in64_celeba_test')], (key, low)
mac('xmInMin', f(min(A['forms'][lab]['in64']['val2'] for _, lab in FORMS), 1)); mac('xmInMax', f(max(A['forms'][lab]['in64']['val2'] for _, lab in FORMS), 1))
mac('xmInTrd', f(V['in64']['trd']['val2'], 1))
# val1: the ImageNet-64 sets that show classes of ImageNet
v1 = A['forms']['lam noisy sum']['in64']['val1_pairs']; low1 = sorted(k for k, v in v1.items() if v < 50)
assert low1 == ['sel-in64_aircraft_test', 'sel-in64_pets_test', 'sel-in64_stl10_test'], low1
mac('xmLamAir', f(v1['sel-in64_aircraft_test'], 1)); mac('xmLamPets', f(v1['sel-in64_pets_test'], 1)); mac('xmLamStl', f(v1['sel-in64_stl10_test'], 1))
# one noise level at a time
sig_lab = lambda mn, s: f'ratio {mn} s={s:.4g}'
for mn, key in (('noisy', 'Noisy'), ('clean', 'Clean')):
    v2 = [five(sig_lab(mn, s), 'val2') for s in SIG]; k = int(np.argmax(v2))
    mac(f'xmSig{key}BestTwo', f(v2[k], 2)); mac(f'xmSig{key}BestSig', f'{SIG[k]:g}')
    mac(f'xmSig{key}MinTwo', f(min(v2), 2)); mac(f'xmSig{key}MaxTwo', f(max(v2), 2))
assert A['forms'][sig_lab('noisy', 0.8)] and f'{SIG[int(np.argmax([five(sig_lab("noisy", s), "val2") for s in SIG]))]:g}' == f'{SIG[int(np.argmax([five(sig_lab("clean", s), "val2") for s in SIG]))]:g}'   # the text says both peak at one level
above = [s for s in SIG if five(sig_lab('noisy', s), 'val2') > five('ratio noisy sum', 'val2')]; ia = [SIG.index(s) for s in above]
assert ia == list(range(ia[0], ia[-1] + 1)), above                                # one contiguous run of levels above the sum
mac('xmSigNoisyAboveLo', f'{above[0]:g}'); mac('xmSigNoisyAboveHi', f'{above[-1]:g}')
# table: the five forms and two reference rows
LAB = {'Def': r'Ratio $-\log\rho_\theta$ (\cref{eq:rhotheta}), input $y=x+\sigma\varepsilon$',
       'Cln': r'\quad input $y=x$',
       'Err': r'Errors $\log(|e^{\Tm}|/|e|)$, input $y=x+\sigma\varepsilon$',
       'Erc': r'\quad input $y=x$',
       'Lam': r'$\hat{\Lambda}$ (\cref{eq:lamhat}), input $y=x+\sigma\varepsilon$'}
rows = ['% written by tables/outputs_and_orientation.py from denoiser_outputs/denoiser_outputs.json and addenda/valpairs.json (do not edit by hand)']
for key, lab in FORMS:
    F = A['forms'][lab]; c = lambda sp: f"{five(lab, sp):.2f} ({A['boot'][lab][sp][0]:.2f}--{A['boot'][lab][sp][1]:.2f})"
    rows.append(f"{LAB[key]} & 20 & {c('val1')} & {c('val2')} & " + ' & '.join(f"{F[t]['val2']:.1f}" for t in TAGS) + f" & {mean([F[t]['ud'] for t in TAGS]):.1f}\\\\")
rows.append(r'\midrule')
for lab, k, ev in ((r'For reference: no-reference score', 'none', '1 (tr.)'), (r'For reference: \method', 'trd', '1 (tr.)')):
    rows.append(f"{lab} & {ev} & {mean([V[t][k]['val1'] for t in TAGS]):.2f} & {mean([V[t][k]['val2'] for t in TAGS]):.2f} & " + ' & '.join(f"{V[t][k]['val2']:.1f}" for t in TAGS) + f" & {mean([V[t][k]['ud'] for t in TAGS]):.1f}\\\\")
assert f"{mean([V[t]['trd']['val2'] for t in TAGS]):.2f}" == '96.30' and f"{mean([V[t]['trd']['val1'] for t in TAGS]):.2f}" == '93.15'
open(out('supp_dsform.tex'), 'w').write('\n'.join(rows) + '\n')
rows = ['% written by tables/outputs_and_orientation.py from denoiser_outputs/denoiser_outputs.json (do not edit by hand)']
for s in SIG:
    cells = []
    for mn in ('noisy', 'clean'):
        cells += [f"{five(sig_lab(mn, s), 'val1'):.2f}", f"{five(sig_lab(mn, s), 'val2'):.2f}"]
    rows.append(f"{s:g} & " + ' & '.join(cells) + '\\\\')
rows.append(r'\midrule')
rows.append('Sum of the ten & ' + ' & '.join(f"{five(lab, sp):.2f}" for lab in ('ratio noisy sum', 'ratio clean sum') for sp in ('val1', 'val2')) + '\\\\')
open(out('supp_dsformsig.tex'), 'w').write('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ appendix N: the geometry of the descriptor f_1
R = json.load(open(result('orientation', 'orientation.json'))); Z = np.load(result('orientation', 'orientation_images.npz'))
SPL = [('test2', 'T'), ('testc', 'C')]                                       # T: the test images of the paper; C: the second disjoint draw
idk = lambda sp, t: f'{sp}-{IDN[t]}'
for sp, s in SPL:
    for v in ('trained', 'rshuf'):
        for t in TAGS: assert abs(R['splits'][sp]['per_tag'][t][v]['chk']) < 1e-9          # pi = 1/2 + O + C on every set
nat_all = {sp: [(t, n) for t in TAGS for n in R['splits'][sp]['per_tag'][t]['nat']] for sp, _ in SPL}
assert all(len(v) == 38 for v in nat_all.values())
mac('xgNnat', '38')
rho = lambda sp, t, v: R['splits'][sp]['per_tag'][t][v]['rho_O_L']
tr_r = [rho(sp, t, 'trained') for sp, _ in SPL for t in TAGS]; rs_r = [rho(sp, t, 'rshuf') for sp, _ in SPL for t in TAGS]
mac('xgRhoTrLo', sg(min(tr_r), 2)); mac('xgRhoTrHi', sg(max(tr_r), 2)); mac('xgRhoRsLo', sg(min(rs_r), 2)); mac('xgRhoRsHi', sg(max(rs_r), 2))
dif = [rho(sp, t, 'rshuf') - rho(sp, t, 'trained') for sp, _ in SPL for t in TAGS]; assert min(dif) > 0
mac('xgRhoDiffMin', f(min(dif), 2))
B2 = R['bank2']['per_tag']
bt = [B2[t]['trained']['rho_O_L'] for t in TAGS]; br = [B2[t]['rshuf']['rho_O_L'] for t in TAGS]
mac('xgBkRhoTrLo', sg(min(bt), 2)); mac('xgBkRhoTrHi', sg(max(bt), 2)); mac('xgBkRhoRsLo', sg(min(br), 2)); mac('xgBkRhoRsHi', sg(max(br), 2))
lpos = [100 * float((Z[f'{sp}_{t}_lam'] > 0).mean()) for sp, _ in SPL for t in TAGS]
mac('xgLamPosMin', f(min(lpos), 1)); mac('xgLamPosMax', f(max(lpos), 1).rstrip('0').rstrip('.') if max(lpos) == 100 else f(max(lpos), 1))
ag = [R['splits'][sp]['per_tag'][t]['lam_agree'] for sp, _ in SPL for t in TAGS]; mac('xgLamAgMin', f(min(ag), 2)); mac('xgLamAgMax', f(max(ag), 2))
# rho recomputed from the figure data (the figure shows the test images of the paper)
for t in TAGS:
    for v in ('trained', 'rshuf'):
        assert abs(spearmanr(Z[f'test2_{t}_{v}_O'], Z[f'test2_{t}_lam'])[0] - rho('test2', t, v)) < 1e-9
idO = [abs(R['splits'][sp]['per_tag'][t]['trained']['sets'][idk(sp, t)]['O']) for sp, _ in SPL for t in TAGS]
mac('xgIdOMin', f(min(idO), 2)); mac('xgIdOMax', f(max(idO), 2))
mo = [R['splits'][sp]['per_tag'][t]['trained']['med_absO_nat'] for sp, _ in SPL for t in TAGS]; mac('xgOodOMin', f(min(mo), 2)); mac('xgOodOMax', f(max(mo), 2))
def count(sp, v, fn): return sum(fn(R['splits'][sp]['per_tag'][t][v]['sets'][n]) for t, n in nat_all[sp])
for sp, s in SPL:
    mac(f'xgCposTr{s}', str(count(sp, 'trained', lambda d: d['C'] > 0))); mac(f'xgCposRs{s}', str(count(sp, 'rshuf', lambda d: d['C'] > 0)))
    assert count(sp, 'trained', lambda d: d['auc_tau'] > 50) == 38
    low = sum(R['splits'][sp]['per_tag'][t]['rshuf']['sets'][n]['auc_tau'] < R['splits'][sp]['per_tag'][t]['trained']['sets'][n]['auc_tau'] for t, n in nat_all[sp])
    mac(f'xgTauLow{s}', str(low))
exc = [(t, n, R['splits']['testc']['per_tag'][t]['trained']['sets'][n]['C']) for t, n in nat_all['testc'] if R['splits']['testc']['per_tag'][t]['trained']['sets'][n]['C'] <= 0]
assert len(exc) == 1 and exc[0][0] == 'fmnist' and 'mnist_test' in exc[0][1], exc
mac('xgCexc', sg(exc[0][2], 3))
au = [R['splits'][sp]['per_tag'][t]['trained']['sets'][n]['auc_tau'] for sp, _ in SPL for t, n in nat_all[sp]]
mac('xgTauMin', f(min(au), 1)); mac('xgTauMax', f(max(au), 1))
# the flipped in-distribution test images (only the test images of the paper have them)
vfO = {t: R['splits']['test2']['per_tag'][t]['trained']['sets'][f'test2-{IDN[t]}__vflip']['O'] for t in TAGS}
vfC = {t: R['splits']['test2']['per_tag'][t]['trained']['sets'][f'test2-{IDN[t]}__vflip']['C'] for t in TAGS}
ns = [t for t in TAGS if t != 'l6svhn']
mac('xgVfOLo', sg(min(vfO[t] for t in ns), 2)); mac('xgVfOHi', sg(max(vfO[t] for t in ns), 2)); mac('xgVfCLo', f(min(vfC[t] for t in ns), 2)); mac('xgVfCHi', f(max(vfC[t] for t in ns), 2))
mac('xgVfOSvhn', sg(vfO['l6svhn'], 2)); mac('xgVfCSvhn', f(vfC['l6svhn'], 3))
# positions of the eight copies of the train images outside the bank
ORI = [(o, None) for o in ('id', 'hflip', 'rot180', 'vflip', 'atransp', 'rot90', 'transp', 'rot270')]
pos = lambda t, v, o: B2[t][v]['pos'][o]
ax4 = [pos(t, 'trained', o) for t in TAGS for o in ('rot90', 'rot270', 'transp', 'atransp')]; mac('xgPosAxLo', f(min(ax4), 2)); mac('xgPosAxHi', f(max(ax4), 2))
ud = [pos(t, 'trained', o) for t in TAGS if t != 'l6svhn' for o in ('rot180', 'vflip')]; mac('xgPosUdLo', f(min(ud), 2)); mac('xgPosUdHi', f(max(ud), 2))
mac('xgPosUdSvhnA', f(pos('l6svhn', 'trained', 'rot180'), 2)); mac('xgPosUdSvhnB', f(pos('l6svhn', 'trained', 'vflip'), 2))
hf = [pos(t, 'trained', 'hflip') for t in TAGS]; mac('xgPosHfLo', f(min(hf), 2)); mac('xgPosHfHi', f(max(hf), 2))
hf3 = [pos(t, 'trained', 'hflip') for t in ('edmc10', 'dpceleba', 'in64')]; mac('xgPosHfThreeHi', f(max(hf3), 2))
idp = [abs(pos(t, 'trained', 'id')) for t in TAGS]; assert max(idp) < 0.01; mac('xgPosIdMax', '0.01')                # trained: |pi| of the identity below 0.01
tn = [pos(t, 'rshuf', o) for t in TAGS for o in ('transp', 'rot90')]; ra = [pos(t, 'rshuf', o) for t in TAGS for o in ('rot270', 'atransp')]
mac('xgRsPosTnLo', f(min(tn), 2)); mac('xgRsPosTnHi', f(max(tn), 2)); mac('xgRsPosRaLo', f(min(ra), 2)); mac('xgRsPosRaHi', f(max(ra), 2))
SYM = ('edmc10', 'dpceleba', 'in64')                                          # the ID data sets whose distribution keeps the horizontal flip
tn3 = [pos(t, 'rshuf', o) for t in SYM for o in ('transp', 'rot90')]; ra3 = [pos(t, 'rshuf', o) for t in SYM for o in ('rot270', 'atransp')]
assert max(ra3) < min(tn3)
mac('xgRsTnThreeLo', f(min(tn3), 2)); mac('xgRsTnThreeHi', f(max(tn3), 2)); mac('xgRsRaThreeLo', f(min(ra3), 2)); mac('xgRsRaThreeHi', f(max(ra3), 2))
mac('xgPairAThreeMax', f(max(abs(pos(t, 'trained', 'hflip') - pos(t, 'trained', 'id')) for t in SYM), 2))
pis = [R['splits'][sp]['per_tag'][t]['trained']['sets'][n]['pi'] for sp, _ in SPL for t, n in nat_all[sp]]; assert min(pis) > 0
mac('xgPiMin', f(min(pis), 2)); mac('xgPiMax', f(max(pis), 2))
pir = [R['splits'][sp]['per_tag'][t]['rshuf']['sets'][n]['pi'] for sp, _ in SPL for t, n in nat_all[sp]]
mac('xgPiRsNeg', str(sum(v < 0 for v in pir)))
# pairs of Table 1 (the same letter has the same defect when the distribution keeps the horizontal flip): trained spread within a pair
pairs = {'B': ('rot180', 'vflip'), 'C': ('atransp', 'rot90'), 'D': ('transp', 'rot270')}
mac('xgPairGapMax', f(max(abs(pos(t, 'trained', a) - pos(t, 'trained', b)) for t in TAGS for a, b in pairs.values()), 2))
# table: geometry on the test images (both draws)
rows = ['% written by tables/outputs_and_orientation.py from orientation/orientation.json (do not edit by hand)']
for sp, s in SPL:
    rows.append(r'\multicolumn{9}{@{}l}{' + ('Test images of the main text' if s == 'T' else 'Second draw (disjoint from the test and the confirmation images)') + r'}\\')
    for t in TAGS:
        d = R['splits'][sp]['per_tag'][t]; nn = d['nat']; tr, rs = d['trained'], d['rshuf']
        aus = [tr['sets'][n]['auc_tau'] for n in nn]
        rows.append(f"\\quad {NAME[t]} & {ms(tr['rho_O_L'], 2)} & {ms(rs['rho_O_L'], 2)} & {abs(tr['sets'][idk(sp, t)]['O']):.2f} & {tr['med_absO_nat']:.2f}"
                    f" & {sum(tr['sets'][n]['C'] > 0 for n in nn)}/{len(nn)} & {sum(rs['sets'][n]['C'] > 0 for n in nn)}/{len(nn)}"
                    f" & {min(aus):.1f}--{max(aus):.1f} & {sum(rs['sets'][n]['auc_tau'] < tr['sets'][n]['auc_tau'] for n in nn)}/{len(nn)} \\\\")
    rows.append(f"\\quad Total & & & & & {count(sp, 'trained', lambda d: d['C'] > 0)}/38 & {count(sp, 'rshuf', lambda d: d['C'] > 0)}/38 & & "
                f"{sum(R['splits'][sp]['per_tag'][t]['rshuf']['sets'][n]['auc_tau'] < R['splits'][sp]['per_tag'][t]['trained']['sets'][n]['auc_tau'] for t, n in nat_all[sp])}/38 \\\\")
    if s == 'T': rows.append(r'\addlinespace[2pt]')
open(out('supp_geom.tex'), 'w').write('\n'.join(rows) + '\n')
rows = ['% written by tables/outputs_and_orientation.py from orientation/orientation.json (bank2: 5,000 train images outside the bank; do not edit by hand)']
for v, vl in (('trained', 'Trained'), ('rshuf', 'Permuted weights')):
    rows.append(r'\multicolumn{10}{@{}l}{' + vl + r'}\\')
    for t in TAGS:
        rows.append(f"\\quad {NAME[t]} & " + ' & '.join(ms(pos(t, v, o), 2) for o, _ in ORI) + f" & {ms(B2[t][v]['rho_O_L'], 2)}\\\\")
    if v == 'trained': rows.append(r'\addlinespace[2pt]')
open(out('supp_geompos.tex'), 'w').write('\n'.join(rows) + '\n')

# ------------------------------------------------------------------ Table 1: the column of descriptor displacements (trained network, mean over the five ID data sets)
RNG = {}
for o in ('transp', 'rot270', 'atransp', 'rot90', 'rot180', 'vflip', 'hflip'):
    RNG[o] = f"{mean([pos(t, 'trained', o) for t in TAGS]):.2f}"                     # mean over the five ID data sets (per data set: Table geompos)
LBL = {r'\textbf{Transposition (\method)}': 'transp', r'Rotation by $270^{\circ}$': 'rot270', 'Anti-transposition': 'atransp', r'Rotation by $90^{\circ}$': 'rot90', r'Rotation by $180^{\circ}$': 'rot180', 'Vertical flip': 'vflip', 'Left--right flip': 'hflip'}
src = open(out('tab_unit.tex')).read()
if '% column of descriptor displacements: tables/outputs_and_orientation.py' not in src:
    new = []
    for line in src.split('\n'):
        m = re.match(r'^(.*?) & ([A-D]) & ((?:[^&]+ & ){4}[^&]+?) & (.*)$', line)
        if m and m.group(1) in LBL:
            line = f'{m.group(1)} & {m.group(2)} & {m.group(3)} & {RNG[LBL[m.group(1)]]} & {m.group(4)}'
        elif line.startswith(r'\multicolumn{7}{@{}l}'):
            line = line.replace(r'\multicolumn{7}{@{}l}', r'\multicolumn{8}{@{}l}', 1)
        new.append(line)
    new.insert(1, '% column of descriptor displacements: tables/outputs_and_orientation.py from orientation/orientation.json (bank2, trained network; mean over the five ID data sets)')
    new = '\n'.join(new); assert new.count(r'\multicolumn{8}') == 2, new
    open(out('tab_unit.tex'), 'w').write(new)

# ------------------------------------------------------------------ figure: O against Lambda-hat (trained and permuted weights) and the sets in the (O, C) plane
fig = [r'% written by tables/outputs_and_orientation.py from orientation/orientation_images.npz and orientation/orientation.json (the test images of the paper)',
       r'\begin{tikzpicture}',
       r'\begin{groupplot}[group style={group size=5 by 3, horizontal sep=7.5mm, vertical sep=12mm}, width=41mm, height=33mm, clip mode=individual,',
       r'  tick label style={font=\figlab}, title style={font=\scriptsize, yshift=0.3mm, text height=1.6ex, text depth=0.3ex}, xlabel style={font=\figlab}, ylabel style={font=\figlab},',
       r'  legend style={font=\figlab, draw=none, fill=none, legend columns=4, /tikz/every even column/.append style={column sep=3mm}}]']
for row in (0, 1, 2):
    for j, t in enumerate(TAGS):
        o = []
        if row in (0, 1):
            v = 'trained' if row == 0 else 'rshuf'
            o.append(f"title={{{NAME[t] + ', ' if row == 0 else ''}$\\rho={ms(rho('test2', t, v), 2).replace('$-$', '-')}$}}")
            if row == 1: o.append(r'xlabel={$\hat{\Lambda}(x)$}')
            if j == 0: o.append('ylabel={' + (r'$O(x)$, trained' if row == 0 else r'$O(x)$, permuted weights') + '}')
        else:
            o.append(r'xlabel={$O$ (mean of the set)}')
            if j == 0: o.append(r'ylabel={$C$ (mean of the set)}'); o.append('legend to name=geomleg')
        fig.append(r'\nextgroupplot[' + ', '.join(o) + ']')
        if row in (0, 1):
            x = Z[f'test2_{t}_lam']; y = Z[f'test2_{t}_{v}_O']
            col = 'navyc' if row == 0 else 'black!60'
            fig.append(f'\\addplot[only marks, mark=*, mark size=0.42pt, {col}, opacity=0.55] coordinates {{' + ' '.join(f'({a:.1f},{b:.3f})' for a, b in zip(x, y)) + '};')
        else:
            d = R['splits']['test2']['per_tag'][t]; nn = d['nat']
            fig.append(r'\draw[black!55, densely dotted, line width=0.6pt] (axis cs:\pgfkeysvalueof{/pgfplots/xmin},0) -- (axis cs:\pgfkeysvalueof{/pgfplots/xmax},0);')
            pts = lambda v, names: ' '.join(f"({d[v]['sets'][n]['O']:.3f},{d[v]['sets'][n]['C']:.3f})" for n in names)
            fig.append(r'\addplot[only marks, mark=o, mark size=1.3pt, black!55, line width=0.5pt] coordinates {' + pts('rshuf', nn) + '};')
            fig.append(r'\addplot[only marks, mark=*, mark size=1.3pt, navyc] coordinates {' + pts('trained', nn) + '};')
            fig.append(r'\addplot[only marks, mark=square*, mark size=1.5pt, black] coordinates {' + pts('trained', [idk('test2', t)]) + '};')
            fig.append(r'\addplot[only marks, mark=square, mark size=1.5pt, black, line width=0.5pt] coordinates {' + pts('trained', [f'test2-{IDN[t]}__vflip']) + '};')
            if j == 0: fig.append(r'\legend{natural OOD sets (permuted weights), natural OOD sets (trained), ID test images, vertically flipped ID images}')
fig += [r'\end{groupplot}', r'\end{tikzpicture}\\[-0.5mm]', r'\pgfplotslegendfromname{geomleg}']
open(out('figs', 'fig_geom.tex'), 'w').write('\n'.join(fig) + '\n')

# ------------------------------------------------------------------ macros
open(out('numbers_add.tex'), 'w').write('% written by tables/outputs_and_orientation.py from denoiser_outputs/denoiser_outputs.json, addenda/valpairs.json, orientation/orientation.json, orientation/orientation_images.npz (do not edit by hand)\n'
                                      + ''.join(f'\\newcommand{{\\{a}}}{{{b}}}\n' for a, b in M))
print(len(M), 'macros;', ' '.join(f'{a}={b}' for a, b in M))
