# other_denoisers.py -- numbers, table bodies and one figure of the experiments beyond the five ID datasets: rotations by angles that are not multiples of 90 degrees,
#   ImageNet-1K and LSUN at 256x256, latent-space models and transformers, DDPM models with the transposition-only readout rule, FashionMNIST denoisers trained with
#   transposed images, covariate shift, the proposition as a predictor, and the design choices on val1 and val2.  Input: results/more, results/main/summary_m.json.
import re
import json, os, math
from decimal import Decimal, ROUND_HALF_UP
from paths import STAGE, load, out, revise
J = lambda n: load('more', f'{n}.json')
def rd(v, n=1): return str(Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))
def sg(v, n=1): s = rd(abs(v), n); return s if float(s) == 0 else ('$+$' if v > 0 else '$-$') + s
def ci(c, n=1): return f"[{sgm(c[0], n)}, {sgm(c[1], n)}]"
def sgm(v, n=1): s = rd(abs(v), n); return s if (float(s) == 0 or v > 0) else '$-$' + s
W = {}; NUM = {}
def num(name, val): assert name.isalpha() and name not in NUM, name; NUM[name] = val

# ================================================================ rotations (development: val1 | val2, 5,000-image bank, noise seed 0)
R = J('rot'); U = R['units']; MK = R['masked']; EX = R['exact']; IN = 3; ANG = list(range(15, 360, 15)); TAGS = R['tags']; assert TAGS[IN] == 'in64'
bil = lambda d: U[{90: 'e:rot90', 180: 'e:rot180', 270: 'e:rot270'}.get(d, f'r{d}')]; fou = lambda d: U[{90: 'e:rot90', 180: 'e:rot180', 270: 'e:rot270'}.get(d, f'f{d}')]
nea = lambda d: U[{90: 'e:rot90', 180: 'e:rot180', 270: 'e:rot270'}.get(d, f'n{d}')]
msk = lambda d: MK[{90: 'MR90', 180: 'MR180', 270: 'MR270'}.get(d, f'Mf{d}')]; exa = lambda d: EX[{90: 'LMR90', 180: 'LMR180', 270: 'LMR270'}.get(d, f'LMf{d}')]
TR, NO = U['e:transp'], U['none']; OBL = [d for d in ANG if d % 90]
num('TrFive', rd(TR['val2'])); num('NoneFive', rd(NO['val2'])); num('TrIn', rd(TR['id2'][IN])); num('NoneIn', rd(NO['id2'][IN]))
# only the quarter turns by 90 and 270 degrees match the transposition; every other angle is below it on val1 and on val2
assert all(bil(d)['val2'] < TR['val2'] - 0.5 and bil(d)['val1'] < TR['val1'] for d in ANG if d not in (90, 270)) and all(abs(bil(d)['val2'] - TR['val2']) < 0.1 for d in (90, 270))
num('RbFf', rd(bil(45)['val2'])); num('RbFfIn', rd(bil(45)['id2'][IN])); num('RfFfIn', rd(fou(45)['id2'][IN])); num('RfFf', rd(fou(45)['val2']))
num('QbFf', rd(U['q45']['val2'])); assert all(U[f'{p}{d}']['val2'] < NO['val2'] for p in ('q', 'fq', 'nq') for d in OBL)                 # every round trip is below no unit
bl = lambda p: [x for d in OBL for x in U[f'{p}{d}']['blur']]
num('BlurFMin', rd(min(bl('f')), 2)); num('BlurFMax', rd(max(bl('f')), 2)); num('BlurBMin', rd(min(bl('r')), 2)); num('BlurBMax', rd(max(bl('r')), 2)); num('BlurNMin', rd(min(bl('n')), 2)); num('BlurNMax', rd(max(bl('n')), 2))
assert all(fou(d)['id2'][IN] > bil(d)['id2'][IN] for d in OBL)                                                                             # removing the blur helps at every angle on ImageNet-64
gf = [fou(d)['id2'][IN] - bil(d)['id2'][IN] for d in (45, 60, 120)]; num('FouGainInMin', rd(min(gf))); num('FouGainInMax', rd(max(gf)))
CK = J('rot_checks')['in64']; num('ExactErr', rd(CK['exact'], 4)); num('ExactErrNo', rd(CK['noband'], 3))
LMT = EX['LMT']; g_in = [LMT['id2'][IN] - exa(d)['id2'][IN] for d in (45, 60, 120)]; g_5 = [LMT['val2'] - exa(d)['val2'] for d in (45, 60, 120)]
num('ExGapInMin', rd(min(g_in))); num('ExGapInMax', rd(max(g_in))); num('ExGapMin', rd(min(g_5))); num('ExGapMax', rd(max(g_5)))
assert all(exa(d)['id2'][IN] < NO['id2'][IN] for d in OBL) and all(exa(d)['val2'] < LMT['val2'] and exa(d)['val1'] < LMT['val1'] for d in OBL)      # exact oblique rotations: below no unit on ImageNet-64, below the treated transposition in the mean
assert all(abs(exa(d)['id2'][j] - LMT['id2'][j]) < 0.25 for d in (45, 60, 120) for j in (1, 2, 4))                                         # SVHN, CelebA, FashionMNIST: no difference
gc = [LMT['id2'][0] - exa(d)['id2'][0] for d in (45, 60, 120)]; num('ExGapCMin', rd(min(gc))); num('ExGapCMax', rd(max(gc)))
num('ExTrIn', rd(LMT['id2'][IN])); num('ExTrFive', rd(LMT['val2'])); num('ExFfIn', rd(exa(45)['id2'][IN]))
assert all(s_(d)['val1'] < TR['val1'] and s_(d)['val2'] < TR['val2'] for s_ in (bil, fou, nea) for d in OBL) and all(msk(d)['val1'] < MK['MT']['val1'] and msk(d)['val2'] < MK['MT']['val2'] for d in OBL)   # every oblique rotation is below the transposition of the same treatment on val1 and val2
assert all(MK['MT']['id2'][IN] - msk(d)['id2'][IN] > TR['id2'][IN] - fou(d)['id2'][IN] for d in (45, 60, 120))                              # removing the corners does not close the gap on ImageNet-64
GRP = {'bil': ['C4', 'C8', 'C12', 'C24'], 'fou': ['C4', 'fC8', 'fC12', 'fC24']}; GM = ['MC4', 'MfC8', 'MfC12', 'MfC24']; GE = ['LMC4', 'LMfC8', 'LMfC12', 'LMfC24']
for seq in ([U[k]['val2'] for k in GRP['bil']], [U[k]['val2'] for k in GRP['fou']], [MK[k]['val2'] for k in GM], [EX[k]['val2'] for k in GE]): assert all(a > b for a, b in zip(seq, seq[1:])), seq   # finer groups are worse
num('DiscExFf', rd(exa(45)['disc'][IN])); num('DiscExTr', rd(LMT['disc'][IN])); num('DiscBFfIn', rd(bil(45)['disc'][IN])); num('DiscTrIn', rd(TR['disc'][IN])); assert exa(45)['disc'][IN] > LMT['disc'][IN] and bil(45)['disc'][IN] > TR['disc'][IN]
fm = [U[f'fm{a}']['val2'] for a in (15, 30, 60, 75, 105, 120, 150, 165)]; num('FmMin', rd(min(fm))); num('FmMax', rd(max(fm))); assert max(fm) < TR['val2']
num('ZeroFf', rd(U['z45']['val2'])); num('NearFf', rd(nea(45)['val2'])); num('NearFfIn', rd(nea(45)['id2'][IN])); assert max(abs(U[f'b8_{d}']['val2'] - bil(d)['val2']) for d in (45, 60, 120)) < 0.05
num('QFour', rd(U['fQ24']['val2'])); num('QNear', rd(U['nQ24']['val2'])); num('QBil', rd(U['Q24']['val2'])); num('MhFive', rd(EX['LMH']['val2']))
b1 = lambda x: f'\\textbf{{{x}}}'
L = [f"Transposition & {rd(TR['val2'])} & {rd(TR['id2'][IN])} & {rd(TR['val2'])} & {rd(TR['id2'][IN])} & {rd(MK['MT']['val2'])} & {rd(MK['MT']['id2'][IN])} & {rd(LMT['val2'])} & {rd(LMT['id2'][IN])}\\\\",
     f"No unit & \\multicolumn{{8}}{{c}}{{{rd(NO['val2'])} (mean of five),\\quad {rd(NO['id2'][IN])} (ImageNet-64)}}\\\\\\midrule"]
for d in ANG:
    c = [x for s in (bil, fou, msk, exa) for x in (rd(s(d)['val2']), rd(s(d)['id2'][IN]))]
    L.append((f'\\textbf{{{d}}} & ' + ' & '.join(b1(x) for x in c) if d % 90 == 0 else f'{d} & ' + ' & '.join(c)) + '\\\\' + ('\\addlinespace[1pt]' if d % 90 == 0 and d < 345 else ''))
W['supp_rot.tex'] = '\n'.join(L) + '\n'
rng = lambda v: f'{rd(min(v), 2)}--{rd(max(v), 2)}'
L = [f"Bilinear & {rng(bl('r'))} & " + ' & '.join(rd(U[k]['val2']) for k in GRP['bil']) + f" & {rd(U['Q24']['val2'])}\\\\",
     f"Nearest neighbor & {rng(bl('n'))} & {rd(U['C4']['val2'])} & -- & -- & {rd(U['nC24']['val2'])} & {rd(U['nQ24']['val2'])}\\\\",
     f"Fourier & {rng(bl('f'))} & " + ' & '.join(rd(U[k]['val2']) for k in GRP['fou']) + f" & {rd(U['fQ24']['val2'])}\\\\",
     "Fourier + disk & -- & " + ' & '.join(rd(MK[k]['val2']) for k in GM) + " & --\\\\", "Exact & -- & " + ' & '.join(rd(EX[k]['val2']) for k in GE) + " & --\\\\"]
W['supp_rotgrp.tex'] = '\n'.join(L) + '\n'
cs = lambda f: ' '.join(f'({d},{f(d)["id2"][IN]:.2f})' for d in ANG)
W['figs/fig_rot.tex'] = '\n'.join(['% written by tables/other_denoisers.py from more/rot.json (ImageNet-64, val2, natural OOD sets; 5,000-image bank, noise seed 0)', '\\begin{tikzpicture}',
    '\\begin{axis}[width=84mm, height=40mm, xmin=0, xmax=360, xtick={0,90,180,270,360}, tick label style={font=\\figlab}, xlabel style={font=\\figlab}, ylabel style={font=\\figlab}, xlabel={Rotation angle (degrees)}, ylabel={AUROC (\\%)},',
    '  every axis plot/.append style={line width=0.7pt}, legend style={font=\\figlab, draw=none, fill=none, legend columns=3, at={(0.5,0.02)}, anchor=south, /tikz/every even column/.append style={column sep=2.5mm}}, clip mode=individual]',
    f"\\draw[black!60, densely dashed, line width=0.5pt] (axis cs:0,{TR['id2'][IN]:.2f}) -- (axis cs:360,{TR['id2'][IN]:.2f}) node[pos=1, right, inner sep=2pt, font=\\figlab, text=black!80] {{transposition}};",
    f"\\draw[black!60, densely dotted, line width=0.6pt] (axis cs:0,{NO['id2'][IN]:.2f}) -- (axis cs:360,{NO['id2'][IN]:.2f}) node[pos=1, right, inner sep=2pt, font=\\figlab, text=black!80] {{no reference}};",
    f'\\addplot[black, mark=*, mark size=0.9pt] coordinates {{{cs(bil)}}};', f'\\addplot[navyc, mark=square*, mark size=0.9pt] coordinates {{{cs(fou)}}};', f'\\addplot[redc, mark=triangle*, mark size=1.2pt] coordinates {{{cs(exa)}}};',
    '\\legend{bilinear, Fourier, exact}', '\\end{axis}', '\\end{tikzpicture}']) + '\n'

# ================================================================ other models: ADM 256 (pixels, U-Net), EDM2-XS 512 (latents, U-Net), DiT-XL/2 256 (latents, transformer), U-ViT-S/2 (pixels, transformer)
V = J('v_e1'); WE = J('w_eval'); Y3 = J('y3_e1'); FD = J('y2_fresh_dit'); FU = J('y2_fresh_uvit'); RU = J('y2_rules')
A = V['adm']; ac = V['adm_ci']; v1, v2 = V['V1'], V['V2']; e3 = Y3['R']
ROWS = [('ADM', 'pixel', 'U-Net', '256', 'X', [('near', A['std nounit']['near'], A['std trd']['near'], ac['trd - nounit near']), ('far', A['std nounit']['far'], A['std trd']['far'], ac['trd - nounit far'])], (A['std nounit']['vflip'], A['std trd']['vflip'])),
        ('EDM2-XS', 'latent', 'U-Net', '512', 'X', [('near', e3['std nounit']['near'], e3['std trd']['near'], Y3['ci']['trd - nounit near']), ('far', e3['std nounit']['far'], e3['std trd']['far'], Y3['ci']['trd - nounit far'])], (e3['std nounit']['vflip'], e3['std trd']['vflip'])),
        ('DiT-XL/2', 'latent', 'transformer', '256', 'last', [('near', v1['R']['std nounit']['near'], v1['R']['std trd']['near'], v1['ci']['trd - nounit near']), ('far', v1['R']['std nounit']['far'], v1['R']['std trd']['far'], v1['ci']['trd - nounit far'])], (v1['R']['std nounit']['vflip'], v1['R']['std trd']['vflip'])),
        ('DiT-XL/2', 'latent', 'transformer', '256', 'U', [('near', v2['R']['std nounit']['near'], v2['R']['std trd']['near'], v2['ci']['trd - nounit near']), ('far', v2['R']['std nounit']['far'], v2['R']['std trd']['far'], v2['ci']['trd - nounit far'])], (v2['R']['std nounit']['vflip'], v2['R']['std trd']['vflip'])),
        ('U-ViT-S/2', 'pixel', 'transformer', '32', 'last', [('9 sets', WE['V1']['R']['nounit']['natural'], WE['V1']['R']['trd']['natural'], WE['V1']['ci'])], (WE['V1']['R']['nounit']['vflip'], WE['V1']['R']['trd']['vflip'])),
        ('U-ViT-S/2', 'pixel', 'transformer', '32', 'U', [('9 sets', WE['V2']['R']['nounit']['natural'], WE['V2']['R']['trd']['natural'], WE['V2']['ci'])], (WE['V2']['R']['nounit']['vflip'], WE['V2']['R']['trd']['vflip']))]
assert abs(WE['V1']['R']['trd']['natural'] - WE['V1']['R']['nounit']['natural'] - WE['V1']['diff']) < 1e-6
CITE = {'DDPM': 'ho2020ddpm', 'ADM': 'dhariwal2021adm', 'EDM2-XS': 'karras2024edm2', 'DiT-XL/2': 'peebles2023dit', 'U-ViT-S/2': 'bao2023uvit'}
# ---- the main-text table: CFS (both heads), the distance-only neighbour score and TRD on every other model.  A row = (model, ID, OOD label, {cfs, knn, nounit, trd}, {trd - x: interval}).
UF = load('main', 'u256.json'); CF = UF['cfs_full']; assert abs(UF['full']['R']['trd']['near'] - A['std trd']['near']) < 1e-9 and abs(UF['full']['R']['nounit']['far'] - A['std nounit']['far']) < 1e-9
GEN = [('ADM', 'pixel', 'ImageNet-1K 256', lab, dict(cfs=CF['R']['cfs_diag'][lab], knn=CF['R']['cfs_knn'][lab], nounit=A['std nounit'][lab], trd=A['std trd'][lab]),
        dict(cfs=CF['ci'][f'trd - cfs_diag {lab}'], knn=CF['ci'][f'trd - cfs_knn {lab}'], nounit=ac[f'trd - nounit {lab}'])) for lab in ('near', 'far')]
G0 = J('g256')['cond']['orig']['rows']; GEN.append(('ADM', 'pixel', 'LSUN bedroom 256', '6 categories', dict(cfs=G0['CFS']['nat_full'], knn=G0['CFS-kNN']['nat_full'], nounit=G0['no unit']['nat_full'], trd=G0['TRD']['nat_full']),
                                         dict(cfs=G0['CFS']['d'][1:], knn=G0['CFS-kNN']['d'][1:], nounit=G0['no unit']['d'][1:])))
AB = {}
for t, nm in (('cat', 'LSUN cat 256'), ('horse', 'LSUN horse 256')):
    if True:
        AB[t] = J(f'ab_{t}'); R = AB[t]['R']; GEN.append(('ADM', 'pixel', nm, '6 categories', dict(cfs=R['cfs']['natural'], knn=R['cfsknn']['natural'], nounit=R['nounit']['natural'], trd=R['trd']['natural']),
                                                        dict(cfs=AB[t]['ci']['trd - cfs'], knn=AB[t]['ci']['trd - cfsknn'], nounit=AB[t]['ci']['trd - nounit'])))
AC = {}
for t, nm in (('church', 'LSUN church 256$^{\\dagger}$'), ('bedroom', 'LSUN bedroom 256$^{\\dagger}$'), ('cat', 'LSUN cat 256$^{\\dagger}$')):
    if True:
        AC[t] = J(f'ac_{t}'); R = AC[t]['R']; GEN.append(('DDPM', 'pixel', nm, f"{len(AC[t]['ood'])} categories", dict(cfs=R['cfs']['natural'], knn=R['cfsknn']['natural'], nounit=R['nounit']['natural'], trd=R['trd']['natural']),
                                                        dict(cfs=AC[t]['ci']['trd - cfs'], knn=AC[t]['ci']['trd - cfsknn'], nounit=AC[t]['ci']['trd - nounit'])))
AA = {}
for m, name, idn, ref in (('edm2', 'EDM2-XS', 'ImageNet-1K 512', e3), ('dit', 'DiT-XL/2', 'ImageNet-1K 256', v1['R'])):
    AA[m] = J(f'aa_{m}'); R = AA[m]['R']; assert AA[m]['code_path']['ok'] and all(abs(R[r][lab] - ref[f'std {r}'][lab]) < 0.011 for r in ('trd', 'nounit') for lab in ('near', 'far'))
    GEN += [(name, 'latent', idn, lab, dict(cfs=R['cfs'][lab], knn=R['cfsknn'][lab], nounit=ref['std nounit'][lab], trd=ref['std trd'][lab]),
             dict(cfs=AA[m]['ci'][f'trd - cfs {lab}'], knn=AA[m]['ci'][f'trd - cfsknn {lab}'], nounit=(Y3['ci'] if m == 'edm2' else v1['ci'])[f'trd - nounit {lab}'])) for lab in ('near', 'far')]
GEN.append(('U-ViT-S/2', 'pixel', 'CIFAR-10 32', '9 sets', dict(cfs=None, knn=None, nounit=WE['V1']['R']['nounit']['natural'], trd=WE['V1']['R']['trd']['natural']), dict(nounit=WE['V1']['ci'])))
L = []; prev = None; NTIE = NLOSE = 0
for name, sp, idn, lab, v, c in GEN:
    best = max(x for x in v.values() if x is not None); cell = {}
    for k in ('cfs', 'knn', 'nounit', 'trd'):
        if v[k] is None: cell[k] = '--'; continue
        t = rd(v[k]); t = f'\\textbf{{{t}}}' if v[k] == best else t
        if k != 'trd' and not (c[k][0] > 0):                        # the interval of TRD - this column does not lie above 0
            t += '$^{\\ast}$'; NTIE += c[k][1] >= 0; NLOSE += c[k][1] < 0
        cell[k] = t
    head = (f'{name}' if (name, idn) != prev and name != (prev or ('',))[0] else '') ; first = (name, idn) != prev
    L.append(f"{head} & {idn if first else ''} & {lab} & {cell['cfs']} & {cell['knn']} & {cell['nounit']} & {cell['trd']}\\\\"); prev = (name, idn)
num('GenRows', len(GEN)); num('GenNotAbove', NTIE + NLOSE); num('GenBelow', NLOSE)
W['tab_gen.tex'] = '\n'.join(L) + '\n'
if 'edm2' in AA:
    R = AA['edm2']['R']; cc = AA['edm2']['ci']
    for nm, r in (('Cfs', 'cfs'), ('CfsKnn', 'cfsknn')):
        num(f'AaEdm{nm}Near', rd(R[r]['near'])); num(f'AaEdm{nm}Far', rd(R[r]['far'])); num(f'AaEdm{nm}GapNear', ci(cc[f'trd - {r} near'])); num(f'AaEdm{nm}GapFar', ci(cc[f'trd - {r} far']))
if 'dit' in AA:
    R = AA['dit']['R']; cc = AA['dit']['ci']
    for nm, r in (('Cfs', 'cfs'), ('CfsKnn', 'cfsknn')):
        num(f'AaDit{nm}Near', rd(R[r]['near'])); num(f'AaDit{nm}Far', rd(R[r]['far'])); num(f'AaDit{nm}GapNear', ci(cc[f'trd - {r} near'])); num(f'AaDit{nm}GapFar', ci(cc[f'trd - {r} far']))
if set(AA) == {'edm2', 'dit'}:                                          # the near set SSB-hard on the two latent models: TRD is below the distance-only score and the kNN head of CFS
    for m, T in (('edm2', 'Edm'), ('dit', 'Dit')):
        P = {r: AA[m]['R'][r]['pairs'] for r in ('trd', 'nounit', 'cfs', 'cfsknn')}; assert P['trd']['ssb_hard'] < P['nounit']['ssb_hard'] and P['trd']['ssb_hard'] < P['cfsknn']['ssb_hard'] and P['trd']['ninco'] > max(P[r]['ninco'] for r in ('nounit', 'cfs', 'cfsknn'))
        num(f'Ssb{T}B', rd(P['trd']['ssb_hard'])); num(f'Ssb{T}N', rd(P['nounit']['ssb_hard'])); num(f'Ssb{T}K', rd(P['cfsknn']['ssb_hard']))
L = []                                                                # appendix: CFS on the two latent models, per OOD set
for m, name in (('edm2', 'EDM2-XS (latent, 512)'), ('dit', 'DiT-XL/2 (latent, 256)')):
    if m not in AA: continue
    R = AA[m]['R']; cc = AA[m]['ci']
    for r, rn in (('trd', '\\textbf{\\method}'), ('nounit', 'No unit'), ('cfs', 'CFS'), ('cfsknn', 'CFS-kNN')):
        q = R[r]; L.append((f'\\multirow{{4}}{{*}}{{{name}}}' if r == 'trd' else '') + f" & {rn} & " + ' & '.join(rd(q['pairs'][k]) for k in ('ssb_hard', 'ninco')) + f" & {rd(q['near'])} & " + ' & '.join(rd(q['pairs'][k]) for k in ('inaturalist', 'textures', 'openimage_o')) + f" & {rd(q['far'])} & "
                 + (f"{ci(cc[f'trd - {r} near'])} & {ci(cc[f'trd - {r} far'])}" if r != 'trd' else '&') + '\\\\')
    L[-1] += '\\addlinespace[2pt]'
W['supp_aa.tex'] = '\n'.join(L) + '\n'
L = []
for name, sp, arch, res, ex, parts, vf in ROWS:
    for i, (lab, n0, b0, c) in enumerate(parts):
        L.append((f'{name} ({sp}, {arch}, {res}) & {ex}' if i == 0 else '&') + f' & {lab} & {rd(n0, 2)} & {rd(b0, 2)} & {sg(b0 - n0, 2)} & {ci(c, 2)} & ' + (f'{rd(vf[0])} & {rd(vf[1])}' if i == 0 else '&') + '\\\\')
    L[-1] += '\\addlinespace[1.5pt]'
W['supp_tf.tex'] = '\n'.join(L) + '\n'
num('UvitVtwoDiff', sg(WE['V2']['diff'])); num('UvitVtwoCi', ci(WE['V2']['ci'])); num('DitVtwoFar', sg(v2['R']['std trd']['far'] - v2['R']['std nounit']['far'])); num('DitVtwoNear', sg(v2['R']['std trd']['near'] - v2['R']['std nounit']['near']))
assert WE['V2']['ci'][0] < 0 < WE['V2']['ci'][1] and v2['ci']['trd - nounit near'][0] < 0 < v2['ci']['trd - nounit near'][1] and v2['ci']['trd - nounit far'][0] > 0
num('EdmNb', str(len(Y3['rule']['blocks']))); num('EdmU', str(Y3['rule']['U'] + 1)); num('EdmX', str(Y3['rule']['X'] + 1)); num('EdmTrU', rd(Y3['rule']['transp_at_U'])); num('EdmN', f"{Y3['n_sub']}")
num('EdmDf', rd(Y3['d_g']['0'][0])); num('EdmDz', rd(Y3['d_g']['0'][1])); num('DitDf', rd(v1['d_g']['0'][0])); num('DitDz', rd(v1['d_g']['0'][1]))
num('DitNid', f"{V['n']['imagenet']}"); num('DitNoodMin', f"{min(v for k, v in V['n'].items() if k != 'imagenet')}"); num('DitNoodMax', f"{max(v for k, v in V['n'].items() if k != 'imagenet')}")
num('DitU', str(RU['dit']['U'] + 1)); num('DitNb', str(RU['dit']['n_blocks'])); num('UvitU', str(RU['uvit']['U'] + 1)); num('UvitNb', str(RU['uvit']['n_blocks'])); num('UvitXd', str(RU['uvit']['X_D'] + 1)); assert RU['dit']['X_D'] == RU['dit']['U']
unets = ['edmc10', 'l6svhn', 'dpceleba', 'fmnist']; assert all(abs(RU[t]['X_D'] - RU[t]['X_paper']) <= 2 for t in unets) and all(RU[t]['X_D'] == RU[t]['U'] + 1 for t in ('in64', 'e512'))
num('RuleDMaxIn', rd(max(RU['in64']['D'].values()))); num('RuleDMaxEdm', rd(max(RU['e512']['D'].values()))); num('RuleDMaxDit', rd(max(RU['dit']['D'].values()))); num('RuleDMaxUvit', rd(max(RU['uvit']['D'].values())))
L = []
for lab, F, second, exits in (('U-ViT-S/2', FU, 'f32_inat', [('last', 'V1'), ('rule', 'D'), ('U', 'V2')]), ('DiT-XL/2', FD, 'f256_pl', [('last', 'V1'), ('U (also chosen by the rule)', 'V2')])):
    first = 'f32_oo' if lab.startswith('U-ViT') else 'f256_oo'
    for i, (el, k) in enumerate(exits):
        r = F[k]; b, n = r['R']['trd'], r['R']['nounit']; assert abs(b['mean'] - n['mean'] - r['diff']) < 1e-6
        L.append((lab if i == 0 else '') + f" & {el} & {rd(n['pairs'][first])} & {rd(b['pairs'][first])} & {rd(n['pairs'][second])} & {rd(b['pairs'][second])} & {sg(r['diff'], 2)} & {ci(r['ci'], 2)}\\\\")
    L[-1] += '\\addlinespace[1.5pt]'
W['supp_fresh.tex'] = '\n'.join(L) + '\n'; assert FD['D']['diff'] == FD['V2']['diff'] and all(F[k]['ci'][0] > 0 for F in (FU, FD) for k in ('V1', 'V2', 'D'))
num('FreshDitPlB', rd(FD['V1']['R']['trd']['pairs']['f256_pl'])); num('FreshDitPlN', rd(FD['V1']['R']['nounit']['pairs']['f256_pl']))
T6 = {m: J(f'y6_{m}') for m in ('uvit', 'dit')}
num('SecUvit', rd(T6['uvit']['rows']['trd_v1']['sec_per_image'] * 1000, 1)); num('FracUvit', rd(T6['uvit']['fraction']['trd_v1_over_full'], 2)); num('SecDit', rd(T6['dit']['rows']['trd_v1']['sec_per_image'] * 1000, 1)); num('FracDit', rd(T6['dit']['fraction']['trd_v1_over_full'], 2)); num('SecDitVae', rd(T6['dit']['rows']['vae']['sec_per_image'] * 1000, 1))
if True:
    t = J('y6_e512'); num('SecEdm', rd(t['rows']['trd']['sec_per_image'] * 1000, 1)); num('FracEdm', rd(t['fraction']['trd_over_full'], 2)); num('SecEdmVae', rd(t['rows']['vae']['sec_per_image'] * 1000, 1))

# ================================================================ models trained with a fraction alpha of transposed images (FashionMNIST)
Y1 = J('y1_eval'); M = Y1['models']; ORDER = ['fmnist_s', 'a000', 'a010', 'a025', 'a050']; L = []
tz = lambda m: float(sum(M[m]['tau_median'][s]['z'] for s in '012') / 3); tf = lambda m: float(sum(M[m]['tau_median'][s]['f'] for s in '012') / 3); zl = lambda m: M[m]['iX'] + 1; tzn = lambda m: tz(m) / math.sqrt(zl(m))
for m in ORDER:
    r = M[m]; lab = '0 (model of the main text)' if m == 'fmnist_s' else rd(r['alpha'], 2).rstrip('0').rstrip('.') if float(r['alpha']) else '0 (retrained)'
    L.append(f"{lab} & {'encoder' if r['partU'] == 'enc' else 'decoder'} ${r['resU']}{{\\times}}{r['resU']}$ & {zl(m)} & {rd(r['transp_at_U'])} & {rd(tf(m), 2)} & {rd(tz(m), 2)} & {rd(tzn(m), 2)} & {rd(r['R']['nounit']['natural'], 2)} & {rd(r['R']['trd']['natural'], 2)} & {sg(r['gain'], 2)} {ci(r['ci'], 2)}\\\\")
W['supp_interv.tex'] = '\n'.join(L) + '\n'
seq = [tzn(m) for m in ('a000', 'a010', 'a025', 'a050')]; assert all(a > b for a, b in zip(seq, seq[1:])) and zl('a010') == zl('a025') == zl('a050')
for nm, m in (('A', 'a000'), ('B', 'a010'), ('C', 'a025'), ('D', 'a050')): num('IvZ' + nm, rd(tzn(m), 2)); num('IvF' + nm, rd(tf(m), 2))
num('IvZRatio', rd(100 * tz('a050') / tz('a010'), 0)); num('IvFRatio', rd(100 * tf('a050') / tf('a010'), 0)); num('IvGainMax', rd(max(abs(M[m]['gain']) for m in ORDER), 2)); num('IvNounitMin', rd(min(M[m]['R']['nounit']['natural'] for m in ORDER), 1))
num('IvTrMin', rd(min(M[m]['transp_at_U'] for m in ORDER))); num('IvZlen', str(zl('a050'))); num('IvZlenZero', str(zl('a000')))

# ================================================================ covariate shift
Y5 = J('y5'); C5 = J('y5_c10'); L = []
SETS = [('in_c', 'ImageNet-C'), ('in_c_clean', 'ImageNet-C control'), ('in_r', 'ImageNet-R'), ('in_v2', 'ImageNet-V2')]
for mlab, key in (('ADM', 'ADM'), ('DiT-XL/2', 'DiT-V1')):
    for i, (k, lab) in enumerate(SETS):
        r = Y5[key][k]; L.append((mlab if i == 0 else '') + f" & {lab} & {rd(r['nounit'])} & {rd(r['trd'])} & {sg(r['gain'], 2)} & {ci(r['ci'], 2)}\\\\")
    L[-1] += '\\addlinespace[1.5pt]'
for mlab, key in (('EDM (CIFAR-10)', 'EDM-CIFAR10'), ('U-ViT-S/2', 'UViT-V1')):
    r = C5[key]['c10c']; L.append(f"{mlab} & CIFAR-10-C & {rd(r['nounit'])} & {rd(r['trd'])} & {sg(r['gain'], 2)} & {ci(r['ci'], 2)}\\\\")
W['supp_shift.tex'] = '\n'.join(L) + '\n'
fs = C5['EDM-CIFAR10']['full_spectrum']; num('FsCtenN', rd(fs['nounit']['fsood_natural'])); num('FsCtenB', rd(fs['trd']['fsood_natural'])); num('ShiftCten', sg(C5['EDM-CIFAR10']['c10c']['gain']))
fd = Y5['DiT-V1']['full_spectrum']; num('FsDitFarN', rd(fd['nounit']['fsood_far'])); num('FsDitFarB', rd(fd['trd']['fsood_far'])); fa = Y5['ADM']['full_spectrum']; num('FsAdmFarN', rd(fa['nounit']['fsood_far'])); num('FsAdmFarB', rd(fa['trd']['fsood_far']))
num('FsAdmNearN', rd(fa['nounit']['fsood_near'])); num('FsAdmNearB', rd(fa['trd']['fsood_near'])); num('FsDitNearN', rd(fd['nounit']['fsood_near'])); num('FsDitNearB', rd(fd['trd']['fsood_near']))
fu = C5['UViT-V1']['full_spectrum']; num('FsUvitN', rd(fu['nounit']['fsood_natural'])); num('FsUvitB', rd(fu['trd']['fsood_natural']))
num('CleanAdmB', rd(Y5['ADM']['in_c_clean']['trd'])); num('CleanDitB', rd(Y5['DiT-V1']['in_c_clean']['trd']))
gains = [C5['EDM-CIFAR10']['c10c']['gain'], C5['UViT-V1']['c10c']['gain'], Y5['ADM']['in_c']['gain'], Y5['DiT-V1']['in_c']['gain']]; num('ShiftGainMin', sg(min(gains))); num('ShiftGainMax', sg(max(gains)))

# ================================================================ Proposition 1 as a predictor
Y4 = J('y4_summary'); S4 = Y4['summary']; mn = S4['main']; assert Y4['reading'] == 'predicts'
num('PropN', str(mn['n'])); num('PropNsig', str(mn['n_sig'])); num('PropAgree', str(mn['n_sig'] - mn['n_disagree'])); num('PropRho', rd(mn['spearman_gain'], 2)); num('PropMae', rd(mn['mae_trd'], 2)); num('PropMaeN', rd(mn['mae_nounit'], 2))
num('PropFewTen', rd(100 * mn['few_correct_sig']['10'], 0)); num('PropFewFifty', rd(100 * mn['few_correct_sig']['50'], 0)); L = []
GL = [('testd', 'Five models of the main text'), ('E1-ADM', 'ADM (256)'), ('E1-DiT-V1', 'DiT-XL/2 (to the last block)'), ('E1-DiT-V2', 'DiT-XL/2 (to U)'), ('testd-UViT-V1', 'U-ViT-S/2 (to the last block)'), ('testd-UViT-V2', 'U-ViT-S/2 (to U)')]
assert [g for g, _ in GL] == sorted(Y4['registered_groups'], key=[g for g, _ in GL].index)
def prow(lab, g): return f"{lab} & {g['n']} & {g['n_sig']} & {g['n_sig'] - g['n_disagree']} & {rd(g['spearman_gain'], 2)} & {rd(g['mae_trd'], 2)} & {rd(g['mae_nounit'], 2)} & " + (rd(100 * g['few_correct_sig']['10'], 0) if g['n_sig'] else '--') + '\\\\'
for k, lab in GL: L.append(prow(lab, S4['by_group'][k]))
L.append('\\midrule ' + prow('Total', mn)); L.append('\\midrule ' + prow('EDM2-XS (512)', S4['by_group']['Y3-EDM2-512']))
W['supp_prop.tex'] = '\n'.join(L) + '\n'

# ================================================================ provenance-matched 256x256: ADM LSUN bedroom, OOD = six other LSUN scene categories (more/g256.json)
G = J('g256'); GC = G['cond']; GR = ['TRD', 'no unit', 'f only', 'z only', 'CFS', 'CFS-kNN']; GN = {'TRD': '\\textbf{\\method}', 'no unit': 'No unit (distance only)', 'f only': '$f$ only', 'z only': '$z$ only', 'CFS': 'CFS', 'CFS-kNN': 'CFS-kNN'}
GCN = {'orig': 'Original', 'half': 'Via $128{\\times}128$', 'quarter': 'Via $64{\\times}64$', 'grey': 'Grayscale'}; L = []
assert G['n_id'] == 300 and len(G['n_ood']) == 6 and G['seeds'] == [0, 1, 2] and all(v == 0 for v in G['code_path_check'].values())
for cn in ('orig', 'half', 'quarter', 'grey'):
    R = GC[cn]['rows']
    for r in GR:
        q = R[r]; d = q.get('d')
        L.append((f'\\multirow{{6}}{{*}}{{{GCN[cn]}}}' if r == 'TRD' else '') + f" & {GN[r]} & {rd(q['nat'])} & {rd(q['vflip'])} & {rd(q['fpr'])} & " + (f"{sg(d[0])} {ci(d[1:])}" if d else '') + '\\\\')
        if r in ('no unit', 'CFS', 'CFS-kNN'): assert d[1] > 0, (cn, r)          # TRD above the neighbour score and both CFS heads in every condition (interval above 0)
    L[-1] += '\\midrule' if cn != 'grey' else ''
W['supp_lsun.tex'] = '\n'.join(L) + '\n'; O = GC['orig']['rows']
for nm, r in (('LbBurst', 'TRD'), ('LbNounit', 'no unit'), ('LbFonly', 'f only'), ('LbCfs', 'CFS'), ('LbCfsKnn', 'CFS-kNN')): num(nm, rd(O[r]['nat']))
num('LbGap', rd(O['no unit']['d'][0])); num('LbGapLo', rd(O['no unit']['d'][1])); num('LbGapHi', rd(O['no unit']['d'][2])); num('LbGapCfs', rd(O['CFS']['d'][0])); num('LbGapCfsKnn', rd(O['CFS-kNN']['d'][0]))
num('LbUd', rd(O['TRD']['vflip'])); num('LbUdCfs', rd(O['CFS']['vflip'])); num('LbFpr', rd(O['TRD']['fpr'])); num('LbFprCfs', rd(O['CFS']['fpr']))
num('LbCtlMin', rd(min(GC[c]['rows']['TRD']['nat'] for c in ('half', 'quarter', 'grey')))); num('LbCtlMax', rd(max(GC[c]['rows']['TRD']['nat'] for c in ('half', 'quarter', 'grey'))))
num('LbCfsCtlMin', rd(min(GC[c]['rows'][r]['nat'] for c in ('half', 'quarter', 'grey') for r in ('CFS', 'CFS-kNN')))); num('LbCfsCtlMax', rd(max(GC[c]['rows'][r]['nat'] for c in ('half', 'quarter', 'grey') for r in ('CFS', 'CFS-kNN'))))
num('LbGapFonly', sg(O['f only']['d'][0])); assert O['f only']['d'][2] < 0 and all(GC[c]['rows']['TRD']['nat'] >= O['TRD']['nat'] for c in ('half', 'quarter', 'grey'))   # f alone is above the sum on the original images; no control lowers TRD
num('LbProvMin', '44.2'); num('LbProvMax', '59.1'); num('LbQual', '74.8')      # logistic regression on the making fields, 5-fold CV, against the ID set
num('LbPairMin', rd(min(O['TRD']['pairs'].values()))); num('LbPairMax', rd(max(O['TRD']['pairs'].values()))); assert min(O['TRD']['pairs'], key=O['TRD']['pairs'].get) == 'living_room'

# ================================================================ ADM LSUN cat / horse at 256x256 against six other LSUN object categories (more/ab_*.json)
ABN = {'trd': '\\textbf{\\method}', 'nounit': 'No unit (distance only)', 'fonly': '$f$ only', 'zonly': '$z$ only', 'cfs': 'CFS', 'cfsknn': 'CFS-kNN'}
def verdict(c): return 'above' if c[0] > 0 else ('below' if c[1] < 0 else 'no difference')
BODY = []
for t in ('cat', 'horse'):
    if t not in AB: continue
    E = AB[t]; R = E['R']; oo = E['ood']; assert len(oo) == 6 and E['seeds'] == [0, 1, 2] and E['n']['id'] == 1000; L = []; T = t.capitalize()
    for r in ('trd', 'nounit', 'fonly', 'zonly', 'cfs', 'cfsknn'):
        q = R[r]; c = E['ci'].get(f'trd - {r}')
        L.append(f"{ABN[r]} & " + ' & '.join(rd(q['pairs'][k]) for k in oo) + f" & {rd(q['natural'])} & {rd(q['updown'])} & {rd(q['fpr95'])} & " + (f"{sg(R['trd']['natural'] - q['natural'])} {ci(c)}" if c else '') + '\\\\')
    W[f'supp_ab_{t}.tex'] = '\n'.join(L) + '\n'
    for nm, r in (('Burst', 'trd'), ('Nounit', 'nounit'), ('Fonly', 'fonly'), ('Cfs', 'cfs'), ('CfsKnn', 'cfsknn')): num(f'Ab{T}{nm}', rd(R[r]['natural']))
    for nm, r in (('Nounit', 'nounit'), ('Cfs', 'cfs'), ('CfsKnn', 'cfsknn'), ('Fonly', 'fonly')): num(f'Ab{T}Gap{nm}', sg(R['trd']['natural'] - R[r]['natural']) + ' ' + ci(E['ci'][f'trd - {r}'])); num(f'Ab{T}Verdict{nm}', verdict(E['ci'][f'trd - {r}']))
    num(f'Ab{T}Ud', rd(R['trd']['updown'])); num(f'Ab{T}Fpr', rd(R['trd']['fpr95'])); num(f'Ab{T}PairMin', rd(min(R['trd']['pairs'][k] for k in oo))); num(f'Ab{T}PairMax', rd(max(R['trd']['pairs'][k] for k in oo)))
    num(f'Ab{T}PairMinName', min(oo, key=lambda k: R['trd']['pairs'][k])); num(f'Ab{T}PairMaxName', max(oo, key=lambda k: R['trd']['pairs'][k]))
    rl = E['rule']; num(f'Ab{T}U', rl['U_name'].replace('_', '\\_')); num(f'Ab{T}X', rl['X_name'].replace('_', '\\_')); num(f'Ab{T}Ures', str(rl['res'][rl['U']])); num(f'Ab{T}Xres', str(rl['res'][rl['X']])); num(f'Ab{T}TranspU', rd(rl['transp_at_U']))
    ig = {g: rl['A_by_g'][rl['U']][i] for i, g in enumerate(['rot90', 'rot180', 'rot270', 'hflip', 'vflip', 'transp', 'atransp'])}; assert abs(ig['transp'] - rl['transp_at_U']) < 1e-9
    num(f'Ab{T}Tmax', rd(max(g[5] for g in rl['A_by_g']))); num(f'Ab{T}HflipU', rd(ig['hflip'])); num(f'Ab{T}AU', rd(rl['A'][rl['U']])); num(f'Ab{T}Zonly', rd(R['zonly']['natural'])); num(f'Ab{T}Nsheep', str(E['n']['sheep']))
    num(f'Ab{T}KnnDiff', rd(abs(R['trd']['natural'] - R['cfsknn']['natural']))); num(f'Ab{T}UdCfs', rd(max(R['cfs']['updown'], R['cfsknn']['updown'])))
    BODY.append(t)
num('AbFactShortMin', '50.0'); num('AbFactShortMax', '53.8'); num('AbFactBppMax', '80.6')      # logs/sx/ab_data.log (prep): AUROC of one file fact, test ID against each OOD set
if len(BODY) == 2:                                                    # the sentences of the manuscript about the two tiers
    vd = {t: {r: verdict(AB[t]['ci'][f'trd - {r}']) for r in ('nounit', 'cfs', 'cfsknn', 'fonly')} for t in ('cat', 'horse')}
    assert vd['cat'] == dict(nounit='no difference', cfs='no difference', cfsknn='below', fonly='above') and vd['horse'] == dict(nounit='above', cfs='above', cfsknn='no difference', fonly='above'), vd
    assert all(AB[t]['R']['zonly']['natural'] > AB[t]['R']['trd']['natural'] for t in AB) and AB['cat']['rule']['transp_at_U'] < 55 and AB['cat']['R']['fonly']['natural'] < 53
    assert AB['cat']['n']['sheep'] == AB['horse']['n']['sheep'] == 958
if set(AA) == {'edm2', 'dit'}: assert all(AA[m]['ci'][f'trd - {r} {lab}'][0] > 0 for m in AA for r in ('cfs', 'cfsknn', 'nounit') for lab in ('near', 'far'))   # TRD above both CFS heads and no unit on both latent models
# the counts of the main text: of the 7 other models, the unit adds to the distance on NUNIT, TRD is above both CFS heads on NCFS of the NCFSRUN with CFS
MODELS = {}
for name, sp, idn, lab, v, c in GEN:
    if name != 'DDPM': MODELS.setdefault((name, idn), []).append((v, c))            # the three DDPM tiers (corrected rule) are counted apart
num('GenModels', len(MODELS)); num('GenUnitHelps', sum(all(c['nounit'][0] > 0 for v, c in rows) for rows in MODELS.values()))
num('GenCfsRun', sum(all(v['cfs'] is not None for v, c in rows) for rows in MODELS.values())); num('GenCfsAbove', sum(all(v['cfs'] is not None and c['cfs'][0] > 0 and c['knn'][0] > 0 for v, c in rows) for rows in MODELS.values()))
ALLM = {}
for name, sp, idn, lab, v, c in GEN: ALLM.setdefault((name, idn), []).append((v, c))                   # every model of Table 2, the three DDPM tiers included
num('GenModelsAll', len(ALLM)); num('GenUnitHelpsAll', sum(all(c['nounit'][0] > 0 for v, c in rows) for rows in ALLM.values()))

# ================================================================ the design choices on val1 alone (main/summary_m.json, main/sum_tra.json)
SM = J('summary_m')
NT = dict(re.findall(r'\\newcommand\{\\n(\w+)\}\{([^}]*)\}', open(os.path.join(STAGE, 'numbers_main.tex')).read())); nv = lambda k: (float(NT[k + 'One']), float(NT[k + 'Two']))
AX = [('Unit', [('None', nv('ValNone'), 0), ('Transposition', nv('ValTr'), 1)]),
      ('Descriptors', [('$f$ only', nv('ValFonly'), 0), ('$z$ only', nv('ValZonly'), 0), ('$f$ and $z$', nv('ValTr'), 1), ('$f$, $z$ and the distance at an encoder block', tuple(SM['enc5']['U + z + dist E']), 0)]),
      ('Neighbor weights', [('Nearest neighbor only', nv('ValRone'), 0), ('100 nearest, equal weights', nv('ValRhund'), 0), ('$1/k$', nv('ValTr'), 1)]),
      ('Factors $d_g$', [('Not applied', nv('ValNoD'), 0), ('Applied', nv('ValTr'), 1)]),
      ('$\\sigma_1$', [(lab, tuple(SM['sig5'][k][:2]), int(k == 's010')) for lab, k in (('0.002', 's002'), ('0.005', 's005'), ('0.01', 's010'), ('0.02', 's020'), ('0.05', 's050'))])]
assert abs(SM['sig5']['s010'][0] - nv('ValTr')[0]) < 0.006 and abs(SM['sig5']['s010'][1] - nv('ValTr')[1]) < 0.006 and abs(SM['enc5']['U + z'][1] - nv('ValTr')[1]) < 0.02
L = []; SAME, DIFF, GAP1, LOSS2 = [], [], [], []
for ax, C in AX:
    b1 = max(v[0] for _, v, _ in C); b2 = max(v[1] for _, v, _ in C); ad = [v for _, v, a in C if a][0]
    for i, (lab, v, a) in enumerate(C):
        L.append((f'\\multirow{{{len(C)}}}{{*}}{{{ax}}}' if i == 0 else '') + f" & {lab}" + (' (adopted)' if a else '') + f" & {'%s' % (('\\textbf{%.2f}' % v[0]) if v[0] == b1 else '%.2f' % v[0])} & {'%s' % (('\\textbf{%.2f}' % v[1]) if v[1] == b2 else '%.2f' % v[1])}\\\\")
    L[-1] += '\\addlinespace[2pt]'
    (SAME if ad[0] == b1 else DIFF).append(ax); assert ad[1] == b2, ax                    # the adopted candidate is the best on val2 in every choice
    if ad[0] != b1: w = [v for _, v, _ in C if v[0] == b1][0]; GAP1.append(b1 - ad[0]); LOSS2.append(ad[1] - w[1])
W['supp_val1.tex'] = '\n'.join(L) + '\n'
assert SAME == ['Unit', 'Factors $d_g$'] and DIFF == ['Descriptors', 'Neighbor weights', '$\\sigma_1$'], (SAME, DIFF)
num('VoGapMin', '%.2f' % min(GAP1)); num('VoGapMax', '%.2f' % max(GAP1)); num('VoLossMin', '%.2f' % min(LOSS2)); num('VoLossMax', '%.2f' % max(LOSS2)); num('VoSigOne', '%.2f' % SM['sig5']['s002'][0]); num('VoSigTwo', '%.2f' % SM['sig5']['s002'][1])

# ================================================================ the corrected readout rule on three DDPM models and images never used (more/ac_*.json)
L = []
for t in ('church', 'bedroom', 'cat'):
    if t not in AC: continue
    E = AC[t]; R = E['R']; T = t.capitalize(); rl = E['rule']; assert E['seeds'] == [0, 1, 2] and E['n']['id'] == 1000
    for r in ('trd', 'nounit', 'fonly', 'zonly', 'cfs', 'cfsknn'):
        q = R[r]; c = E['ci'].get(f'trd - {r}')
        L.append((f'\\multirow{{6}}{{*}}{{{t}}}' if r == 'trd' else '') + f" & {ABN[r]} & {rd(q['natural'])} & {rd(min(q['pairs'][k] for k in E['ood']))}--{rd(max(q['pairs'][k] for k in E['ood']))} & {rd(q['updown'])} & {rd(q['fpr95'])} & " + (f"{sg(R['trd']['natural'] - q['natural'])} {ci(c)}" if c else '') + '\\\\')
    L[-1] += '\\addlinespace[2pt]'
    for nm, r in (('Burst', 'trd'), ('Nounit', 'nounit'), ('Fonly', 'fonly'), ('Zonly', 'zonly'), ('Cfs', 'cfs'), ('CfsKnn', 'cfsknn')): num(f'Ac{T}{nm}', rd(R[r]['natural']))
    for nm, r in (('Nounit', 'nounit'), ('Cfs', 'cfs'), ('CfsKnn', 'cfsknn'), ('Fonly', 'fonly')): num(f'Ac{T}Gap{nm}', sg(R['trd']['natural'] - R[r]['natural']) + ' ' + ci(E['ci'][f'trd - {r}'])); num(f'Ac{T}Verdict{nm}', verdict(E['ci'][f'trd - {r}']))
    num(f'Ac{T}TU', rd(rl['transp_at_U'])); num(f'Ac{T}Ures', str(rl['res'][rl['U']])); num(f'Ac{T}Xres', str(rl['res'][rl['X']])); num(f'Ac{T}Ud', rd(R['trd']['updown'])); num(f'Ac{T}Fpr', rd(R['trd']['fpr95']))
    if 'natural_idval' in R['trd']:
        for nm, r in (('Burst', 'trd'), ('Nounit', 'nounit'), ('Cfs', 'cfs'), ('CfsKnn', 'cfsknn')): num(f'Ac{T}Val{nm}', rd(R[r]['natural_idval']))
if len(AC) == 3:                                                      # the sentences of the manuscript about the three tiers
    vd = {t: {r: verdict(AC[t]['ci'][f'trd - {r}']) for r in ('nounit', 'cfs', 'cfsknn')} for t in AC}; tu = {t: AC[t]['rule']['transp_at_U'] for t in AC}
    assert all(v == 'above' for t in ('church', 'bedroom') for v in vd[t].values()), vd                           # church, bedroom: above no unit and both CFS heads
    assert vd['cat']['nounit'] == 'no difference' and vd['cat']['cfs'] == 'below' and vd['cat']['cfsknn'] == 'below', vd   # cat: no unit gain, below both CFS heads
    assert all(abs(max(AC[t]['rule']['T']) - tu[t]) < 1e-9 for t in AC)                                         # new rule: U is the block where the transposition is told apart best
    num('AcNup', str(sum(all(v == 'above' for v in vd[t].values()) for t in AC)))
    assert len(ALLM) == 10 and sum(all(c['nounit'][0] > 0 for v, c in rows) for rows in ALLM.values()) == 8
W['supp_ac.tex'] = '\n'.join(L) + '\n'

W['numbers2.tex'] = '% written by tables/other_denoisers.py\n' + ''.join(f'\\newcommand{{\\x{k}}}{{{v}}}\n' for k, v in NUM.items())
for fn, body in W.items(): open(os.path.join(STAGE, fn) if fn in ('numbers2.tex', 'tab_gen.tex') else out(fn), 'w').write(body if fn in ('numbers2.tex', 'tab_gen.tex') else revise(body))
print(len(W), 'files,', len(NUM), 'numbers')
