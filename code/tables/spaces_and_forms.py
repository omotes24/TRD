# spaces_and_forms.py -- numbers and table bodies on the space of the distance, simpler forms of the score, the size of the bank and redraws of the evaluation images
#   (Section 6.5; Appendix L).  Input: results/rv.
#     score_<key>.json   development images (val1, val2; bank of 5,000 training images, noise seed 0): every variant without ('none') and with ('unit') the reference distance
#     random_<key>.json  the score with permuted weights;   test_forms.json, test_bank_small.json: test split, noise seeds 0 to 2;   ai_eval.json: five redraws
import json, os, re
import numpy as np
from paths import OUT, result
D = result('rv')
T = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']                  # column order: CIFAR-10, SVHN, CelebA, ImageNet-64, FashionMNIST
S = {t: json.load(open(f'{D}/score_{t}.json')) for t in T}; R = {t: json.load(open(f'{D}/random_{t}.json')) for t in T}
TF = json.load(open(f'{D}/test_forms.json')); TB = json.load(open(f'{D}/test_bank_small.json')); AI = json.load(open(f'{D}/ai_eval.json'))['part1']
old = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}', open(os.path.join(OUT, 'numbers.tex')).read()))
f1 = lambda v: '%.1f' % v; f2 = lambda v: '%.2f' % v; sg = lambda v, f=f2: ('$+$' if float(f(v)) >= 0 else '$-$') + f(abs(v))
key = lambda k, t: k(S[t]) if callable(k) else k
def ids(k, w):  return np.array([S[t]['res'][key(k, t)][w] for t in T])   # [5, 2]: per ID dataset, (val1, val2)
def dv(k, w):   return ids(k, w).mean(0)                                 # five-mean (val1, val2)
fU = lambda s: 'f@%d' % s['U']
N = {}                                                                  # macros
def put(name, val): assert name not in N and name not in old, name; N[name] = val

# ------------------------------------------------------------------ development images: where the distance is measured
tr_no, tr = dv('f+zX (TRD)', 'none'), dv('f+zX (TRD)', 'unit')
assert [f2(v) for v in (*tr_no, *tr)] == [old['nValNoneOne'], old['nValNoneTwo'], old['nValTrOne'], old['nValTrTwo']]          # the code path reproduces the manuscript
for nm, k in (('Pix', 'pix'), ('Out', 'out010'), ('Res', 'res010'), ('Fone', fU), ('Ftwo', 'zX'), ('Zall', 'zall'), ('FZall', 'f+zall'), ('Both', 'f+zU')):
    a, b = dv(k, 'none'), dv(k, 'unit')
    for i, s in enumerate(('One', 'Two')): put(f'rDv{nm}No{s}', f2(a[i])); put(f'rDv{nm}Tr{s}', f2(b[i])); put(f'rDv{nm}Gain{s}', f1(b[i] - a[i]))
for nm, k in (('Con', 'pix|contrast'), ('Hf', 'pix|hflip'), ('Sh', 'pix|shuffled'), ('Nn', 'pix|knn10'), ('FCon', 'f@U|tau=contrast'), ('FPix', 'f@U|tau=pix'), ('FDef', 'f@U|tau=defect010')):
    b = dv(k, 'unit')
    for i, s in enumerate(('One', 'Two')): put(f'rDv{nm}{s}', f2(b[i]))
p = ids('pix', 'unit'); put('rDvPixCtenTwo', f1(p[0, 1])); put('rDvPixInTwo', f1(p[3, 1])); put('rDvPixFmTwo', f1(p[4, 1])); put('rDvPixCelTwo', f1(p[2, 1])); put('rDvPixSvTwo', f1(p[1, 1]))
rn = np.array([R[t]['TRD']['none'] for t in T]); rt = np.array([R[t]['TRD']['tau'] for t in T])
for i, s in enumerate(('One', 'Two')):
    put(f'rDvRndNo{s}', f2(rn.mean(0)[i])); put(f'rDvRndTr{s}', f2(rt.mean(0)[i])); put(f'rDvRndGain{s}', f1(rt.mean(0)[i] - rn.mean(0)[i])); put(f'rDvRndDrop{s}', f1(tr[i] - rt.mean(0)[i]))
put('rDvTrdGainTwo', f1(tr[1] - tr_no[1])); put('rDvNoDOne', f2(dv('f+zX (TRD)', 'unit_no_d')[0])); put('rDvNoDTwo', f2(dv('f+zX (TRD)', 'unit_no_d')[1]))
# the readout block moved by k blocks (the exit block stays)
KS = [-3, -2, -1, 0, 1, 2, 3]; sh = {k: (dv(lambda s, k=k: 'f@%d+zX' % (s['U'] + k), 'none'), dv(lambda s, k=k: 'f@%d+zX' % (s['U'] + k), 'unit')) for k in KS}
assert f2(sh[0][1][1]) == old['nValTrTwo']
up = [sh[k][1][1] for k in (1, 2, 3)]; dn = [sh[k][1][1] for k in (-3, -2, -1)]; no = [sh[k][0][1] for k in KS]
put('rBlkUpMin', f1(min(up))); put('rBlkUpMax', f1(max(up))); put('rBlkDnMin', f1(min(dn))); put('rBlkDnMax', f1(max(dn))); put('rBlkNoMin', f1(min(no))); put('rBlkNoMax', f1(max(no)))
put('rBlkUpLoss', f1(tr[1] - min(up))); put('rBlkDnLoss', f1(tr[1] - min(dn))); put('rBlkNoLoss', f1(tr_no[1] - min(no)))

# ------------------------------------------------------------------ test split: simpler forms and the size of the bank
F = TF['forms']; assert f1(F['TRD']['tau']['mean']) == old['nOursT'] and f1(F['TRD']['none']['mean']) == old['nNoUnitT']
for nm, k in (('Trd', 'TRD'), ('Fone', 'f only'), ('Ftwo', 'z only'), ('Both', 'f + z up to U'), ('NoD', 'no d_g'), ('Max', 'max of the two relative distances')):
    put(f'rTf{nm}', f1(F[k]['tau']['mean'])); put(f'rTf{nm}No', f1(F[k]['none']['mean'])); put(f'rTf{nm}Gain', f1(F[k]['tau']['mean'] - F[k]['none']['mean']))
g = [F[k]['tau']['mean'] - F[k]['none']['mean'] for k in ('TRD', 'f only', 'z only', 'f + z up to U', 'no d_g', 'max of the two relative distances')]; put('rTfGainMin', f1(min(g))); put('rTfGainMax', f1(max(g)))
ls = [F['TRD']['tau']['mean'] - F[k]['tau']['mean'] for k in ('f only', 'z only', 'f + z up to U', 'no d_g')]; put('rTfLossMin', f1(min(ls))); put('rTfLossMax', f1(max(ls)))
for nm, k in (('Fone', 'f only'), ('Ftwo', 'z only'), ('Both', 'f + z up to U'), ('NoD', 'no d_g')): put(f'rTf{nm}Loss', f1(F['TRD']['tau']['mean'] - F[k]['tau']['mean']))
BK = {**{int(k): v for k, v in TB['bank'].items()}, **{int(k): v for k, v in TF['bank'].items()}}; SZ = sorted(BK); assert SZ == [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
assert abs(BK[50000]['tau']['mean'] - F['TRD']['tau']['mean']) < 1e-9
W = {50: 'Fifty', 100: 'Hundred', 500: 'FiveH', 50000: 'Full'}
for n, w in W.items(): put(f'rBk{w}', f1(BK[n]['tau']['mean'])); put(f'rBk{w}No', f1(BK[n]['none']['mean']))
put('rBkLoss', f1(BK[50000]['tau']['mean'] - BK[500]['tau']['mean'])); put('rBkLossFifty', f1(BK[50000]['tau']['mean'] - BK[50]['tau']['mean']))

# ------------------------------------------------------------------ five redraws of the evaluation images
for nm, k in (('Trd', 'TRD'), ('No', 'no unit'), ('Cfs', 'CFS'), ('Knn', 'CFS-kNN')):
    put(f'rAi{nm}', f2(AI[k]['five']['mean'])); put(f'rAi{nm}Sd', f2(AI[k]['five']['sd']))
    if k != 'TRD': put(f'rAiGap{nm}', f2(AI[k]['diff_five']['mean'])); put(f'rAiGap{nm}Sd', f2(AI[k]['diff_five']['sd']))
open(os.path.join(OUT, 'numbers_rv.tex'), 'w').write('% written by tables/spaces_and_forms.py from rv/*.json (do not edit by hand)\n' + ''.join('\\newcommand{\\%s}{%s}\n' % kv for kv in N.items()))

# ------------------------------------------------------------------ labels
EN = dict(g_pix='\\emph{Distance between pixels}', g_out='\\emph{Distance between denoiser outputs}', g_f='\\emph{Distance between descriptors $f_1$ (trained denoiser)}', g_all='\\emph{Both descriptors}',
  ref_t='Transposition $|\\Tm x_i-x_i|$', ref_c='Contrast $|x_i-\\bar{x}_i|$', ref_r90='Rotation by $90^{\\circ}$', ref_r180='Rotation by $180^{\\circ}$', ref_vf='Vertical flip', ref_hf='Left--right flip',
  ref_at='Anti-transposition', ref_sh='Transposition, shuffled among the training images', ref_nn='Distance to the 10th nearest training image', pixn='Centered pixels of unit length, transposition', pix8='Pixels averaged to $8{\\times}8$, transposition',
  out_s='$D_\\theta(y)$, $\\sigma=%s$; reference: output defect', res_s='$D_\\theta(y)-y$, $\\sigma=%s$; reference: output defect',
  f_t='Transposition $|f_1(\\Tm x_i)-f_1(x_i)|$', f_hf='Left--right flip $|f_1(\\Sm x_i)-f_1(x_i)|$', f_pix='Pixel distance $|\\Tm x_i-x_i|$', f_con='Pixel contrast $|x_i-\\bar{x}_i|$', f_def='Output defect, $\\sigma=%s$',
  all_rnd='Permuted weights', all_trd='Trained denoiser (\\method)',
  m_trd='\\method{} ($f_1$ at $b_1$, $f_2$ up to $b_2$)', m_nod='\\quad without the factors $d_j$', m_fone='$f_1$ only', m_ftwo='$f_2$ only (blocks up to $b_2$)', m_zu='$f_2$ only, blocks up to $b_1$', m_zall='$f_2$ only, all blocks',
  m_both='$f_1$ and $f_2$, blocks up to $b_1$', m_fzall='$f_1$ and $f_2$, all blocks', m_fzall_nod='\\quad without the factors $d_j$', m_fla='$f_1$ and the channel amplitudes of $b_1$', m_max='Larger of the two relative distances',
  m_l2='Euclidean norm of the two relative distances', full='(full)', r_trd='\\method', r_no='No reference', r_cfs='CFS', r_knn='CFS-kNN', w_rnd='Permuted weights', w_trd='Trained weights')
L = EN
def write(name, rows): open(os.path.join(OUT, name), 'w').write('% written by tables/spaces_and_forms.py from rv/*.json (do not edit by hand)\n' + '\n'.join(rows) + '\n'); print('written', name, len(rows))
c4 = lambda a, b: ' & '.join(('--' if a is None else f2(a[i])) + ' & ' + f2(b[i]) for i in (0, 1))        # val1 none, val1 ref, val2 none, val2 ref
rnd4 = (rn.mean(0), rt.mean(0))

tb = lambda k: f1(F[k]['none']['mean']) + ' & ' + f1(F[k]['tau']['mean'])

# ------------------------------------------------------------------ Appendix: where the distance is measured (val2 per ID dataset with the reference; five-means)
def row(label, k, ref_only=False, src=None):
    if src is None: a, b, per = dv(k, 'none'), dv(k, 'unit'), ids(k, 'unit')[:, 1]
    else: a, b, per = src
    return label + ' & ' + ' & '.join(f1(v) for v in per) + ' & ' + c4(None if ref_only else a, b) + '\\\\'
head = lambda g: '\\multicolumn{10}{@{}l}{%s}\\\\' % L[g]
rows = [head('g_pix'), row(L['ref_t'], 'pix')]
rows += [row('\\quad ' + L[l], k, True) for l, k in (('ref_c', 'pix|contrast'), ('ref_r90', 'pix|rot90'), ('ref_r180', 'pix|rot180'), ('ref_at', 'pix|atransp'), ('ref_vf', 'pix|vflip'), ('ref_hf', 'pix|hflip'), ('ref_sh', 'pix|shuffled'), ('ref_nn', 'pix|knn10'))]
rows += [row(L['pixn'], 'pixn'), row(L['pix8'], 'pix8'), '\\midrule', head('g_out')]
rows += [row(L['out_s'] % s, 'out' + k) for k, s in (('010', '0.01'), ('100', '0.1'), ('500', '0.5'))] + [row(L['res_s'] % s, 'res' + k) for k, s in (('010', '0.01'), ('100', '0.1'), ('500', '0.5'))]
rows += ['\\midrule', head('g_f'), row(L['f_t'], fU)]
rows += [row('\\quad ' + L['f_hf'], 'f@U|hflip', True), row('\\quad ' + L['f_pix'], 'f@U|tau=pix', True), row('\\quad ' + L['f_con'], 'f@U|tau=contrast', True)]
rows += [row('\\quad ' + L['f_def'] % s, 'f@U|tau=defect' + k, True) for k, s in (('010', '0.01'), ('100', '0.1'), ('500', '0.5'))]
rows += ['\\midrule', head('g_all'), row(L['all_rnd'], None, src=(rn.mean(0), rt.mean(0), rt[:, 1])), row(L['all_trd'], 'f+zX (TRD)') + '\\bottomrule']
write('supp_rv_space.tex', rows)

# ------------------------------------------------------------------ Appendix: simpler forms (development images and test split)
def frow(label, k, tk=None, nod=False):
    a, b = dv(k, 'none'), dv(k, 'unit_no_d' if nod else 'unit')
    t = '-- & --' if tk is None else tb(tk)
    return label + ' & ' + c4(None if nod else a, b) + ' & ' + t + '\\\\'
rows = [frow(L['m_trd'], 'f+zX (TRD)', 'TRD'), frow(L['m_nod'], 'f+zX (TRD)', None, True).replace('-- & --\\\\', '%s & %s\\\\' % ('--', f1(F['no d_g']['tau']['mean']))),
        frow(L['m_fone'], fU, 'f only'), frow(L['m_ftwo'], 'zX', 'z only'), frow(L['m_zu'], 'zU'), frow(L['m_both'], 'f+zU', 'f + z up to U'), '\\midrule',
        frow(L['m_zall'], 'zall'), frow(L['m_fzall'], 'f+zall'), frow(L['m_fzall_nod'], 'f+zall', None, True), '\\midrule',
        frow(L['m_fla'], 'f+la@U'), frow(L['m_max'], 'joint-max(f,zX)', 'max of the two relative distances'), frow(L['m_l2'], 'joint-l2(f,zX)') + '\\bottomrule']
write('supp_rv_forms.tex', rows)

# ------------------------------------------------------------------ Appendix: size of the bank (test split), the readout block (development images)
rows = [('%s%s' % ('{:,}'.format(n), '' if n < 50000 else ' ' + L['full'])) + ' & ' + ' & '.join(f1(v) for v in BK[n]['tau']['ids']) + ' & ' + f1(BK[n]['none']['mean']) + ' & ' + f1(BK[n]['tau']['mean']) + '\\\\' for n in SZ]
rows[-1] += '\\bottomrule'; write('supp_rv_bank.tex', rows)
rows = [('$%s%d$' % ('+' if k > 0 else ('-' if k < 0 else ''), abs(k))) + ' & ' + c4(*sh[k]) + '\\\\' for k in KS]; rows[-1] += '\\bottomrule'; write('supp_rv_block.tex', rows)

# ------------------------------------------------------------------ Appendix: redraws of the evaluation images; shuffled weights
rows = []
for l, k in (('r_trd', 'TRD'), ('r_no', 'no unit'), ('r_cfs', 'CFS'), ('r_knn', 'CFS-kNN')):
    v = AI[k]['five']; d = AI[k].get('diff_five')
    rows.append(L[l] + ' & ' + ' & '.join(f2(x) for x in v['values']) + ' & $%s\\pm%s$ & ' % (f2(v['mean']), f2(v['sd'])) + ('--' if d is None else '$%s\\pm%s$' % (f2(d['mean']), f2(d['sd']))) + '\\\\')
rows[-1] += '\\bottomrule'; write('supp_rv_redraw.tex', rows)
tn, tt = ids('f+zX (TRD)', 'none'), ids('f+zX (TRD)', 'unit')
def wrow(label, a, b, i): return label + ' & ' + ' & '.join(f1(a[j, i]) + ' & ' + f1(b[j, i]) for j in range(5)) + ' & ' + f2(a.mean(0)[i]) + ' & ' + f2(b.mean(0)[i]) + '\\\\'
write('supp_rv_random.tex', ['val1 & ' + wrow(L['w_rnd'], rn, rt, 0), ' & ' + wrow(L['w_trd'], tn, tt, 0) + '\\addlinespace[2pt]', 'val2 & ' + wrow(L['w_rnd'], rn, rt, 1), ' & ' + wrow(L['w_trd'], tn, tt, 1) + '\\bottomrule'])
print(len(N), 'macros')
