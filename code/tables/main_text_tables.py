# main_text_tables.py -- the three tables of the main text: tab_ref.tex (Table 1, which symmetry gives the reference), tab_space.tex (Table 2, the same ratio in data
#   space and in representation space) and tab_det.tex (Table 3, comparison with prior detectors).
#   Input: results/reference, results/main, results/rv, results/interventions, and the output of the other scripts.
import os, re, sys, json
from paths import out, result
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; mean = lambda v: sum(v) / len(v)
def save(f, o): open(out(f), 'w', encoding='utf-8').write('\n'.join(o) + '\n'); print(f); print('\n'.join(o[1:]))
# ------------------------------------------------------------------ Table 1
REF = {t: json.load(open(result('reference', f'maps_{t}.json')))['res'] for t in TAGS}; MV = json.load(open(result('main', 'mv2.json')))
disc = {g: mean([MV['res'][t]['ori']['auroc'][i] for t in TAGS]) for i, g in enumerate(MV['ori'])}; au = lambda g, v: mean([REF[t][g][v] for t in TAGS])
full = [l for l in open(out('tab_unit.tex'), encoding='utf-8') if '&' in l and not l.startswith('%')]; last = lambda i: re.sub(r'\\textbf\{([^}]*)\}', r'\1', full[i].split('&')[-1]).split('\\\\')[0].strip()   # last column: test images
row = lambda name, g, t, b=False: name + ' & ' + ' & '.join((f'\\textbf{{{v}}}' if b else v) for v in (f'{disc[g]:.1f}', f'{au("st_" + g, "val1"):.1f}', f'{au("st_" + g, "val2"):.1f}', t)) + '\\\\'
def rng(v): a, b = f'{min(v):.1f}', f'{max(v):.1f}'; return a if a == b else a + '--' + b
three = ['rot90', 'rot270', 'atransp']
o = ['% written by tables/main_text_tables.py',
     row('\\textbf{Transposition (\\method)}', 'transp', last(0), True),
     'Rotation by $90^{\\circ}$, $270^{\\circ}$; anti-transposition' + ' & ' + ' & '.join([rng([disc[g] for g in three]), rng([au('st_' + g, 'val1') for g in three]), rng([au('st_' + g, 'val2') for g in three]), '--']) + '\\\\',
     row('Rotation by $180^{\\circ}$', 'rot180', last(4)), row('Vertical flip', 'vflip', last(5)), row('Left--right flip', 'hflip', last(6)) + '\\midrule',
     'Transposition, shuffled among images' + ' & -- & @S1@ & @S2@ & --\\\\', 'Distance to the 10th neighbor' + ' & -- & @N1@ & @N2@ & --\\\\\\midrule',
     'No reference' + f' & -- & {au("none", "val1"):.1f} & {au("none", "val2"):.1f} & {last(8)}\\\\\\bottomrule']
mac = {m.group(1): m.group(2) for f in ('numbers.tex', 'numbers_add.tex', 'numbers_rv.tex', 'numbers_ak.tex', 'numbers_rev.tex') for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', open(out(f), encoding='utf-8').read(), re.M)}
for a, k in (('@S1@', 'nValShufOne'), ('@S2@', 'nValShufTwo'), ('@N1@', 'nValNnOne'), ('@N2@', 'nValNnTwo')): assert mac[k][-1] != '5', k; o = [l.replace(a, f'{float(mac[k]):.1f}') for l in o]   # no second digit 5: rounding twice gives the same value
assert abs(au('none', 'val1') - float(mac['nValNoneOne'])) < 0.006 and abs(au('st_transp', 'val2') - float(mac['nValTrTwo'])) < 0.006; save('tab_ref.tex', o)
# ------------------------------------------------------------------ Table 2 (rv/score_*.json, rv/random_*.json, reference/cfs_knn_*.json, reference/maps_*.json)
SC = {t: json.load(open(result('rv', f'score_{t}.json'))) for t in TAGS}; RN = {t: json.load(open(result('rv', f'random_{t}.json'))) for t in TAGS}; PL = {t: json.load(open(result('reference', f'cfs_knn_{t}.json')))['res'] for t in TAGS}
sc = lambda k, w, i: mean([SC[t]['res'][k(SC[t]) if callable(k) else k][w][i] for t in TAGS]); fU = lambda q: 'f@%d' % q['U']; fUh = lambda q: 'f@%d|hflip' % q['U']
def cells(name, k, h): return name, [sc(k, 'none', 0), sc(k, 'unit', 0), sc(k, 'none', 1), sc(k, 'unit', 1), h]
R2 = [cells('\\quad pixels, $\\phi(x)=x$', 'pix', sc('pix|hflip', 'unit', 1)), cells('\\quad output of the denoiser', 'out010', sc('out010|hflip', 'unit', 1)),
      cells('\\quad $f_1$', fU, sc('f@U|hflip', 'unit', 1)), cells('\\quad $f_1$ and $f_2$ (\\method)', 'f+zX (TRD)', au('st_hflip', 'val2')),
      ('\\quad same, weights permuted', [mean([RN[t]['TRD'][w][i] for t in TAGS]) for i in (0, 1) for w in ('none', 'tau')] + [mean([json.load(open(result('interventions', f'weights_{t}.json')))['up']['mean']['flip'][1] for t in TAGS])]),
      ('\\quad features of CFS-kNN', [mean([PL[t][w][v] for t in TAGS]) for v in ('val1', 'val2') for w in ('none', 'transp')] + [mean([PL[t]['hflip']['val2'] for t in TAGS])])]
for (_, v), ks in zip(R2, (['rDvPixNoOne', 'rDvPixTrOne', 'rDvPixNoTwo', 'rDvPixTrTwo', 'rDvHfTwo'], ['rDvOutNoOne', 'rDvOutTrOne', 'rDvOutNoTwo', 'rDvOutTrTwo', 'akOutHfTwo'], ['rDvFoneNoOne', 'rDvFoneTrOne', 'rDvFoneNoTwo', 'rDvFoneTrTwo', 'akFHfTwo'],
                         ['nValNoneOne', 'nValTrOne', 'nValNoneTwo', 'nValTrTwo', 'nValHfTwo'], ['rDvRndNoOne', 'rDvRndTrOne', 'rDvRndNoTwo', 'rDvRndTrTwo', 'rwPermFlipTwo'], ['akPlugNoOne', 'akPlugTrOne', 'akPlugNoTwo', 'akPlugTrTwo', 'akPlugHfTwo'])):
    for x, k in zip(v, ks): assert abs(x - float(mac[k])) < (0.06 if k.startswith('rw') else 0.006), (k, x, mac[k])   # the macros of numbers_rev.tex have one decimal
L2 = [n + ' & ' + ' & '.join('--' if x is None else (f'\\textbf{{{x:.1f}}}' if 'method' in n and i in (1, 3) else f'{x:.1f}') for i, x in enumerate(v)) + '\\\\' for n, v in R2]
save('tab_space.tex', ['% written by tables/main_text_tables.py', '\\multicolumn{6}{@{}l}{' + 'data space' + '}\\\\', L2[0], L2[1] + '\\addlinespace[1.5pt]', '\\multicolumn{6}{@{}l}{' + 'representation space' + '}\\\\', *L2[2:-1], L2[-1] + '\\bottomrule'])
# ------------------------------------------------------------------ Table 3
prior = []; part = None
for l in open(out('tab_main.tex'), encoding='utf-8'):
    if l.startswith('%') or not l.strip(): continue
    if l.startswith('\\multicolumn'): part = 'D' if part is None else 'T'; continue
    if part == 'T': c = [re.sub(r'\$\^\{\\dagger\}\$', '', q).strip() for q in re.sub(r'\\\\(\\midrule)?\s*$', '', l.strip()).split('&')]; assert len(c) == 11, l; prior.append((c[0], c[6], c[8], c[9]))
assert len(prior) == 8; prior += [('CFS-kNN', mac['nPriorT'], mac['nPriorFprT'], '1'), ('CFS', mac['nDiagT'], mac['nDiagFprT'], '1')]; prior.sort(key=lambda r: -float(r[1]))
save('tab_det.tex', ['% written by tables/main_text_tables.py: test images', f'\\method & {mac["nOursT"]} & {mac["nFprT"]} & 0.61$^{{\\ddagger}}$\\\\', '\\quad no reference' + f' & {mac["nNoUnitT"]} & {mac["nNoUnitFprT"]} & 0.61$^{{\\ddagger}}$\\\\\\midrule'] + [' & '.join(r) + '\\\\' for r in prior[:-1]] + [' & '.join(prior[-1]) + '\\\\\\bottomrule'])
