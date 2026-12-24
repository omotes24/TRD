# main_text_figures.py -- the plotted values of Figures 1 and 4 and of two figures of Appendix O (pgfplots sources figs/fig_*.tex; the pictures that Figure 1 and the
#   first figure of Appendix O include are not part of the repository), and the numbers of the text that come from them (numbers_nw.tex).
#   Input: results/reference, results/main, and the table of all pairs on the test split.
import os, sys, json
import numpy as np
from paths import out, result
TAGS = ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; NAME = {'edmc10': 'CIFAR-10', 'l6svhn': 'SVHN', 'dpceleba': 'CelebA', 'in64': 'ImageNet-64', 'fmnist': 'FashionMNIST'}
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
Z = np.load(result('reference', 'score_parts.npz')); X = np.load(result('reference', 'per_image.npz')); NM = {t: [] for t in TAGS}
for k in Z.files:
    p = k.split('|')
    if len(p) == 3 and p[1] not in NM[p[0]]: NM[p[0]].append(p[1])
nat = {t: [n for n in NM[t] if n.startswith('fresh-') and n != 'fresh-' + IDN[t] and '__' not in n and 'synth' not in n] for t in TAGS}; assert [len(nat[t]) for t in TAGS] == [9, 9, 9, 7, 4]
rel = lambda t, n: np.exp(-(Z[f'{t}|{n}|A_f'] + Z[f'{t}|{n}|U_f']))                          # the average relative distance of the descriptor f_1
T = dict(np.load(result('reference', 'transformed_id.npz')))
med = lambda v: float(np.median(v)); pt = lambda L: ' '.join('(%.3f,%.3f)' % q for q in L); W = lambda f, s: open(out(*f.split('/')), 'w', encoding='utf-8').write(s)
FF = r'\fontsize{7.4}{9}\selectfont\bfseries'; N = {}
def fill(s, sub):
    for k, v in sub.items(): s = s.replace(f'@{k}@', v)
    assert '@' not in s.replace('@{', ''), [l for l in s.split('\n') if '@' in l][:3]; return s
# ------------------------------------------------------------------ Figure 1
t = 'edmc10'; w = 0.05; ED = np.arange(0.0, 1.6001, w); vid = rel(t, 'fresh-' + IDN[t]); vtr = T[f'{t}|transp|f']; vod = np.concatenate([rel(t, n) for n in nat[t]])
def steps(v): h, _ = np.histogram(v, ED); h = 100 * h / len(v); return ' '.join(f'({ED[i]:.2f},{h[i]:.2f})' for i in range(len(h))) + f' ({ED[-1]:.2f},{h[-1]:.2f})'
for lab, v in (('ID', vid), ('transposed', vtr), ('OOD', vod)): print(lab, len(v), 'median %.2f' % np.median(v), 'outside the bins %.2f%%' % (100 * np.mean((v < ED[0]) | (v >= ED[-1]))))
W('figs/fig_teaser.tex', fill(r'''% fig_teaser.tex -- Figure 1 (one column, 82 mm wide), written by tables/main_text_figures.py.
%   (a) a training image, mirrored (still a natural photo: the distribution keeps this symmetry) and transposed (no natural photo: the distribution breaks it)
%   (b) average relative distance exp(-B_1) of CIFAR-10 test images, of the same images transposed, and of nine natural OOD sets; below the axis: 0 is a training image, 1 its transposed copy
\begingroup
\tikzset{tz/.style={font=\figlab, line cap=round, line join=round}, lab/.style={font=\figlab, inner sep=1pt, align=center}, ttl/.style={font=@FF@, anchor=south west, inner sep=0pt},
  tr/.style={circle, fill=navyc, inner sep=0, minimum size=4.6pt}, cp/.style={rectangle, draw=redc, fill=white, line width=0.8pt, inner sep=0, minimum size=4.4pt}}%
\begin{tikzpicture}[tz, >={Stealth[length=1.5mm, width=1.2mm]}]
\useasboundingbox (0,-4.86) rectangle (8.2,2.76);
%% ---------------------------------------------------------------- (a)
\node[ttl] at (0,2.42) {@TA@};
\node[inner sep=0, draw=black!55, line width=0.5pt] (im1) at (1.20,1.50) {\includegraphics[width=1.3cm]{figs/o3.png}};
\node[inner sep=0, draw=navyc, line width=1pt] (im0) at (4.10,1.50) {\includegraphics[width=1.3cm]{figs/o0.png}};
\node[inner sep=0, draw=redc, line width=1pt] (im2) at (7.00,1.50) {\includegraphics[width=1.3cm]{figs/o5.png}};
\draw[->, black, line width=0.6pt] (im0.west) -- node[above, lab, inner sep=1.5pt] {@FLIP@} (im1.east);
\draw[->, black, line width=0.6pt] (im0.east) -- node[above, lab, inner sep=1.5pt] {@TRANS@} (im2.west);
\node[lab, anchor=north] at (1.20,0.76) {@KEEP@};
\node[lab, anchor=north, text=navyc] at (4.10,0.76) {@TRAIN@};
\node[lab, anchor=north] at (7.00,0.76) {@BREAK@};
%% ---------------------------------------------------------------- (b)
\node[ttl] at (0,-0.55) {@TB@};
\begin{axis}[at={(0.86cm,-3.13cm)}, anchor=south west, scale only axis, width=7.04cm, height=2.18cm, xmin=0, xmax=1.6, ymin=0, axis on top, axis x line*=bottom, axis y line*=left,
  tick label style={font=\figlab}, xlabel style={font=\figlab, inner sep=1pt}, ylabel style={font=\figlab, inner sep=1pt}, xlabel={@XL@}, ylabel={@YL@}, tick align=outside, major tick length=1.6pt,
  legend style={font=\figlab, draw=none, fill=none, at={(0.0,1.02)}, anchor=north west, inner sep=0pt, row sep=-1.5pt}, legend cell align=left, legend image post style={scale=0.6}]
\addplot[const plot, draw=navyc, fill=navyc!30, line width=0.7pt, area legend] coordinates {@ID@} \closedcycle;
\addplot[const plot, draw=redc, fill=redc, fill opacity=0.18, line width=0.7pt, area legend] coordinates {@OOD@} \closedcycle;
\addplot[const plot, draw=black, densely dashed, line width=0.8pt, line legend] coordinates {@TR@};
\legend{{@LID@}, {@LOOD@}, {@LTR@}}
\end{axis}
% the reference distance, on the scale of the axis above: 1 unit = 7.04 cm / 1.6 = 4.4 cm
\draw[<->, black, line width=0.7pt, shorten <=2.6pt, shorten >=2.6pt] (0.86,-4.02) -- node[below, lab, inner sep=2.4pt] {@REF@} (5.26,-4.02);
\draw[black!35, densely dotted, line width=0.6pt] (5.26,-3.13) -- (5.26,-4.02);
\node[tr] at (0.86,-4.02) {}; \node[cp] at (5.26,-4.02) {};
\node[lab, anchor=north west, text=navyc, align=left] at (0.48,-4.24) {@END0@};
\node[lab, anchor=north, text=redc] at (5.26,-4.24) {@END1@};
\end{tikzpicture}%
\endgroup
''', {'FF': FF, 'TA': '(a) A symmetry that natural photos keep, and one that they break', 'FLIP': 'flip left--right', 'TRANS': 'transpose',
      'KEEP': r'still a natural photo:\\symmetry kept', 'TRAIN': 'training image', 'BREAK': r'no longer a natural photo:\\symmetry broken',
      'TB': '(b) Relative distance of real images', 'XL': 'average relative distance', 'YL': r'images (\%)',
      'LID': 'CIFAR-10 (test)', 'LOOD': '9 other datasets', 'LTR': 'CIFAR-10, transposed',
      'REF': r'reference distance $\tau$', 'END0': r'training image\\(ID)', 'END1': r'its transposed copy\\(OOD example)', 'ID': steps(vid), 'OOD': steps(vod), 'TR': steps(vtr)}))
# ------------------------------------------------------------------ training images with short and long reference distances
Q = np.load(result('reference', 'examples.npz')); H = 8.62; hh = H * 128 / 1066
W('figs/fig_tau.tex', fill(r'''% fig_tau.tex (full width), written by tables/main_text_figures.py: training images with a short and with a long reference distance (descriptor f_1), drawn at random from the lowest and the highest
%   percent of each dataset (seed 0; ImageNet-64: draws that show people or a watermark are skipped).  Images: figs/tau_*.png, from reference/examples.npz
\begin{tikzpicture}[font=\figlab, lab/.style={font=\figlab, inner sep=0pt}]
\node[lab, anchor=south] at (@CA@,0.02) {\fontsize{7.4}{9}\selectfont\strut @SHORT@}; \node[lab, anchor=south] at (@CB@,0.02) {\fontsize{7.4}{9}\selectfont\strut @LONG@};
\node[lab, anchor=north west] at (0,0) {\includegraphics[width=@H@cm]{figs/tau_edmc10_short.png}}; \node[lab, anchor=north west] at (@XB@,0) {\includegraphics[width=@H@cm]{figs/tau_edmc10_long.png}};
\node[lab, anchor=north west] at (0,@Y2@) {\includegraphics[width=@H@cm]{figs/tau_in64_short.png}}; \node[lab, anchor=north west] at (@XB@,@Y2@) {\includegraphics[width=@H@cm]{figs/tau_in64_long.png}};
\node[lab, inner sep=1.2pt, rotate=90, anchor=south] at (-0.02,@YA@) {\fontsize{6}{7}\selectfont CIFAR-10}; \node[lab, inner sep=1.2pt, rotate=90, anchor=south] at (-0.02,@YB@) {\fontsize{6}{7}\selectfont ImageNet-64};
\end{tikzpicture}
''', {'H': f'{H:.2f}', 'XB': f'{H + 0.16:.2f}', 'Y2': f'{-hh - 0.16:.3f}', 'CA': f'{H / 2:.2f}', 'CB': f'{H * 1.5 + 0.16:.2f}', 'YA': f'{-hh / 2:.3f}', 'YB': f'{-1.5 * hh - 0.16:.3f}',
      'SHORT': 'short reference distance', 'LONG': 'long reference distance'}))
CL = json.load(open(result('reference', 'example_classes.json'))); order = sorted(CL, key=lambda c: CL[c]['median']); SH = order[:5]; assert set(SH) == {'frog', 'cat', 'dog', 'bird', 'airplane'}, SH   # CIFAR-10, all 50,000 training images: the five classes with the shortest reference distances
nlo, nhi = (sum(CL[c][k] for c in CL) for k in ('low', 'high')); assert nlo == nhi == 500; N['nwClsLow'] = f"{100 * sum(CL[c]['low'] for c in SH) / nlo:.0f}"; N['nwClsHigh'] = f"{100 * sum(CL[c]['high'] for c in order[5:]) / nhi:.0f}"; print('classes by reference distance', [(c, CL[c]['median']) for c in order])
N['nwTauCtenRatio'] = f"{Q['edmc10_q'][4] / Q['edmc10_q'][0]:.1f}"; N['nwTauInRatio'] = f"{Q['in64_q'][4] / Q['in64_q'][0]:.1f}"
# ------------------------------------------------------------------ test images: the natural pairs on which the distance alone stays below 95 % (supp_pairs_test.tex, the table of all 51 pairs)
import re
val = lambda c: float(re.sub(r'\\[a-z]+\{(firstblue|lossred)\}|\\textbf|[{}]|\$.*?\$', '', c).strip()); L = [[c.strip() for c in l.split('&')] for l in open(out('supp_pairs_test.tex'), encoding='utf-8') if '&' in l and not l.startswith('%')]; assert len(L) == 51
SYN = re.compile(r'flip|noise|Constant'); NAT = [(val(c[2]), val(c[3])) for c in L if not SYN.search(c[1])]; assert len(NAT) == 38, (len(NAT), [c[1] for c in L]); HARD = [q for q in NAT if q[1] < 95]
N.update({'nwHardN': str(len(HARD)), 'nwHardAll': str(len(NAT)), 'nwHardNo': f'{np.mean([q[1] for q in HARD]):.0f}', 'nwHardTr': f'{np.mean([q[0] for q in HARD]):.0f}'}); print('test images, distance alone below 95 %:', len(HARD), 'pairs, mean without reference %.2f, with %.2f' % (np.mean([q[1] for q in HARD]), np.mean([q[0] for q in HARD])))
# ------------------------------------------------------------------ Figure 4: the values
rows = TAGS[::-1]; yy = {t: i for i, t in enumerate(rows)}                                       # five rows, CIFAR-10 on top
A = dict(id=pt([(med(rel(t, 'fresh-' + IDN[t])), yy[t]) for t in TAGS]), tr=pt([(med(T[f'{t}|transp|f']), yy[t]) for t in TAGS]), ood=pt([(med(rel(t, n)), yy[t]) for t in TAGS for n in nat[t]]))
own = {t: [med(X[f'{t}|{n}|own_f']) / med(X[f'{t}|fresh-{IDN[t]}|own_f']) for n in nat[t]] for t in TAGS}; ownz = {t: [med(X[f'{t}|{n}|own_z']) / med(X[f'{t}|fresh-{IDN[t]}|own_z']) for n in nat[t]] for t in TAGS}
near = {d: {t: [float(np.exp(med(Z[f'{t}|{n}|U_{d}']) - med(Z[f'{t}|fresh-{IDN[t]}|U_{d}']))) for n in nat[t]] for t in TAGS} for d in 'fz'}   # weighted geometric mean of the reference distances that enter the score
for d, k in (('f', 'F'), ('z', 'Z')):
    q = [v for t in TAGS for v in near[d][t]]; assert len(q) == 38 and max(q) < 1; print('reference distances near the input, OOD / ID medians, f' + ('1' if d == 'f' else '2') + ': %.2f-%.2f' % (min(q), max(q))); N[f'nwNear{k}Lo'] = f'{min(q):.2f}'; N[f'nwNear{k}Hi'] = f'{max(q):.2f}'
O_ = [v for t in TAGS for v in own[t]]; Oz = [v for t in TAGS for v in ownz[t]]; assert len(O_) == 38; print('own movement, OOD / ID medians: f1 %.2f-%.2f (below 1: %d), f2 %.2f-%.2f (below 1: %d)' % (min(O_), max(O_), sum(v < 1 for v in O_), min(Oz), max(Oz), sum(v < 1 for v in Oz)))
N.update({'nwOwnFLo': f'{min(O_):.2f}', 'nwOwnFHi': f'{max(O_):.2f}', 'nwOwnZLo': f'{min(Oz):.2f}', 'nwOwnZHi': f'{max(Oz):.2f}', 'nwOwnN': str(sum(v < 1 for v in O_)), 'nwOwnZN': str(sum(v < 1 for v in Oz))})
mv = json.load(open(result('main', 'mv2.json'))); REF = {t: json.load(open(result('reference', f'maps_{t}.json')))['res'] for t in TAGS}; disc = {g: float(np.mean([mv['res'][t]['ori']['auroc'][i] for t in TAGS])) for i, g in enumerate(mv['ori'])}
au = lambda g, v: float(np.mean([REF[t][g][v] for t in TAGS])); SW = ['rot90', 'rot270', 'transp', 'atransp']; PTS = {v: {g: (disc[g], au('st_' + g, v)) for g in mv['ori']} for v in ('val1', 'val2')}; base = {v: au('none', v) for v in ('val1', 'val2')}
print('discriminability', {g: round(x, 1) for g, x in disc.items()}, 'no reference', {k: round(v, 2) for k, v in base.items()}); print({v: {g: round(q[1], 2) for g, q in PTS[v].items()} for v in PTS})
N.update({'nwDiscFlip': f"{disc['hflip']:.0f}", 'nwDiscHalfLo': f"{min(disc['rot180'], disc['vflip']):.0f}", 'nwDiscHalfHi': f"{max(disc['rot180'], disc['vflip']):.0f}", 'nwDiscSwapLo': f'{min(disc[g] for g in SW):.0f}', 'nwDiscSwapHi': f'{max(disc[g] for g in SW):.0f}',
          'nwAuNoOne': f"{base['val1']:.1f}", 'nwAuNoTwo': f"{base['val2']:.1f}", 'nwAuFlipOne': f"{PTS['val1']['hflip'][1]:.1f}", 'nwAuFlipTwo': f"{PTS['val2']['hflip'][1]:.1f}", 'nwAuTrOne': f"{PTS['val1']['transp'][1]:.1f}", 'nwAuTrTwo': f"{PTS['val2']['transp'][1]:.1f}"})
# single images of the ImageNet-64 model (descriptor f_1, val2): distance and reference distance, each averaged with the weights of the score
def auroc(a, b): x = np.concatenate([a, b]); u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); rk = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; return 100 * (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
t = 'in64'; i = 'fresh-' + IDN[t]; dist = lambda n: np.exp(-Z[f'{t}|{n}|A_f']); refd = lambda n: np.exp(Z[f'{t}|{n}|U_f'])                   # the weighted geometric means of the distances and of the reference distances in the score B_1
ri, ui, ro, uo = dist(i), refd(i), np.concatenate([dist(n) for n in nat[t]]), np.concatenate([refd(n) for n in nat[t]]); hi, sl = float(np.quantile(ri, 0.95)), float(np.quantile(ri / ui, 0.95)); acc = 100 * np.mean(ro <= hi), 100 * np.mean(ro / uo <= sl)
aN, aT = np.mean([auroc(-ri, -dist(n)) for n in nat[t]]), np.mean([auroc(-ri / ui, -dist(n) / refd(n)) for n in nat[t]]); G = np.random.default_rng(0); q, k = G.permutation(len(ri))[:300], G.permutation(len(ro))[:300]
print('ImageNet-64, f1: OOD images accepted at 95%% ID, distance alone %.1f, relative distance %.1f; AUROC %.1f, %.1f; medians r ID %.2f OOD %.2f, reference distance ID %.2f OOD %.2f; largest values drawn %.2f %.2f' % (*acc, aN, aT, med(ri), med(ro), med(ui), med(uo), max(ui[q].max(), uo[k].max()), max(ri[q].max(), ro[k].max())))
N.update({'nwPlAccNo': f'{acc[0]:.0f}', 'nwPlAccTr': f'{acc[1]:.0f}', 'nwPlAuNo': f'{aN:.1f}', 'nwPlAuTr': f'{aT:.1f}', 'nwPlDistId': f'{med(ri):.2f}', 'nwPlDistOod': f'{med(ro):.2f}', 'nwPlRulId': f'{med(ui):.2f}', 'nwPlRulOod': f'{med(uo):.2f}'})
# ------------------------------------------------------------------ Figure 4
AX = r"""height=46mm, clip mode=individual, tick label style={font=\figlab}, xlabel style={font=\figlab, align=center}, ylabel style={font=\figlab, align=center}, title style={font=@FF@, at={(0,1)}, anchor=south west, yshift=1mm, inner sep=0pt},
  legend style={font=\figlab, draw=none, fill=none, inner sep=0.5pt, row sep=-1pt}, legend cell align=left, tick align=outside, major tick length=1.6pt""".replace('@FF@', FF)
W('figs/fig_unit.tex', fill(r"""% fig_unit.tex -- Figure 4 (full width), written by tables/main_text_figures.py from reference/{figx2.npz, figx.npz, tid_*.npz}.  Development images (val2), bank of 5,000 train images, descriptor f_1.
%   (a) medians of the average relative distance exp(-B_1)
%   (b) median of each natural OOD set over the median of the ID test images: the input's own transposition distance, and the reference distances near the input (weighted geometric mean of the reference distances in the score)
%   (c) ImageNet-64 model, one point per image: 300 of the 1,000 ID test images and 300 of the 7,000 OOD images, drawn at random (seed 0); horizontal line: 95 % quantile of the ID distances; sloped line: 95 % quantile of the ID relative distances
\begin{tikzpicture}
\begin{axis}[name=A, scale only axis, width=43mm, @AX@, height=29mm, title={@TA@}, xmin=0, ytick={0,1,2,3,4}, yticklabels={@YT@}, ymin=-0.6, ymax=4.6, xlabel={@XA@}, legend style={at={(0.36,-0.35)}, anchor=north, legend columns=3, /tikz/every even column/.append style={column sep=1.2mm}}]
\draw[black!55, densely dotted, line width=0.6pt] (axis cs:1,-0.6) -- (axis cs:1,4.6);
\addplot[only marks, mark=*, mark size=1.9pt, navyc] coordinates {@AID@};
\addplot[only marks, mark=square, mark size=2.1pt, black, line width=0.7pt] coordinates {@ATR@};
\addplot[only marks, mark=*, mark size=1.3pt, redc, opacity=0.75] coordinates {@AOOD@};
\legend{@LA@}
\end{axis}
\begin{axis}[name=B, at={(A.south east)}, xshift=7mm, anchor=south west, scale only axis, width=43mm, @AX@, height=29mm, title={@TB@}, xmin=0, ytick={0,1,2,3,4}, yticklabels={}, ymin=-0.6, ymax=4.6, xlabel={@XB@}, legend style={at={(0.5,-0.35)}, anchor=north, legend columns=2, /tikz/every even column/.append style={column sep=1.2mm}}]
\draw[black!55, densely dotted, line width=0.6pt] (axis cs:1,-0.6) -- (axis cs:1,4.6);
\addplot[only marks, mark=*, mark size=1.3pt, redc, opacity=0.75] coordinates {@BOWN@};
\addplot[only marks, mark=triangle, mark size=1.7pt, black!75, line width=0.45pt] coordinates {@BNEAR@};
\legend{@LB@}
\end{axis}
\begin{axis}[name=C, at={(B.south east)}, xshift=15mm, anchor=south west, scale only axis, width=45mm, @AX@, height=29mm, title={@TC@}, xmin=0, xmax=0.6, ymin=0, ymax=0.8, xlabel={@XC@}, ylabel={@YC@}, legend style={at={(0.44,-0.35)}, anchor=north, legend columns=4, /tikz/every even column/.append style={column sep=0.9mm}}, legend image post style={scale=0.55}]
\addplot[only marks, mark=*, mark size=0.8pt, navyc, opacity=0.6] coordinates {@CID@};
\addplot[only marks, mark=triangle*, mark size=1.1pt, redc, opacity=0.6] coordinates {@COOD@};
\addplot[domain=0:0.6, samples=2, black, densely dotted, line width=0.9pt] {@HI@};
\addplot[domain=0:@XE@, samples=2, black, line width=0.9pt] {@SL@*x};
\legend{@LC@}
\end{axis}
\end{tikzpicture}
""", {'AX': AX, 'YT': ', '.join(NAME[t] for t in rows), 'TA': '(a) Relative distance', 'XA': 'average relative distance (medians)', 'LA': 'ID, {ID, transposed}, OOD',
      'TB': '(b) Distance moved when transposed', 'XB': 'ratio to ID images (medians)', 'LB': 'OOD: $\\tau(x)$, {OOD: nearby $\\tau(i)$}',
      'TC': '(c) Distance and reference (ImageNet-64)', 'XC': 'reference distance (weighted mean)', 'YC': 'distance (weighted mean)', 'LC': 'ID, OOD, {threshold on $r$}, {on $r/\\tau$}',
      'AID': A['id'], 'ATR': A['tr'], 'AOOD': A['ood'], 'BOWN': pt([(v, yy[t] + 0.16) for t in TAGS for v in own[t]]), 'BNEAR': pt([(v, yy[t] - 0.16) for t in TAGS for v in near['f'][t]]),
      'CID': pt(zip(ui[q], ri[q])), 'COOD': pt(zip(uo[k], ro[k])), 'HI': f'{hi:.4f}', 'SL': f'{sl:.4f}', 'XE': f'{min(0.6, 0.8 / sl):.4f}'}))
# ------------------------------------------------------------------ appendix
E = json.load(open(result('reference', 'per_pair.json')))['pairs']; BAD = {('edmc10', 'sel-aircraft_test'), ('edmc10', 'sel-pets_test'), ('edmc10', 'sel-stl10_test'), ('in64', 'sel-in64_aircraft_test'), ('in64', 'sel-in64_pets_test'), ('in64', 'sel-in64_stl10_test')}
D_ = json.load(open(result('main', 'testd_pairs.json'))); conf = [(D_[t][s_]['full'][1], D_[t][s_]['full'][0]) for t in TAGS for s_ in D_[t] if 'synth' not in s_ and '__' not in s_]; assert len(conf) == 38
AF = json.load(open(result('addenda', 'af.json'))); unus = [(v['auroc']['no unit'], v['auroc']['TRD']) for t in AF['pairs'] for v in AF['pairs'][t].values()]; assert len(unus) == 20
good = [(q['own'], q['ref_self']) for q in E if (q['tag'], q['set']) not in BAD]; bad = [(q['own'], q['ref_self']) for q in E if (q['tag'], q['set']) in BAD]; assert (len(good), len(bad)) == (81, 6)
W('figs/fig_mech.tex', fill(r"""% fig_mech.tex -- appendix, written by tables/main_text_figures.py from reference/per_pair.json, main/testd_pairs.json and addenda/af.json.
%   (a) one point per ID-OOD pair of val1 and val2 (87);  (b) AUROC per pair: confirmation images (38 natural pairs), unused datasets (20)
\begin{tikzpicture}
\begin{axis}[name=B, width=62mm, @AX@, title={@TB@}, xlabel={@XB@}, ylabel={@YB@}, legend style={at={(0.5,-0.27)}, anchor=north, legend columns=2, /tikz/every even column/.append style={column sep=1.5mm}}]
\draw[black!55, densely dotted, line width=0.6pt] (axis cs:0,\pgfkeysvalueof{/pgfplots/ymin}) -- (axis cs:0,\pgfkeysvalueof{/pgfplots/ymax});
\draw[black!55, densely dotted, line width=0.6pt] (axis cs:\pgfkeysvalueof{/pgfplots/xmin},0) -- (axis cs:\pgfkeysvalueof{/pgfplots/xmax},0);
\addplot[only marks, mark=*, mark size=1.2pt, navyc] coordinates {@GOOD@};
\addplot[only marks, mark=triangle*, mark size=2.0pt, redc] coordinates {@BAD@};
\legend{@LB@}
\end{axis}
\begin{axis}[name=C, at={(B.south east)}, xshift=20mm, anchor=south west, width=62mm, @AX@, title={@TC@}, xlabel={@XC@}, ylabel={@YC@}, legend style={at={(0.5,-0.27)}, anchor=north, legend columns=2, /tikz/every even column/.append style={column sep=1.5mm}}]
\addplot[domain=60:100, samples=2, black!55, densely dotted, line width=0.6pt, forget plot] {x};
\addplot[only marks, mark=*, mark size=1.3pt, navyc] coordinates {@CONF@};
\addplot[only marks, mark=o, mark size=1.5pt, redc, line width=0.6pt] coordinates {@UNUS@};
\legend{@LC@}
\end{axis}
\end{tikzpicture}
""", {'AX': AX, 'TB': "(a) The reference reads the input's orientation", 'XB': r"separation by the input's own $\tau(x)$", 'YB': r'separation by $s_\tau$', 'LB': 'ID--OOD pairs, pairs that lose over 1 point',
      'TC': '(b) AUROC (\\%) with and without the reference', 'XC': 'distance alone (no reference)', 'YC': r'\method', 'LC': 'confirmation images, unused datasets', 'GOOD': pt(good), 'BAD': pt(bad), 'CONF': pt(conf), 'UNUS': pt(unus)}))
W('numbers_nw.tex', '% written by tables/main_text_figures.py\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in N.items())); print(N)
