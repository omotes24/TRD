#!/usr/bin/env python3
# mk_fig_defect.py -- writes figs/fig_defect.tex (schematic, exact for a Gaussian): the transposed distribution and the equivariance defect of the ideal denoiser.
#   Plane of two pixels that the transposition swaps: T is the reflection in the diagonal (the mirror, T x = x).
#   Upright distribution: N(mu, S); noised: N(mu, S + s^2 I); ideal denoiser D(y) = y - s^2 (S + s^2 I)^{-1} (y - mu)  (Tweedie).  All arrows are computed, not drawn by eye.
#   LANG=ja writes the Japanese labels.     usage: python3 gen/mk_fig_defect.py [ja]
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), 'figs', 'fig_defect.tex'); JA = len(sys.argv) > 1 and sys.argv[1] == 'ja'
L = (lambda en, ja: ja) if JA else (lambda en, ja: en)
th = np.deg2rad(24.0); a, b, s = 6.0, 2.3, 4.8
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); S = R @ np.diag([a * a, b * b]) @ R.T; mu = np.array([25.0, 8.6]); T = np.array([[0.0, 1.0], [1.0, 0.0]])
D = lambda y: y - s * s * np.linalg.solve(S + s * s * np.eye(2), y - mu)
y = np.array([33.0, 21.0]); Ty = T @ y; Dy = D(y); DTy = D(Ty); TDTy = T @ DTy
xi = mu + R @ np.array([-2.6, 0.5]); Txi = T @ xi
# symmetric case (panel d): mean on the mirror, axes along and across the mirror
mus = np.array([12.5, 12.5]); Rs = np.array([[1, -1], [1, 1]]) / np.sqrt(2); Ss = Rs @ np.diag([a * a, b * b]) @ Rs.T; ys = np.array([29.0, 21.0]); Dys = ys - s * s * np.linalg.solve(Ss + s * s * np.eye(2), ys - mus)
assert np.allclose(T @ (T @ ys - s * s * np.linalg.solve(Ss + s * s * np.eye(2), T @ ys - mus)), Dys)          # symmetric distribution: T D(T y) = D(y)
p = lambda v: f'({v[0]:.2f},{v[1]:.2f})'
def ell(c, ang, col, dash, lw=0.45, op=1.0):
    return ''.join(f'\\draw[{col}, {dash} line width={lw}pt, opacity={op}, rotate around={{{ang:.1f}:{p(c)}}}] {p(c)} ellipse ({k * a:.2f} and {k * b:.2f});\n' for k in (0.55, 1.05, 1.55))
ang = np.rad2deg(th); angT = 90 - ang; AX = 36.0
def base(sym=False, light=False):
    t = f'\\draw[black!45, densely dashed, line width=0.4pt] (0.8,0.8) -- ({AX - 0.8},{AX - 0.8});\n'; lw, op = (0.4, 0.55) if light else (0.45, 1.0)
    if sym: return t + ell(mus, 45, 'navyc', '')
    return t + ell(mu, ang, 'navyc', '', lw, op) + ell(T @ mu, angT, 'redc', 'densely dashed,', lw, op)
def axes():
    return (f'\\draw[black!55, line width=0.3pt, ->, >={{Stealth[length=1.1mm, width=0.9mm]}}] (0,0) -- ({AX + 0.5},0); \\draw[black!55, line width=0.3pt, ->, >={{Stealth[length=1.1mm, width=0.9mm]}}] (0,0) -- (0,{AX + 0.5});\n'
            + f'\\node[anchor=north, inner sep=1.2pt, text=black!70] at ({AX / 2},-0.4) {{{L("value of pixel $(i,j)$", "画素 $(i,j)$ の値")}}}; '
            + f'\\node[anchor=south, inner sep=1.2pt, rotate=90, text=black!70] at (-0.4,{AX / 2}) {{{L("value of pixel $(j,i)$", "画素 $(j,i)$ の値")}}};\n')
def lab(pos, txt, anchor='center', col='black'):
    return f'\\node[anchor={anchor}, inner sep=0.9pt, fill=white, fill opacity=0.88, text opacity=1, rounded corners=0.4pt, text={col}] at {p(pos)} {{{txt}}};\n'
ttl = lambda k, en, ja: f'\\node[anchor=south west, font=\\scriptsize, inner sep=0pt] at (-3.2,{AX + 1.8}) {{\\textbf{{({k})}}\\ {L(en, ja)}}};\n'
circ = lambda k: f'\\textcircled{{\\raisebox{{-0.5pt}}{{{k}}}}}'
n = np.array([1, 1]) / np.sqrt(2); e = np.array([-1, 1]) / np.sqrt(2); W = 42.4
o = []
o.append('% fig_defect.tex -- written by gen/mk_fig_defect.py (schematic; the arrows are the exact pulls of the ideal denoiser of a Gaussian distribution).  Do not edit by hand.\n')
o.append('\\begin{tikzpicture}[x=1mm, y=1mm, font=\\figlab, line cap=round, line join=round, >={Stealth[length=1.6mm, width=1.3mm]}]\n')
# ------------------------------------------------------------------ (a) the two distributions
o.append('\\begin{scope}[shift={(0,0)}]\n' + axes() + base())
o.append(ttl('a', 'ID and transposed distributions', '分布と, それを転置した分布'))
o.append(f'\\draw[black!60, line width=0.35pt] {p(xi)} -- {p(Txi)};\n')
mid = (xi + Txi) / 2; q = 1.1
o.append(f'\\draw[black!60, line width=0.3pt] {p(mid + q * n)} -- {p(mid + q * n + q * e)} -- {p(mid + q * e)};\n')        # right angle at the mirror
o.append(f'\\fill[navyc] {p(xi)} circle (0.7); \\draw[redc, fill=white, line width=0.6pt] ({Txi[0] - 0.75:.2f},{Txi[1] - 0.75:.2f}) rectangle ({Txi[0] + 0.75:.2f},{Txi[1] + 0.75:.2f});\n')
o.append(lab(xi + np.array([1.2, -1.4]), '$x_i$', 'north west', 'navyc') + lab(Txi + np.array([-1.3, 1.2]), '$\\Tm x_i$', 'south east', 'redc'))
o.append(lab(np.array([mu[0] + 1.0, 1.6]), L('ID distribution: density $p(x)$', '分布内の分布: 密度 $p(x)$'), 'center', 'navyc'))
o.append(lab(np.array([10.5, AX - 0.6]), L('transposed distribution: $p(\\Tm x)$', '転置した分布: $p(\\Tm x)$'), 'center', 'redc'))
o.append(f'\\node[anchor=south, inner sep=1.0pt, rotate=45, text=black!70] at (27.6,28.4) {{{L("mirror: $\\Tm x=x$", "鏡: $\\Tm x=x$")}}};\n')
o.append('\\end{scope}\n')
# ------------------------------------------------------------------ (b) how T D(T y) is obtained
o.append(f'\\begin{{scope}}[shift={{({W},0)}}]\n' + axes() + base(light=True))
o.append(ttl('b', 'How $\\Tm D(\\Tm y)$ is obtained', '$\\Tm D(\\Tm y)$ の作り方'))
o.append(f'\\draw[->, black!65, densely dotted, line width=0.55pt] {p(y)} -- {p(Ty)}; \\draw[->, navyc, line width=0.8pt] {p(Ty)} -- {p(DTy)}; \\draw[->, black!65, densely dotted, line width=0.55pt] {p(DTy)} -- {p(TDTy)};\n')
o.append(f'\\draw[->, redc, line width=0.8pt] {p(y)} -- {p(TDTy)};\n')
o.append(f'\\fill[black] {p(y)} circle (0.6); \\draw[black, fill=white, line width=0.5pt] {p(Ty)} circle (0.6);\n')
o.append(lab(y + np.array([1.0, 0.2]), '$y$', 'west') + lab(Ty + np.array([0.0, 1.0]), '$\\Tm y$', 'south'))
o.append(lab((y + Ty) / 2 + 1.5 * n, circ(1)) + lab(Ty + 0.28 * (DTy - Ty) + np.array([2.0, 0.3]), circ(2), 'center', 'navyc') + lab(DTy + 0.72 * (TDTy - DTy) + np.array([-1.3, -1.5]), circ(3)))
o.append(lab(DTy + np.array([-0.9, -0.6]), '$D(\\Tm y)$', 'north east', 'navyc') + lab(TDTy + np.array([0.0, -1.1]), '$\\Tm D(\\Tm y)$', 'north', 'redc'))
o.append('\\end{scope}\n')
# ------------------------------------------------------------------ (c) the defect
o.append(f'\\begin{{scope}}[shift={{({2 * W},0)}}]\n' + axes() + base(light=True))
o.append(ttl('c', 'Transposition broken: defect $\\Delta(y)$', '転置が破れている: ずれ $\\Delta(y)$'))
o.append(f'\\draw[->, navyc, line width=0.8pt] {p(y)} -- {p(Dy)}; \\draw[->, redc, line width=0.8pt] {p(y)} -- {p(TDTy)}; \\draw[->, black, line width=1.0pt] {p(Dy)} -- {p(TDTy)}; \\fill[black] {p(y)} circle (0.6);\n')
o.append(lab(y + np.array([1.0, 0.2]), '$y$', 'west') + lab(Dy + np.array([0.9, -0.5]), '$D(y)$', 'north west', 'navyc') + lab(TDTy + np.array([0.0, 1.1]), '$\\Tm D(\\Tm y)$', 'south', 'redc'))
o.append(lab((Dy + TDTy) / 2 + np.array([-1.0, -1.0]), '$\\Delta(y)$', 'north east'))
o.append('\\end{scope}\n')
# ------------------------------------------------------------------ (d) symmetric distribution
o.append(f'\\begin{{scope}}[shift={{({3 * W},0)}}]\n' + axes() + base(True))
o.append(ttl('d', 'Transposition kept: no defect', '転置が保たれている: ずれなし'))
o.append(f'\\draw[->, navyc, line width=0.8pt] {p(ys)} -- {p(Dys)}; \\draw[->, redc, dash pattern=on 1.2mm off 1.2mm, line width=0.8pt] {p(ys)} -- {p(Dys)}; \\fill[black] {p(ys)} circle (0.6);\n')
o.append(lab(ys + np.array([1.0, 0.2]), '$y$', 'west'))
o.append(f'\\node[anchor=north west, inner sep=1pt, align=left] at (15.0,9.6) {{$p(\\Tm x)=p(x)$\\\\[1pt]$D(y)=\\Tm D(\\Tm y)$}};\n')
o.append('\\end{scope}\n')
o.append('\\end{tikzpicture}\n')
open(OUT, 'w').write(''.join(o)); print('wrote', OUT, '| y', y, 'D(y)', Dy.round(2), 'T D(T y)', TDTy.round(2), '| defect', (TDTy - Dy).round(2))
