# two_pixel_figure.py -- Figure 2: the symmetry of the data and the equivariance of the ideal denoiser, for images of only two pixels (figs/fig_pull.tex).
#   Plane of two pixels that the transposition swaps: T is the reflection in the diagonal.  The distributions are made up (mixtures of normal distributions); every
#   arrow is computed from them: D(y) = y + s^2 grad log p_s(y), p_s = the density of the data with noise of size s (Equation 1 of the paper).
#   No result file is read.  The script first checks Proposition 4.1 (ii) and (iii) numerically.
import os, sys
import numpy as np
import contourpy
from paths import out
OUT = out('figs', 'fig_pull.tex')
T = np.array([[0.0, 1.0], [1.0, 0.0]]); AX = 36.0; s = 4.2                                        # s: the size of the noise
def cov(l1, l2, deg):
    c, z = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg)); R = np.array([[c, -z], [z, c]]); return R @ np.diag([l1 * l1, l2 * l2]) @ R.T
class Mix:                                                                                        # a mixture of normal distributions: weights, means, covariances
    def __init__(self, parts): self.w = np.array([p[0] for p in parts], float); self.w /= self.w.sum(); self.m = np.array([p[1] for p in parts], float); self.S = np.array([p[2] for p in parts])
    def comp(self, X, s=0.0):                                                                     # the weighted densities of the components with noise s, and S_s^{-1}(x - m)
        X = np.atleast_2d(X); A = self.S + s * s * np.eye(2); d = X[:, None, :] - self.m[None]; u = np.einsum('kij,nkj->nki', np.linalg.inv(A), d)
        return self.w * np.exp(-0.5 * np.einsum('nki,nki->nk', d, u)) / (2 * np.pi * np.sqrt(np.linalg.det(A))), u
    def dens(self, X, s=0.0): return self.comp(X, s)[0].sum(1)
    def D(self, y, s=s):                                                                          # the ideal denoiser: y + s^2 grad log p_s(y)
        c, u = self.comp(y, s); g = -(c[:, :, None] * u).sum(1) / c.sum(1)[:, None]; return (np.atleast_2d(y) + s * s * g)[0]
# ---- the data that break the symmetry: an elongated part below the mirror (it holds x), an irregular part above it, cut by the frame
A = [(1.0, (19.6, 9.0), cov(3.6, 1.8, 47)), (0.35, (22.4, 12.2), cov(2.0, 1.5, 50))]
B = [(0.9, (3.0, 33.0), cov(2.6, 2.1, 0)), (0.8, (7.2, 31.4), cov(2.2, 1.5, -25)), (0.55, (10.6, 33.2), cov(1.7, 1.7, 0)), (0.5, (5.2, 28.4), cov(1.2, 1.7, 20)), (0.35, (13.6, 35.6), cov(2.2, 1.3, 30)), (0.3, (1.6, 29.6), cov(1.4, 1.6, 0))]
P = Mix(A + B)
# ---- the data that keep it: a shape that is its own mirror image
H = [(1.0, (20.5, 8.5), cov(3.2, 1.7, 20)), (0.8, (14.6, 9.4), cov(2.0, 1.8, 0)), (0.7, (24.8, 11.6), cov(1.8, 1.5, 60))]
K = Mix(H + [(w, tuple(np.array(m)[::-1]), T @ S @ T) for w, m, S in H] + [(0.9, (11.0, 11.0), cov(2.2, 2.2, 0))])
y = np.array([29.6, 19.4]); Ty = T @ y; Dy = P.D(y); DTy = P.D(Ty); TDTy = T @ DTy; TDy = T @ Dy
yk = np.array([31.0, 17.0]); Tyk = T @ yk; Dk = K.D(yk); DTk = K.D(Tyk)
# ---- checks: the arrows obey the paper
def lr(P, v): return np.log(P.dens(v, s)[0]) - np.log(P.dens(T @ v, s)[0])
h = 1e-4; grad = np.array([(lr(P, y + h * e) - lr(P, y - h * e)) / (2 * h) for e in np.eye(2)]); defect = Dy - TDTy
assert np.allclose(defect, s * s * grad, atol=1e-5), (defect, s * s * grad)                       # Proposition 4.1 (ii)
assert np.allclose(T @ DTk, Dk, atol=1e-9)                                                        # Proposition 4.1 (iii), the symmetric data
x = np.array([19.0, 8.4]); Tx = T @ x
print('y', y, 'D(y)', Dy.round(2), 'D(Ty)', DTy.round(2), 'T D(Ty)', TDTy.round(2), 'defect', defect.round(2), '| density at x, Tx, D(y), T D(Ty), relative to the maximum of p:', (P.dens(np.array([x, Tx, Dy, TDTy])) / P.dens(np.array([m for _, m, _ in A + B])).max()).round(4))
# ---- contours
g = np.linspace(0, AX, 241); GX, GY = np.meshgrid(g, g); G = np.stack([GX.ravel(), GY.ravel()], 1)
def paths(Z, lev, step=0.55, frame=True):
    if frame: Z = np.pad(Z, 1, constant_values=0.0); q = np.concatenate([[g[0] - 1e-3], g, [g[-1] + 1e-3]])
    else: q = g
    out = []
    for l in contourpy.contour_generator(q, q, Z).lines(lev):
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(l, axis=0).T))]); n = max(8, int(L[-1] / step))
        if L[-1] < 2.0: continue
        t = np.linspace(0, L[-1], n); out.append((np.stack([np.interp(t, L, l[:, 0]), np.interp(t, L, l[:, 1])], 1), np.allclose(l[0], l[-1])))
    return out
p2 = lambda v: f'({v[0]:.2f},{v[1]:.2f})'
def poly(l, closed): return ' -- '.join(p2(v) for v in (l[:-1] if closed else l)) + (' -- cycle' if closed else '')
def data(M, op=1.0):                                                                              # the data: filled, three levels
    Z = M.dens(G).reshape(GX.shape); mx = Z.max(); t = ''
    for lev, f in ((0.10, 13), (0.34, 26), (0.66, 42)):
        for l, c in paths(Z, lev * mx): t += f'\\fill[navyc!{int(f * op)}] {poly(l, True)};\n'
    for l, c in paths(Z, 0.10 * mx): t += f'\\draw[navyc, line width=0.45pt, opacity={0.8 * op:.2f}] {poly(l, True)};\n'
    return t
def noisy(M):                                                                                     # thin grey lines: the noisy data have the same density p_s along each of them
    Z = np.log(M.dens(G, s)).reshape(GX.shape); t = ''; top = Z.max()
    for d in (0.35, 1.2, 2.6, 4.4, 6.6, 9.2):
        for l, c in paths(Z, top - d, step=1.0, frame=False): t += f'\\draw[black!24, line width=0.25pt] {poly(l, c)};\n'
    return t
# ---- drawing
FF = r'\fontsize{7.2}{8.6}\selectfont\bfseries'; e = np.array([-1, 1]) / np.sqrt(2); n = np.array([1, 1]) / np.sqrt(2); U = 0.86; W = 43.3 / U          # U: millimetres per unit; W: distance between two panels
def lab(pos, txt, anchor='center', col='black', op=0.85): return f'\\node[anchor={anchor}, inner sep=0.7pt, fill=white, fill opacity={op}, text opacity=1, rounded corners=0.4pt, text={col}, align=center] at {p2(np.asarray(pos, float))} {{{txt}}};\n'
def arrow(a, b, st): return f'\\draw[->, {st}] {p2(a)} -- {p2(b)};\n'
def dot(v): return f'\\fill[black] {p2(v)} circle (0.72);\n'
def ring(v, col='black'): return f'\\draw[{col}, fill=white, line width=0.55pt] {p2(v)} circle (0.72);\n'
def frame(k, letter, ttl):
    return (f'\\begin{{scope}}[shift={{({k * W:.2f},0)}}]\n\\node[anchor=base west, font={FF}, inner sep=0pt] at (-3.0,{AX + 2.6}) {{({letter}) {ttl}}};\n\\begin{{scope}}\n\\clip (0,0) rectangle ({AX},{AX});\n')
def axes(k):
    t = '\\end{scope}\n' + f'\\draw[black!45, densely dashed, line width=0.45pt] (0,0) -- ({AX},{AX});\n'
    t += f'\\draw[black!55, line width=0.3pt, ->, >={{Stealth[length=1.1mm, width=0.9mm]}}] (0,0) -- ({AX + 0.6},0); \\draw[black!55, line width=0.3pt, ->, >={{Stealth[length=1.1mm, width=0.9mm]}}] (0,0) -- (0,{AX + 0.6});\n'
    return t + f'\\node[anchor=north, inner sep=1.0pt, text=black!70] at ({AX / 2},-0.2) {{{"pixel $(i,j)$"}}};' + ('' if k else f' \\node[anchor=south, inner sep=1.0pt, rotate=90, text=black!70] at (-0.2,{AX / 2}) {{{"pixel $(j,i)$"}}};') + '\n'
def square(m, q=1.0): return f'\\draw[black!60, line width=0.3pt] {p2(m + q * n)} -- {p2(m + q * n + q * e)} -- {p2(m + q * e)};\n'
NAVY, RED, GHOST = 'navyc, line width=0.95pt', 'redc, line width=0.95pt', 'black!60, densely dashed, line width=0.8pt'
o = '% fig_pull.tex -- Figure 2 (full width), written by tables/two_pixel_figure.py: made-up distributions, and the exact arrows of their ideal denoiser.  Do not edit by hand.\n'
o += '\\begin{tikzpicture}[x=' + str(U) + 'mm, y=' + str(U) + 'mm, font=\\figlab, line cap=round, line join=round, >={Stealth[length=1.6mm, width=1.3mm]}]\n'
# (a) the data
o += frame(0, 'a', 'Data: symmetry broken') + data(P) + axes(0)
o += f'\\draw[black!60, line width=0.35pt] {p2(x)} -- {p2(Tx)};\n' + square((x + Tx) / 2) + f'\\fill[navyc] {p2(x)} circle (0.8);\n\\draw[redc, fill=white, line width=0.6pt] ({Tx[0] - 0.85:.2f},{Tx[1] - 0.85:.2f}) rectangle ({Tx[0] + 0.85:.2f},{Tx[1] + 0.85:.2f});\n'
o += lab(x + [1.3, -0.6], '$x$', 'north west', 'navyc') + lab(Tx + [-1.3, 0.2], '$\\Tm x$', 'east', 'redc') + lab([12.6, 22.4], 'no data here', 'center', 'redc') + lab([29.4, 4.2], 'data', 'center', 'navyc') + lab([20.0, 33.0], 'data', 'center', 'navyc')
o += f'\\node[anchor=south, inner sep=1.0pt, rotate=45, text=black!70] at (29.0,29.6) {{{"mirror"}: $\\Tm x=x$}};\n\\end{{scope}}\n'
# (b) the denoiser at y and at T y
o += frame(1, 'b', 'Denoiser $\\boldsymbol{D}$: not equivariant') + data(P, 0.8) + noisy(P) + axes(1)
o += f'\\draw[black!65, densely dotted, line width=0.5pt] {p2(y)} -- {p2(Ty)};\n' + square((y + Ty) / 2)
o += arrow(Ty, TDy, GHOST) + arrow(Ty, DTy, NAVY) + arrow(y, Dy, NAVY) + dot(y) + ring(Ty)
o += lab(y + [1.0, 0.3], '$y$', 'west') + lab(Ty + [1.2, 0.3], '$\\Tm y$', 'west') + lab((y + Dy) / 2 + [1.2, -0.6], '$D(y)$', 'north west', 'navyc') + lab([18.9, 32.5], '$D(\\Tm y)$', 'south', 'navyc') + lab(TDy + [-0.4, -0.7], 'if equivariant', 'north', 'black!70')
o += '\\end{scope}\n'
# (c) transposed back: the defect
o += frame(2, 'c', 'Equivariance defect $\\boldsymbol{\\Delta(y)}$') + data(P, 0.8) + axes(2)
o += f'\\draw[black!65, densely dotted, line width=0.5pt] {p2(y)} -- {p2(Ty)};\n'
o += arrow(Ty, DTy, NAVY + ', opacity=0.55') + arrow(y, Dy, NAVY) + arrow(y, TDTy, RED) + f'\\draw[->, black, line width=1.0pt, shorten <=0.5mm, shorten >=0.5mm] {p2(TDTy)} -- {p2(Dy)};\n' + dot(y) + ring(Ty)
o += lab(y + [1.0, 0.3], '$y$', 'west') + lab(Ty + [1.2, 0.3], '$\\Tm y$', 'west') + lab([18.9, 32.5], '$D(\\Tm y)$', 'south', 'navyc') + lab((y + Dy) / 2 + [-0.9, 0.5], '$D(y)$', 'south east', 'navyc') + lab((y + TDTy) / 2 + [0.8, 1.0], '$\\Tm D(\\Tm y)$', 'west', 'redc')
o += lab((Dy + TDTy) / 2 + [0.4, -0.9], '$\\Delta(y)$', 'north') + lab(TDTy + [-1.6, -4.6], 'no data\\\\here', 'north', 'redc')
o += '\\end{scope}\n'
# (d) data that keep the symmetry
o += frame(3, 'd', 'Symmetry kept: $\\boldsymbol{D}$ equivariant') + data(K) + axes(3)
o += f'\\draw[black!65, densely dotted, line width=0.5pt] {p2(yk)} -- {p2(Tyk)};\n' + arrow(yk, Dk, NAVY) + arrow(Tyk, DTk, NAVY) + dot(yk) + ring(Tyk)
o += lab(yk + [0.6, 0.8], '$y$', 'south west') + lab(Tyk + [0.7, 0.8], '$\\Tm y$', 'south west') + lab((yk + Dk) / 2 + [1.0, -0.6], '$D(y)$', 'north west', 'navyc') + lab((Tyk + DTk) / 2 + [-0.7, 1.0], '$D(\\Tm y)$', 'south east', 'navyc') + lab([28.0, 3.4], '$\\Delta(y)=0$', 'center')
o += '\\end{scope}\n\\end{tikzpicture}\n'
open(OUT, 'w', encoding='utf-8').write(o); print('wrote', OUT, len(o))
