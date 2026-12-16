#!/usr/bin/env python3
# mkfigs_ja.py -- typeset every figure with Japanese labels alone (upLaTeX + dvipdfmx, Times and Harano Aji as in the paper) -> figs/pdf/<name>.pdf;
#   figs/pdf/bb.tex holds the page sizes, and figs/o0.xbb, figs/o5.xbb the sizes of the two bitmaps, so that no bounding-box program has to run.
#   The sources figs/<name>.tex carry the Japanese labels (same coordinates and data as the English sources); fig_defect.tex is written by gen/mk_fig_defect.py ja.
#   usage: python3 gen/mkfigs_ja.py [name ...]
import os, re, subprocess, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE); TMP = os.path.join(HERE, '_figbuild'); PDF = os.path.join(OUT, 'figs', 'pdf')
FIGS = {'fig_teaser': 'pic', 'fig_method': 'pic', 'fig_defect': 'pic', 'fig_desc': 'pic', 'fig_sym': 'pic', 'fig_score': 'pic', 'fig_rot': 'pic', 'fig_blk': 'par', 'fig_amp256': 'par', 'fig_prof5': 'par'}
names = sys.argv[1:] or list(FIGS); assert all(n in FIGS for n in names), names
os.makedirs(TMP, exist_ok=True); os.makedirs(PDF, exist_ok=True)
DRIVER = r'''\documentclass[10pt,dvipdfmx]{article}
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\input{figpreamble}
\begin{document}
\pagestyle{empty}
\setbox0%(body)s
\paperwidth=\wd0 \paperheight=\dimexpr\ht0+\dp0\relax
\hoffset=-1in \voffset=-1in
\shipout\vbox{\special{papersize=\the\paperwidth,\the\paperheight}\hbox{\box0}}
\end{document}
'''
BODY = {'pic': r'\hbox{\ignorespaces\input{figs/%s}\unskip}', 'par': r'\vbox{\hsize=6.9in\parindent=0pt\centering\input{figs/%s}\par}'}
def run(cmd):
    r = subprocess.run(cmd, cwd=OUT, capture_output=True, text=True, errors='replace')
    if r.returncode != 0: sys.exit('FAILED: ' + ' '.join(cmd) + '\n' + (r.stdout + r.stderr)[-2500:])
for n in names:
    open(os.path.join(TMP, n + '.tex'), 'w', encoding='utf-8').write(DRIVER % {'body': BODY[FIGS[n]] % n})
    for _ in range(2): run(['uplatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', f'-output-directory={TMP}', os.path.join(TMP, n + '.tex')])     # twice: the legends of the plots are read from the aux file
    log = open(os.path.join(TMP, n + '.log'), encoding='utf-8', errors='replace').read(); assert 'Output written on' in log and '(1 page' in log, n
    assert 'LaTeX Warning: Reference' not in log, n
    run(['dvipdfmx', '-q', '-f', 'uptex-haranoaji.map', '-o', os.path.join(PDF, n + '.pdf'), os.path.join(TMP, n + '.dvi')])
bb = ['% written by gen/mkfigs_ja.py: the size of every figs/pdf/<name>.pdf in big points (so that no bounding-box program has to run)']
for n in FIGS:
    f = os.path.join(PDF, n + '.pdf'); info = subprocess.run(['pdfinfo', f], capture_output=True, text=True).stdout; m = re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts', info); assert m and re.search(r'Pages:\s+1\b', info), n
    bb.append(f'\\expandafter\\def\\csname figbb@{n}\\endcsname{{0 0 {m.group(1)} {m.group(2)}}}'); print(f'{n:12s} {float(m.group(1)) / 72 * 25.4:6.1f} x {float(m.group(2)) / 72 * 25.4:5.1f} mm')
open(os.path.join(PDF, 'bb.tex'), 'w', encoding='utf-8').write('\n'.join(bb) + '\n'); shutil.rmtree(TMP)
