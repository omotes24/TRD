#!/usr/bin/env python3
# mkfigs.py -- typeset every figure of the paper alone (pdflatex, Times as in the style file of the paper) and write figs/pdf/<name>.pdf.
#   main.tex includes these PDF files; each page is exactly the box that the TikZ / pgfplots source produces.
#   fig_defect.tex is written by gen/mk_fig_defect.py (run it first when the figure changes).
#   usage: python3 gen/mkfigs.py [name ...]
import os, re, subprocess, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.dirname(HERE); TMP = os.path.join(HERE, '_figbuild'); PDF = os.path.join(OUT, 'figs', 'pdf')
# 'pic' = one picture at its own width; 'par' = a centered picture with its legend on the next line (set in a box of the text width, 6.75 in)
FIGS = {'fig_teaser': 'pic', 'fig_method': 'pic', 'fig_defect': 'pic', 'fig_desc': 'pic', 'fig_sym': 'pic', 'fig_score': 'pic', 'fig_rot': 'pic', 'fig_blk': 'par', 'fig_amp256': 'par', 'fig_prof5': 'par'}
names = sys.argv[1:] or list(FIGS); assert all(n in FIGS for n in names), names
os.makedirs(TMP, exist_ok=True); os.makedirs(PDF, exist_ok=True)
DRIVER = r'''\documentclass[10pt]{article}
\pdfinfoomitdate=1 \pdftrailerid{} \pdfsuppressptexinfo=-1
\usepackage{times}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\input{figpreamble}
\begin{document}
\pagestyle{empty}
\setbox0%(body)s
\pdfpagewidth=\wd0 \pdfpageheight=\dimexpr\ht0+\dp0\relax
\pdfhorigin=0pt \pdfvorigin=0pt
\shipout\vbox{\box0}
\end{document}
'''
BODY = {'pic': r'\hbox{\ignorespaces\input{figs/%s}\unskip}', 'par': r'\vbox{\hsize=6.9in\parindent=0pt\centering\input{figs/%s}\par}'}
for n in names:
    open(os.path.join(TMP, n + '.tex'), 'w').write(DRIVER % {'body': BODY[FIGS[n]] % n})
    for _ in range(2):          # twice: the legends of the plots are read from the aux file
        r = subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', f'-output-directory={TMP}', os.path.join(TMP, n + '.tex')], cwd=OUT, capture_output=True, text=True)
        if r.returncode != 0: sys.exit('FAILED: ' + n + '\n' + r.stdout[-2500:])
    log = open(os.path.join(TMP, n + '.log'), errors='replace').read(); assert 'Output written on' in log and '(1 page' in log, n
    assert 'LaTeX Warning: Reference' not in log and 'Missing character' not in log, n
    shutil.copy2(os.path.join(TMP, n + '.pdf'), os.path.join(PDF, n + '.pdf'))
    info = subprocess.run(['pdfinfo', os.path.join(PDF, n + '.pdf')], capture_output=True, text=True).stdout; m = re.search(r'Page size:\s+([\d.]+) x ([\d.]+) pts', info)
    print(f'{n:12s} {float(m.group(1)) / 72 * 25.4:6.1f} x {float(m.group(2)) / 72 * 25.4:5.1f} mm')
shutil.rmtree(TMP)
