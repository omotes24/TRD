#!/bin/bash
# build.sh -- typeset main.tex (upLaTeX, bibtex, upLaTeX twice, dvipdfmx) and report errors, warnings and pages
cd "$(dirname "$0")"
run() { uplatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 || { echo "BUILD FAILED"; grep -n "^!" -A6 main.log | head -40; exit 1; }; }
run; bibtex main > build_bib.log 2>&1 || { echo "BIBTEX FAILED"; tail -20 build_bib.log; exit 1; }; run; run
dvipdfmx -q -f uptex-haranoaji.map -o main.pdf main.dvi || { echo "DVIPDFMX FAILED"; exit 1; }
echo "errors: $(grep -c '^!' main.log)  undefined: $(grep -c 'LaTeX Warning: Reference\|LaTeX Warning: Citation' main.log)  overfull: $(grep -c 'Overfull \\hbox' main.log)  pages: $(pdfinfo main.pdf | awk '/Pages/{print $2}')"
