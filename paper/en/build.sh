#!/bin/bash
# build.sh -- typeset main.tex (pdflatex, bibtex, pdflatex twice) and report errors, warnings, pages and where the main text ends
cd "$(dirname "$0")"
run() { pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 || { echo "BUILD FAILED"; grep -n "^!" -A6 main.log | head -40; exit 1; }; }
run; bibtex main > build_bib.log 2>&1 || { echo "BIBTEX FAILED"; tail -20 build_bib.log; exit 1; }; run; run
echo "errors: $(grep -c '^!' main.log)  undefined: $(grep -c 'LaTeX Warning: Reference\|LaTeX Warning: Citation' main.log)  overfull: $(grep -c 'Overfull' main.log)  pages: $(pdfinfo main.pdf | awk '/Pages/{print $2}')"
python3 gen/check_main_end.py      # Sections 1-8 must end on page 8
