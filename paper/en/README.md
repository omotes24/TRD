# TRD — English paper (LaTeX sources)

Sources of [`../TRD_EN_1216.pdf`](../TRD_EN_1216.pdf), *TRD: Transposition-Relative Distance for Out-of-Distribution Detection with Diffusion Models* (42 pages: main text, references, Appendices A–L).

Build: `./build.sh` (pdflatex, bibtex, pdflatex twice; TeX Live with the standard packages, including `placeins`). The style files in this folder are the official ones, unmodified.

| File | Content |
|---|---|
| `main.tex` | preamble, title block, includes the files below; the date of the version is set here |
| `body.tex` | abstract, Sections 1–8, Impact Statement, AI Disclosure Statement |
| `appendix.tex` | Appendices A–L |
| `refs.bib` | the cited references |
| `figpreamble.tex` | packages, colors and macros of the figures and tables; `\method` is the name of the method |
| `numbers.tex`, `tab_*.tex`, `supp_*.tex` | every number of the text and every table body, written by scripts from the stored result files in [`../../code/results`](../../code/results). The first line of a table file names its result files, and [`../../code/README.md`](../../code/README.md) lists them for every table and figure. Do not edit by hand. |
| `numbers_rv.tex`, `supp_rv_*.tex` | numbers and table bodies of Section 6.6 and Appendix L, written by `gen/mk_rv.py` from `data/rv/` (the same files as `../../code/results/rv`) |
| `figs/*.tex`, `figs/pdf/*.pdf` | TikZ/pgfplots sources of the figures and their typeset PDFs, which `main.tex` includes. `gen/mkfigs.py` typesets them; `fig_defect.tex` is written by `gen/mk_fig_defect.py`, every arrow computed for a Gaussian distribution. |
| `build.sh` | builds `main.pdf` and reports errors, undefined references, overfull boxes, the number of pages, and where the main text ends (`gen/check_main_end.py`) |

To write the generated files again: `python3 gen/mk_rv.py en` (needs NumPy), `python3 gen/mk_fig_defect.py`, `python3 gen/mkfigs.py`.

The macros of `numbers.tex`, a few labels and the keys of the result files keep the names under which the experiments were run (for example `Burst` for TRD and `NoUnit` for the no-reference score). `../../code/README.md` gives the correspondence with the names of the paper.
