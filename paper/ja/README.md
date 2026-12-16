# TRD — 日本語版(LaTeX ソース)

[`../TRD_JA_1216.pdf`](../TRD_JA_1216.pdf) のソースです。英語版「TRD: Transposition-Relative Distance for Out-of-Distribution Detection with Diffusion Models」([`../en`](../en))の和訳で、式、表の数値、図のデータ、参考文献は英語版と同じです(全42ページ:本文、参考文献、付録 A–L)。題名とその脚注、ページ上部の短い題名、Impact Statement と AI Disclosure Statement の見出し、参考文献は英語のままです。

ビルド:`./build.sh`(upLaTeX、bibtex、upLaTeX を2回、dvipdfmx。和文フォントは原ノ味を埋め込みます)。`latexmk main.tex` でも通ります(設定は `latexmkrc`)。このフォルダの style ファイルは公式のもので、変更していません。

| ファイル | 内容 |
|---|---|
| `main.tex` | プリアンブル、題名、下のファイルの読み込み。図表・定義・定理・相互参照の名前を和文にする定義。版の日付もここで決めます |
| `body_1.tex` – `body_4.tex` | 概要、1–8節、Impact Statement、AI Disclosure Statement |
| `app_A.tex` – `app_L.tex` | 付録 A–L |
| `refs.bib` | 参考文献(英語版と同一) |
| `figpreamble.tex` | 図と表が使うパッケージ、色、マクロ。手法名は `\method` |
| `numbers.tex`, `numbers_rv.tex` | 本文中の数値のマクロ(英語版と同一。手で書き換えません) |
| `tab_*.tex`, `supp_*.tex` | 表の中身。英語版の表の数値をそのまま写し、行見出しだけを和文にしたものです |
| `supp_rv_*.tex` | 6.6節と付録 L の表の中身。`gen/mk_rv.py ja` が `data/rv/` の結果ファイル(`../../code/results/rv` と同じもの)から書きます |
| `figs/*.tex`, `figs/pdf/*.pdf`, `figs/pdf/bb.tex`, `figs/*.xbb` | 図の TikZ/pgfplots ソース(和文ラベル。座標とデータは英語版と同じ)、組版済みの PDF、その大きさ。`gen/mkfigs_ja.py` が組みます。`fig_defect.tex` は `gen/mk_fig_defect.py ja` が書きます |
| `build.sh`, `latexmkrc` | ビルドのスクリプトと、latexmk の設定 |

生成したファイルを書き直すには:`python3 gen/mk_rv.py ja`(NumPy が必要)、`python3 gen/mk_fig_defect.py ja`、`python3 gen/mkfigs_ja.py`。

`numbers.tex` のマクロ名、いくつかのラベル、結果ファイルのキーは、実験したときの名前のままです(たとえば TRD は `Burst`、基準距離を除いたスコアは `NoUnit`)。論文の名前との対応は [`../../code/README.md`](../../code/README.md) にあります。
