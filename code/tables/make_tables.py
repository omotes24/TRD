# make_tables.py -- writes every number, table body and data figure of the paper from results/.
#   python tables/make_tables.py                      output: runs/tables (or --out DIR)
#   python tables/make_tables.py --compare DIR        ... and compares it with the LaTeX sources of the paper in DIR
#   python tables/make_tables.py --show               ... and prints Tables 1 to 3 as text
# Needs numpy, scipy, and contourpy, no GPU and no image data; a few seconds.
#
#   numbers*.tex   macros: every number that the text quotes
#   tab_*.tex      table bodies of the main text (tab_ref = Table 1, tab_space = Table 2, tab_det = Table 3) and the longer tables they are taken from
#   supp_*.tex     table bodies of the appendices
#   figs/fig_*.tex pgfplots sources of the figures that show data.  The schematics (fig_desc, fig_method, fig_score, fig_sym) are drawn by hand and not written here.
import argparse, difflib, glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['main_results', 'other_denoisers', 'addenda', 'spaces_and_forms', 'outputs_and_orientation', 'reference', 'interventions', 'main_text_tables', 'two_pixel_figure', 'main_text_figures']


def lines(path):
    """the lines of a LaTeX file without comments and empty lines; the macros of a numbers file in alphabetical order"""
    L = [l.rstrip() for l in open(path, encoding='utf-8') if l.strip() and not l.lstrip().startswith('%')]
    return sorted(L) if os.path.basename(path).startswith('numbers') else L


def compare(out, ref):
    same, other = 0, []
    for p in sorted(glob.glob(f'{out}/*.tex') + glob.glob(f'{out}/figs/*.tex')):
        n = os.path.relpath(p, out); q = os.path.join(ref, n)
        if not os.path.exists(q): other.append(f'{n}: not in {ref}'); continue
        a, b = lines(q), lines(p)
        if a == b: same += 1
        else: other.append(f'{n}: ' + '; '.join(l[:150] for l in difflib.unified_diff(a, b, lineterm='', n=0) if l[0] in '+-' and l[:3] not in ('+++', '---'))[:600])
    print(f'{same} files identical to {ref}, {len(other)} not'); [print('  ' + o) for o in other]


def show(out):
    M = {m.group(1): m.group(2) for p in glob.glob(f'{out}/numbers*.tex') for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', open(p).read(), re.M)}
    for name, title in (('tab_ref', 'Table 1: which symmetry gives the reference distance'), ('tab_space', 'Table 2: the same ratio in data space and in representation space'), ('tab_det', 'Table 3: comparison with prior detectors')):
        print('\n' + title + '\n  ' + {'tab_ref': 'reference | discriminability | val1 | val2 | test', 'tab_space': 'space | val1: none | transposition | val2: none | transposition | left-right flip', 'tab_det': 'detector | AUROC | FPR95 | network evaluations'}[name])
        for l in lines(f'{out}/{name}.tex'):
            for _ in range(2): l = re.sub(r'\\([A-Za-z]+)(?:\{\})?', lambda m: M.get(m.group(1), m.group(0)), l)
            l = l.replace('\\method{}', 'TRD').replace('\\method', 'TRD'); l = re.sub(r'\\(?:midrule|bottomrule|quad|noalign|addlinespace(?:\[[^\]]*\])?|cmidrule(?:\([^)]*\))?\{[^}]*\})', '', l)
            for _ in range(3): l = re.sub(r'\\(?:textbf|textit|emph|underline)\{([^{}]*)\}', r'\1', l); l = re.sub(r'\\multi(?:column|row)\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}\{([^{}]*)\}', r'\1', l)
            l = l.replace('^{\\circ}', ' deg').replace('$\\phi(x)=x$', 'phi(x) = x'); l = re.sub(r'\$\^\{\\[a-z]+\}\$|[$]|\\\\(?:\[[^\]]*\])?', '', l).replace('--', '-').replace('\\,', ' ')
            if l.strip(): print('  ' + ' | '.join(c.strip() for c in l.split('&')))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--out', default=os.path.join(os.path.dirname(HERE), 'runs', 'tables')); a.add_argument('--compare'); a.add_argument('--show', action='store_true'); a = a.parse_args(); out = os.path.abspath(a.out)
    for s in ORDER:
        r = subprocess.run([sys.executable, os.path.join(HERE, s + '.py')], env=dict(os.environ, TRD_TABLES=out), capture_output=True, text=True)
        if r.returncode: print(r.stderr); sys.exit(f'{s}.py failed')
        print(f'{s}.py done', flush=True)
    print(len(glob.glob(f'{out}/*.tex')) + len(glob.glob(f'{out}/figs/*.tex')), 'files in', out)
    if a.compare: compare(out, a.compare)
    if a.show: show(out)
