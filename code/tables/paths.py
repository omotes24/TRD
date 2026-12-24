# paths.py -- where the scripts of this directory read the stored results and write their output, and the notation of the paper.
#   The stored results keep the names of the experiments: f, z (descriptors f_1, f_2), U, X (blocks b_1, b_2), "unit" (reference distance).  revise() puts the
#   names of the paper into the table bodies.
import os, re, json
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RESULTS = os.path.join(REPO, 'results')
OUT = os.environ.get('TRD_TABLES', os.path.join(REPO, 'runs', 'tables')); STAGE = os.path.join(OUT, 'stage')
for d in (OUT, STAGE, os.path.join(OUT, 'figs')): os.makedirs(d, exist_ok=True)


def result(*p): return os.path.join(RESULTS, *p)
def load(*p): return json.load(open(result(*p)))
def out(*p): return os.path.join(OUT, *p)


PROT = re.compile(r'\\(?:label|cref|Cref|ref|eqref|autoref|input|inputrows|fig|citep|citet|citealp|cite|nocite|bibliography|bibliographystyle|usepackage|externaldocument|hyperref)\*?'
                  r'(?:\[[^\]]*\])*\{[^{}]*\}|\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\}|\\[A-Za-z@]+|\d+ units\b|[A-Za-z0-9_]+\.(?:tex|json|py|pdf|png|md|sty|bst|bib)\b')

NOTATION = [
    (r'g\\in\\\{f,\s*z\\\}', r'j\\in\\{1,2\\}'),
    (r'\\tau_g\b', r'\\tau_j'), (r'\\tau_f\b', r'\\tau_1'), (r'\\tau_z\b', r'\\tau_2'),
    (r'\br_g\b', 'r_j'), (r'\bB_g\b', 'B_j'), (r'\bB_f\b', 'B_1'), (r'\bB_z\b', 'B_2'),
    (r'\bd_g\b', 'd_j'), (r'\bd_f\b', 'd_1'), (r'\bd_z\b', 'd_2'),
    (r'\\sum_\{g\}', r'\\sum_{j}'),
    (r'(?<![A-Za-z\\_^])g\(', 'f_j('), (r'\$g\$', '$f_j$'),
    (r'(?<![A-Za-z\\_^])f\(', 'f_1('), (r'(?<![A-Za-z\\_^])z\(', 'f_2('),
    (r'\$f\$', '$f_1$'), (r'\$z\$', '$f_2$'),
]
BLOCKS = [(r'(?<![A-Za-z0-9\\$_^{}:/.\-])U(?![A-Za-z0-9\-_}])', '$b_1$'), (r'(?<![A-Za-z0-9\\$_^{}:/.\-])X(?![A-Za-z0-9\-_}])', '$b_2$')]
KEEP = r'(?![ -](?:length|ball|vector|norm|sphere|variance|interval|cube|disk|square|circle)\b)'
TERMS_EN = [
    (r'\bunits of length\b', 'reference distances'), (r'\bUnits of length\b', 'Reference distances'), (r'\bUnits of Length\b', 'Reference Distances'),
    (r'\bunit of length\b', 'reference distance'), (r'\bUnit of length\b', 'Reference distance'), (r'\bUnit of Length\b', 'Reference Distance'),
    (r'\breference length\b', 'reference distance'), (r'\bin units of\b', 'relative to'),
    (r'\bminus no unit\b', 'minus the no-reference score'), (r'\bno-unit\b', 'no-reference'), (r'\bNo unit\b', 'No reference'), (r'\bno unit\b', 'no reference'),
    (r'\bunit part\b', 'reference part'), (r'\bUnit part\b', 'Reference part'),
    (r'\bunits\b', 'reference distances'), (r'\bUnits\b', 'Reference distances'),
    (r'\bunit\b' + KEEP, 'reference distance'), (r'\bUnit\b' + KEEP, 'Reference distance'),
    ]
def revise(s):
    """notation and terms of the paper in a table body or a figure; control words, label keys, citation keys and file names are not changed"""
    for a, b in NOTATION: s = re.sub(a, b, s)
    keep = []
    def hold(m): keep.append(m.group(0)); return '\x00%d\x01' % (len(keep) - 1)
    s = PROT.sub(hold, s)
    for a, b in BLOCKS: s = re.sub(a, b, s)
    for a, b in TERMS_EN: s = re.sub(a, b, s)
    return re.sub(r'\x00(\d+)\x01', lambda m: keep[int(m.group(1))], s)
