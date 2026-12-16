# rv_dev_show.py [tags] -- prints runs/rv/dev/score_<tag>.json compactly (and the five-mean when all five exist)
import os, sys, json, numpy as np
R = os.path.join(os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')), 'runs/rv/dev'); TAGS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']
S = {t: json.load(open(f'{R}/score_{t}.json')) for t in TAGS if os.path.exists(f'{R}/score_{t}.json')}
f = lambda v: '/'.join(f'{x:5.1f}' for x in v)
keys = [k for k in next(iter(S.values()))['res'] if '@' not in k or k.startswith('f@U') or k == 'f+la@U']
print('variant'.ljust(22), ' | '.join(f'{t:^25s}' for t in S), '| mean' if len(S) > 1 else ''); print(' ' * 22, ' | '.join('none v1/v2   unit v1/v2 ' for _ in S))
for k in keys:
    row = [S[t]['res'].get(k) for t in S]
    if any(r is None for r in row): continue
    m = '' if len(S) < 2 else ' | ' + f([np.mean([r['none'][i] for r in row]) for i in (0, 1)]) + '  ' + f([np.mean([r['unit'][i] for r in row]) for i in (0, 1)])
    print(k.ljust(22), ' | '.join(f(r['none']) + '  ' + f(r['unit']) for r in row) + m)
    if 'unit_no_d' in row[0]: print(('  ' + k + ' (no d)').ljust(22)[:22], ' | '.join(' ' * 13 + f(r['unit_no_d']) for r in row))
for t in S:
    r = S[t]['res']; nb = S[t]['n_blocks']; print(f"\n{t}: blocks 0..{nb - 1} (U = {S[t]['U']}, X = {S[t]['X']});  val2 of f@b none | unit | la@b none | unit")
    for nm, key, w in (('f none', 'f', 'none'), ('f unit', 'f', 'unit'), ('la none', 'la', 'none'), ('la unit', 'la', 'unit')):
        print(f'  {nm:8s}', ' '.join(f"{r[f'{key}@{b}'][w][1]:4.0f}" for b in range(nb)))
    print('  val1 f none', ' '.join(f"{r[f'f@{b}']['none'][0]:4.0f}" for b in range(nb))); print('  val1 f unit', ' '.join(f"{r[f'f@{b}']['unit'][0]:4.0f}" for b in range(nb)))
