# sx_u_paper.py -- the values of PROTOCOL_U.md (E1, E2, E3, E4, CFS, addenda 2 and 3) that the manuscript's supplement S.4 uses, copied at full
#   precision from the stored results into one file (nothing is recomputed):  runs/sx/u/paper_u256.json
#   usage: python code/sx_u_paper.py
import os, json, hashlib
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); U = f'{ROOT}/runs/sx/u'
J = lambda n: json.load(open(f'{U}/{n}.json'))
BL, E1, E2, E3, E4, CF, TM = J('bl'), J('e1'), J('e2'), J('e3'), J('e4'), J('cfs'), J('time')
MG = json.load(open(f'{ROOT}/runs/sx/g/feat/s0/adm256c/meta.json'))
keep = lambda d, ks: {k: d[k] for k in ks if k in d}
RK = ['pairs', 'fpr95', 'near', 'far', 'near_fpr95', 'far_fpr95', 'vflip', 'hflip', 'n', 'n_id']
out = dict(
    src={n: hashlib.md5(open(f'{U}/{n}.json', 'rb').read()).hexdigest() for n in ('bl', 'e1', 'e2', 'e3', 'e4', 'cfs', 'time')},
    cfg=dict(model=MG['ckpt'], bank=MG['bank'], n_bank=10000, sigma=MG['sigma'], n_blocks=MG['n_blocks'], U=MG['upright'], i_U=MG['i_upright'], res_U=MG['res_upright'],
             X=MG['exit'], i_X=MG['i_exit'], n_profile=MG['n_profile'], C=MG['C'], A_U=MG['A']),
    cmp=dict(R=BL['R'], ci=BL['ci'], cost=BL['cost'], n=BL['n']),
    full=dict(R={k: keep(E1['R'][f'std {k}'], RK) for k in ('trd', 'nounit')}, ci=E1['ci'], d_g=E1['d_g'], n=E1['n'], seeds=E1['seeds'],
              L52={k: keep(E1['R'][f'L52 {k}'], RK) for k in ('trd', 'nounit')}, L52_n=E1['L52_n'],
              fresh={k: keep(E1['R'][f'fresh {k}'], RK) for k in ('trd', 'nounit')}, fresh_n=E1['fresh_n']),
    cfs_full=dict(R={k: keep(CF['R'][k], RK) for k in ('cfs_diag', 'cfs_knn')}, ci=CF['ci']),
    ctl=dict(R={c: {v: keep(E2['controls'][c][v], RK) for v in ('trd', 'nounit')} for c in ('none', 'half', 'quarter', 'grey')},
             probe={k: v['logreg_making'] for k, v in E2['probe'].items()},
             header={k: keep(v, ['n', 'short_pct', 'long_median', 'frac_short_ge_256']) for k, v in E2['header'].items()}),
    sym=dict(order=E3['stored']['adm256c']['order'], at_U=E3['stored']['adm256c']['A_by_g'][MG['i_upright']], A_U=E3['stored']['adm256c']['A'][MG['i_upright']],
             upright=E3['stored']['adm256c']['upright'], bank_at_U=E3['bank_at_U']),
    bank={k: keep(v, ['near', 'far', 'near_fpr95', 'far_fpr95', 'd_g']) for k, v in E4['R'].items()},
    time=TM)
assert out['cfg']['i_U'] == out['sym']['upright'] == 21 and out['cfg']['i_X'] == 26
json.dump(out, open(f'{U}/paper_u256.json', 'w'), indent=1, sort_keys=True)
print('SX_U_PAPER_DONE', hashlib.md5(open(f'{U}/paper_u256.json', 'rb').read()).hexdigest())
