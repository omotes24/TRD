# sx_ah.py -- PROTOCOL_SX.md, addendum AH: the transposition-only readout rule (addendum AC) on two earlier models whose block it changes, on their own images:
#     cat   ADM, LSUN cat 256x256 (addendum AB; code/sx_ab.py)            uvit  U-ViT-S/2, CIFAR-10 (PROTOCOL_W.md; code/sx_w_extract.py, code/sx_w_eval.py)
#   rule <tier>         U = argmax_b T_b, T_b = max over R of the AUROC with which block b tells the transposed held-out bank images from the upright ones, recomputed from the
#                       STORED rule features of the tier (bank images only; rule_A_block of code/sx_y_lib.py).  The mean-of-seven rule recomputed beside it must reproduce the
#                       stored block and the stored A_b.  cat: X = the last decoder block at twice U's resolution; uvit: no exit rule (transformer).   -> runs/sx/ah/<tier>/rule.json
#   feat <tier> <seed>  the tier's own feature stage, unchanged, reading that rule.json and writing to runs/sx/ah/<tier>
#   eval <tier>         the tier's own evaluation, unchanged, on runs/sx/ah/<tier> (ONE run per tier; it refuses to run twice).  cat: the CFS scores of addendum AB (the same
#                       images; they do not depend on the readout block) are read from runs/sx/ab/cfs as before.
#   usage: python code/sx_ah.py <gpu> <stage> <tier> [<seed>]
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); AH = f'{ROOT}/runs/sx/ah'; gpu, stage, tier = sys.argv[1], sys.argv[2], sys.argv[3]; assert tier in ('cat', 'uvit') and stage in ('rule', 'feat', 'eval')
T = f'{AH}/{tier}'; os.makedirs(T, exist_ok=True); log = lambda *s: print(*s, flush=True); t0 = time.time()
def run(script, argv, repl):
    P = os.path.join(HERE, script); src = open(P).read()
    for a, b in repl: assert src.count(a) == 1, (script, a); src = src.replace(a, b)
    sys.argv = [P] + argv; exec(compile(src, P, 'exec'), {'__file__': P, '__name__': '__main__'})
AB_T = ("tag = sys.argv[3]; assert tag in IDC; T = f'{AB}/{tag}'", "tag = sys.argv[3]; assert tag in IDC; T = f'{ROOT}/runs/sx/ah/{tag}'")
W_FEAT = ("U = json.load(open(f'{W}/rule.json'))['U']; MODE['u'] = U; OD = f'{W}/feat/s{seed}'", "U = json.load(open(f'{ROOT}/runs/sx/ah/uvit/rule.json'))['U']; MODE['u'] = U; OD = f'{ROOT}/runs/sx/ah/uvit/feat/s{seed}'")
W_EVAL = ("W = f'{ROOT}/runs/sx/w'; OUT = f'{W}/eval.json'", "W = f'{ROOT}/runs/sx/ah/uvit'; OUT = f'{W}/eval.json'")
if stage == 'rule':
    import torch
    sys.path.insert(0, HERE)
    from ct_extract_defs import bank_indices
    from sx_y_lib import ORI, view_positions, own_rows, rule_A_block
    dev = torch.device(f'cuda:{int(gpu)}' if torch.cuda.is_available() else 'cpu'); assert not os.path.exists(f'{T}/rule.json') and ORI[1:][5] == 'transp'
    if tier == 'cat':
        S = f'{ROOT}/runs/sx/ab/cat'; M = json.load(open(f'{S}/rule/meta.json')); BK = np.load(f'{S}/rule/bank_f.npy', mmap_mode='r'); VW = np.load(f'{S}/rule/views_f.npy', mmap_mode='r'); old = json.load(open(f'{S}/rule.json'))
        bidx, small = bank_indices(10000); pos = view_positions(len(bidx)); assert [int(p) for p in pos] == M['pos']; own = own_rows(bidx, small, pos, dev); off = M['off']; NB = len(M['blocks']); res, prt, names = M['res'], M['part'], M['blocks']
        ABRG = np.stack([rule_A_block(np.asarray(BK[:, off[b]:off[b + 1]]), np.asarray(VW[:, :, off[b]:off[b + 1]]), own, dev) for b in range(NB)])
    else:
        W = f'{ROOT}/runs/sx/w'; BK = np.load(f'{W}/rule/bank.npy', mmap_mode='r'); VW = np.load(f'{W}/rule/views.npy', mmap_mode='r'); bank_tr = np.load(f'{W}/rule/bank__idx.npy'); pos = np.load(f'{W}/rule/views__idx.npy'); old = json.load(open(f'{W}/rule.json'))
        bidx, small = bank_indices(50000); assert np.array_equal(bank_tr, bidx[small]); where = {int(v): i for i, v in enumerate(bank_tr)}; own = torch.tensor([where.get(int(bidx[p]), -1) for p in pos], device=dev); NB = BK.shape[1]; names = old['labels']
        ABRG = np.stack([rule_A_block(np.asarray(BK[:, b]), np.asarray(VW[:, :, b]), own, dev) for b in range(NB)])
    A = ABRG.mean(2).max(1); TB = ABRG[:, :, 5].max(1); U_main = int(A.argmax()); U = int(TB.argmax()); dA = float(np.abs(A - np.asarray(old['A'])).max())
    log('  the stored rule recomputed: U', U_main, 'stored', old['U'], '| largest difference of A_b', round(dA, 4)); assert U_main == old['U'] and dA < 0.05, (U_main, old['U'], dA)
    new = dict(old); new.update(U=U, T=TB.tolist(), transp_at_U=float(TB[U]), U_main_rule=U_main, transp_at_main=float(TB[U_main]), rule='U = argmax_b T_b (the transposition alone, max over R); addendum AC')
    if tier == 'cat':
        cand = [b for b in range(NB) if prt[b] == 'dec' and res[b] == 2 * res[U]]; X = cand[-1] if cand else NB - 1; new.update(U_name=names[U], X=X, X_name=names[X], X_rule='last decoder block at twice U' if cand else 'fallback: last block', X_main_rule=old['X'])
    else: new.update(U_label=names[U])
    json.dump(new, open(f'{T}/rule.json', 'w'), indent=1); log('SX_AH_RULE_DONE', tier, '| transp. rule U', U, names[U], f'T {TB[U]:.2f}', '| main rule U', U_main, names[U_main], f'T {TB[U_main]:.2f}', '| X', new.get('X'), '| T', [round(float(v), 1) for v in TB])
elif stage == 'feat':
    assert os.path.exists(f'{T}/rule.json'); seed = sys.argv[4]
    if tier == 'cat': run('sx_ab.py', [gpu, 'feat', 'cat', seed], [AB_T])
    else: run('sx_w_extract.py', [gpu, 'feat', seed], [W_FEAT])
else:
    assert os.path.exists(f'{T}/rule.json')
    if tier == 'cat': run('sx_ab.py', [gpu, 'eval', 'cat'], [AB_T])
    else: run('sx_w_eval.py', [gpu], [W_EVAL])
