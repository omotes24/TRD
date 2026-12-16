# run_trd.py -- TRD for one ID dataset, one noise seed and one split: the bank, the descriptors of every set, the scores, AUROC and FPR95.
#
#   python scripts/run_trd.py --model edmc10 --seed 0 --split splits/confirmation/edmc10.json \
#          --data <directory of the uint8 arrays> --ckpt <directory of the checkpoints> --out <output directory> [--device cuda:0] [--fp32]
#
#   1. Lists the blocks of the denoiser, takes the readout block b_1 of configs/models.json and derives the exit block b_2 (checked against the config).
#   2. Descriptors of the bank: the training images of the bank, upright and transposed (cached in <out>/<model>_s<seed>_bank.npz).
#   3. Descriptors of every set of the split (rows [name, data file, indices, transform]), cached per set.
#   4. Scores; AUROC and FPR95 of the ID set (the first row) against every other set, with the reference distance and without it (the
#      no-reference score) -> <out>/<model>_s<seed>_<split>.json (split: the folder name for splits/<split>/<model>.json)
#      natural = the OOD datasets of the paper (rows without '__' and without 'synth'); V-flip / H-flip = the ID images flipped (rows '__vflip' /
#      '__hflip'); synthetic = noise and constant images.
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trd import models
from trd.descriptors import Extractor, to_tensor, bank_indices
from trd.score import TRD, auroc, fpr95

p = argparse.ArgumentParser()
p.add_argument('--model', required=True); p.add_argument('--seed', type=int, default=0); p.add_argument('--split', required=True)
p.add_argument('--data', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
p.add_argument('--device', default='cuda:0'); p.add_argument('--fp32', action='store_true', help='network in fp32 (the paper: fp16 autocast)')
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CFG = json.load(open(os.path.join(HERE, 'configs', 'models.json')))[a.model]
dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True); t0 = time.time(); log = lambda *s: print(*s, flush=True)
arr = lambda name: np.load(os.path.join(a.data, f'{name}.npy'), mmap_mode='r')

den, net = models.load(CFG['kind'], os.path.join(a.ckpt, CFG['checkpoint']), dev, fp16=not a.fp32)
train = arr(CFG['train'])
ex = Extractor(den, net, CFG['readout'], to_tensor(np.array(train[:2]), dev), a.seed)
assert ex.exit == CFG['exit'] and (ex.i_readout + 1, ex.i_exit + 1) == (CFG['readout_block_number'], CFG['exit_block_number']), (ex.exit, CFG['exit'])
log(f"{a.model}: b_1 = {ex.readout} (block {ex.i_readout + 1}), b_2 = {ex.exit} (block {ex.i_exit + 1}), C = {ex.C}")
bs = CFG['batch']; tag = f'{a.model}_s{a.seed}' + ('_fp32' if a.fp32 else '')

bank_file = os.path.join(a.out, f'{tag}_bank.npz')
if not os.path.exists(bank_file):
    bidx = bank_indices(len(train)); F1u, F2u = ex.run(train, bidx, 'none', bs, dev); F1t, F2t = ex.run(train, bidx, 'transp', bs, dev)
    np.savez(bank_file, idx=bidx, f1=np.stack([F1u, F1t], 1), f2=np.stack([F2u, F2t], 1)); log(f'bank: {len(bidx)} training images, {time.time() - t0:.0f}s')
B = np.load(bank_file); bank = TRD(B['f1'], B['f2'], dev); log(f'd_1 {bank.d_1:.2f}  d_2 {bank.d_2:.2f}')

rows = json.load(open(a.split)); S, N = {}, {}
for name, data, idx, pre in rows:
    f = os.path.join(a.out, f'{tag}__{name}.npz')
    if not os.path.exists(f):
        F1q, F2q = ex.run(arr(data), idx, pre, bs, dev); np.savez(f, idx=np.asarray(idx), f1=F1q, f2=F2q)
    q = np.load(f); S[name] = bank(q['f1'], q['f2']); N[name] = bank(q['f1'], q['f2'], reference=False)
sname = os.path.splitext(os.path.basename(a.split))[0]; sname = os.path.basename(os.path.dirname(os.path.abspath(a.split))) if sname == a.model else sname
idn = rows[0][0]; res = dict(model=a.model, seed=a.seed, split=sname, readout=ex.readout, exit=ex.exit, d_1=bank.d_1, d_2=bank.d_2,
                             fp16=not a.fp32, pairs={})
for name in S:
    if name == idn: continue
    res['pairs'][name] = dict(n=len(S[name]), auroc=auroc(S[idn], S[name]), fpr95=fpr95(S[idn], S[name]),
                              auroc_no_reference=auroc(N[idn], N[name]), fpr95_no_reference=fpr95(N[idn], N[name]))
nat = [n for n in res['pairs'] if '__' not in n and 'synth' not in n]
for k in ('auroc', 'fpr95', 'auroc_no_reference', 'fpr95_no_reference'): res[f'natural_{k}'] = float(np.mean([res['pairs'][n][k] for n in nat]))
json.dump(res, open(os.path.join(a.out, f'{tag}_{sname}.json'), 'w'), indent=1)
for n, v in res['pairs'].items(): log(f"{n:40s} AUROC {v['auroc']:6.2f}  FPR95 {v['fpr95']:6.2f}   (no reference: {v['auroc_no_reference']:6.2f})")
log(f"natural OOD sets ({len(nat)}): AUROC {res['natural_auroc']:.2f}, FPR95 {res['natural_fpr95']:.2f}; no reference: {res['natural_auroc_no_reference']:.2f}   {time.time() - t0:.0f}s")
