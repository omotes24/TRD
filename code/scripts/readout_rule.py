# readout_rule.py -- the readout block b_1 of each ID dataset (Section 5.2; Appendix B, paragraph "Readout rule"):
#   b_1 = argmax over the blocks b of max over R of the mean over the seven symmetries other than the identity of A[b][R][symmetry].
#
#   python scripts/readout_rule.py
#       from the stored discriminabilities (results/readout_rule/<key>.json): prints b_1 and checks it against configs/models.json; the
#       transposition-only rule is printed for comparison
#   python scripts/readout_rule.py --model edmc10 --data <arrays> --ckpt <checkpoints> --out <directory> [--device cuda:0]
#       measures the discriminabilities (5,000 training images in the eight orientations against 10,000 upright ones, noise seed 0) and writes
#       <out>/<key>.json; for a new ID dataset, add its denoiser to configs/models.json first
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); CFG = json.load(open(os.path.join(HERE, 'configs', 'models.json')))


def report(key, R):
    A = np.array(R['A']); m = A.mean(2).max(1); b = int(m.argmax()); t = int(A[:, :, R['symmetries'].index('transp')].max(1).argmax())                                # A: [block, R, symmetry]
    print(f"{CFG[key]['id_dataset']:13s} b_1 = block {b + 1} ({R['blocks'][b]}, mean discriminability {m[b]:.2f}%);  transposition only: block {t + 1}"); return b + 1


p = argparse.ArgumentParser(); p.add_argument('--model', choices=list(CFG)); p.add_argument('--data'); p.add_argument('--ckpt'); p.add_argument('--out'); p.add_argument('--device', default='cuda:0'); a = p.parse_args()
if a.model:
    import torch
    from trd import models
    from trd.descriptors import SYMMETRIES, dev_bank_indices, rule_bank_indices
    from trd.readout import RANKS, discriminability
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    c = CFG[a.model]; dev = torch.device(a.device); den, net = models.load(c['kind'], os.path.join(a.ckpt, c['checkpoint']), dev); train = np.load(os.path.join(a.data, f"{c['train']}.npy"), mmap_mode='r')
    order, shape, A = discriminability(den, net, train, rule_bank_indices(len(train)), dev_bank_indices(len(train)), dev, c['batch'])
    R = dict(blocks=order, R=RANKS, symmetries=SYMMETRIES[1:], A=A.tolist()); os.makedirs(a.out, exist_ok=True); json.dump(R, open(os.path.join(a.out, f'{a.model}.json'), 'w')); report(a.model, R)
else:
    for key, cfg in CFG.items():
        b = report(key, json.load(open(os.path.join(HERE, 'results', 'readout_rule', f'{key}.json')))); assert b == cfg['readout_block_number'], (key, b)
