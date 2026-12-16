# readout_rule.py -- the readout block b_1 of each ID dataset from the stored discriminabilities (results/readout_rule/<key>.json; Section 4.4 and the appendix,
#   paragraph "Readout rule"):  b_1 = argmax over blocks b of max over R of the mean over the seven non-identity symmetries of A[b][R][symmetry].
#   python scripts/readout_rule.py      (prints b_1 and checks it against configs/models.json; the transposition-only rule is printed for comparison)
import os, json
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CFG = json.load(open(os.path.join(HERE, 'configs', 'models.json')))
for key, cfg in CFG.items():
    R = json.load(open(os.path.join(HERE, 'results', 'readout_rule', f'{key}.json'))); A = np.array(R['A'])            # [block, R, symmetry]
    m = A.mean(2).max(1); b = int(m.argmax()); t = int(A[:, :, R['symmetries'].index('transp')].max(1).argmax())
    print(f"{cfg['id_dataset']:13s} b_1 = block {b + 1} ({R['blocks'][b]}, mean discriminability {m[b]:.2f}%);  transposition only: block {t + 1}")
    assert b + 1 == cfg['readout_block_number'], (key, b + 1)
