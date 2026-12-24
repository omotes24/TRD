# sx_w_make_net.py -- PROTOCOL_W.md: writes code/sx_w_uvit_net.py from the U-ViT sources downloaded unchanged into runs/sx/w/ext
#   (github.com/baofff/U-ViT at the commit in runs/sx/w/ext/COMMIT: libs/timm.py, libs/uvit.py).  The only edits: the relative import of
#   timm is replaced by the file's own text, the module-level print is removed, and `import einops` (not installed) is replaced by a stand-in
#   that implements exactly the rearrange patterns of libs/uvit.py with reshape/permute and refuses any other pattern.
#   usage: python code/sx_w_make_net.py
import os, re
ROOT = os.environ.get('TRD_ROOT', os.path.expanduser('~/trd_work')); EXT = f'{ROOT}/runs/sx/w/ext'; OUT = f'{ROOT}/code/sx_w_uvit_net.py'
timm = open(f'{EXT}/libs_timm.py').read(); uvit = open(f'{EXT}/libs_uvit.py').read(); sha = open(f'{EXT}/COMMIT').read().strip()
assert uvit.count('from .timm import trunc_normal_, Mlp\n') == 1 and uvit.count('import einops\n') == 1
assert uvit.count("print(f'attention mode is {ATTENTION_MODE}')\n") == 1
SHIM = '''
class einops:                                   # stand-in for einops.rearrange: only the patterns of libs/uvit.py
    @staticmethod
    def rearrange(x, pattern, **k):
        if pattern == 'B C (h p1) (w p2) -> B (h w) (p1 p2 C)':
            B, C, H, W = x.shape; p1, p2 = k['p1'], k['p2']; h, w = H // p1, W // p2
            return x.reshape(B, C, h, p1, w, p2).permute(0, 2, 4, 3, 5, 1).reshape(B, h * w, p1 * p2 * C)
        if pattern == 'B (h w) (p1 p2 C) -> B C (h p1) (w p2)':
            B, L, Fd = x.shape; h, p1, p2 = k['h'], k['p1'], k['p2']; w = L // h; C = Fd // (p1 * p2)
            return x.reshape(B, h, w, p1, p2, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, h * p1, w * p2)
        if pattern == 'B L (K H D) -> K B H L D':
            B, L, Fd = x.shape; K, Hh = k['K'], k['H']; D = Fd // (K * Hh)
            return x.reshape(B, L, K, Hh, D).permute(2, 0, 3, 1, 4)
        if pattern == 'B H L D -> B L (H D)':
            B, Hh, L, D = x.shape
            return x.permute(0, 2, 1, 3).reshape(B, L, Hh * D)
        raise NotImplementedError(pattern)
'''
body = uvit.replace('from .timm import trunc_normal_, Mlp\n', '').replace('import einops\n', '').replace("print(f'attention mode is {ATTENTION_MODE}')\n", '')
head = (f'# sx_w_uvit_net.py -- written by code/sx_w_make_net.py (PROTOCOL_W.md): libs/timm.py + libs/uvit.py of github.com/baofff/U-ViT at {sha},\n'
        f'#   unchanged except the import of timm (inlined below), the removed module-level print and the einops stand-in.\n')
open(OUT, 'w').write(head + '# ---- libs/timm.py\n' + timm + '\n# ---- einops stand-in\n' + SHIM + '\n# ---- libs/uvit.py\n' + body)
print('written', OUT)
