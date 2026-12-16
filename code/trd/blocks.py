# blocks.py -- the candidate blocks of a denoiser in forward order, and the exit rule (Section 4.4, "Readout and Exit Blocks").
#
#   A block is one element of the lists of modules that make up the encoder and the decoder of an implementation, and the middle block if
#   there is one (EDM, EDM2: the input convolution, each residual block with its attention layer, and each resampling block; ADM / iDDPM:
#   input_blocks.*, middle_block, output_blocks.*; diffusers: down_blocks.*, mid_block, up_blocks.*).  Blocks are numbered in forward order.
#   Exit rule: the exit block b_2 is the last decoder block whose output has twice the resolution of the output of the readout block b_1.
import re
import torch

PATS = [r'(^|\.)(enc|dec)\.\d+x\d+_(conv|block\d+|in\d+|up|down)$',          # EDM / EDM2 (SongUNet, EDM2 UNet)
        r'^(down_blocks\.\d+|mid_block|up_blocks\.\d+)$',                     # diffusers UNet2DModel
        r'^(input_blocks\.\d+|middle_block|output_blocks\.\d+)$']             # improved-diffusion / ADM


def part(name):
    if re.search(r'(^|\.)enc\.', name) or name.startswith(('down_blocks', 'input_blocks')): return 'enc'
    if re.search(r'(^|\.)dec\.', name) or name.startswith(('up_blocks', 'output_blocks')): return 'dec'
    return 'mid'


@torch.no_grad()
def list_blocks(den, net, x):
    """Names of the blocks in forward order and the shapes [C, H, W] of their outputs, from one pass of the images x (in [-1, 1]) at sigma 0.2."""
    mods = dict(net.named_modules()); order, shape, hooks = [], {}, []
    def grab(name):
        def h(m, inp, out):
            out = out[0] if isinstance(out, (list, tuple)) else out
            if torch.is_tensor(out) and out.ndim == 4: order.append(name); shape[name] = tuple(out.shape[1:])
        return h
    for name in mods:
        if any(re.search(p, name) for p in PATS): hooks.append(mods[name].register_forward_hook(grab(name)))
    try: den(x, 0.2)
    finally:
        for h in hooks: h.remove()
    assert len(order) == len(set(order)), 'a block was called twice in one pass'
    return order, shape


def exit_block(order, shape, readout):
    """The exit block b_2: the last decoder block whose output has twice the resolution of the output of the readout block b_1."""
    r = 2 * shape[readout][-1]; cand = [n for n in order if part(n) == 'dec' and shape[n][-1] == r]
    assert cand and order.index(cand[-1]) > order.index(readout), (readout, r)
    return cand[-1]
