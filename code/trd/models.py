# models.py -- the five ID denoisers of the paper as D(y, sigma) ~ E[x | y], with y = x + sigma * eps and pixels in [-1, 1].
#
#   load(kind, checkpoint, device, fp16=True) -> (den, net)
#     den(y, sigma): the denoised image (float32);  net: the torch module whose sub-modules are the blocks
#     (the readout block b_1 and the exit block b_2 in configs/models.json are names of sub-modules of net).
#
#   kind    model (Table of models in the appendix)                       third-party code needed on PYTHONPATH (not included)
#   edm     EDM, VP / DDPM++, CIFAR-10 (pickle of the EDM code)             the EDM code (torch_utils, dnnlib, training)
#   vpsde   VP-SDE model of SVHN (diffusers UNet2DModel, continuous time)   diffusers
#   iddpm   iDDPM model of CelebA released with DiffPath                    improved-diffusion (improved_diffusion)
#   edm2    EDM2-XS, unconditional, ImageNet-64 (pickle of the EDM2 code)   the EDM2 code (torch_utils, dnnlib, training)
#   own     U-Net with EDM preconditioning, FashionMNIST (trained by us)    the EDM code (SongUNet); fashionmnist_model/dgnet.py
#
#   The EDM and the EDM2 code both define torch_utils and dnnlib, so the two kinds cannot be loaded in one process.
#   fp16=True runs the network under float16 autocast, as for every number of TRD in the paper (the timings use fp32).
import os, pickle
import numpy as np
import torch


class Denoiser:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, y, sigma):
        if not torch.is_tensor(sigma): sigma = torch.full([y.shape[0]], float(sigma), device=y.device)
        elif sigma.ndim == 0: sigma = sigma.expand(y.shape[0])
        return self.fn(y, sigma)


def edm_precond(unet, sigma_data, fp16):
    """EDM preconditioning (Karras et al., 2022) around the raw network F(c_in y, c_noise)."""
    def fn(y, sigma):
        s = sigma.reshape(-1, 1, 1, 1).float()
        c_skip = sigma_data ** 2 / (s ** 2 + sigma_data ** 2)
        c_out = s * sigma_data / (s ** 2 + sigma_data ** 2).sqrt()
        c_in = 1 / (sigma_data ** 2 + s ** 2).sqrt()
        c_noise = s.log() / 4
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
            out = unet(c_in * y, c_noise.flatten(), class_labels=None, augment_labels=None)
        return c_skip * y + c_out * out.float()
    return fn


def load_edm(path, device, fp16=True):
    with open(path, 'rb') as f:
        net = pickle.load(f)['ema'].to(device).eval().requires_grad_(False)
    return Denoiser(edm_precond(net.model, float(net.sigma_data), fp16)), net


def load_edm2(path, device, fp16=True):
    with open(path, 'rb') as f:
        net = pickle.load(f)['ema'].to(device).eval().requires_grad_(False)
    return Denoiser(lambda y, sigma: net(y, sigma, None, force_fp32=not fp16).to(torch.float32)), net


def load_iddpm(path, device, fp16=True, image_size=32, num_channels=128, num_res_blocks=3, dropout=0.3, steps=4000, schedule='cosine'):
    """improved-diffusion checkpoint (eps prediction, learned variance).  The network receives sqrt(abar_t) y at the timestep t whose
    noise level sqrt((1 - abar_t) / abar_t) is nearest to sigma."""
    from improved_diffusion.script_util import model_and_diffusion_defaults, create_model_and_diffusion
    a = model_and_diffusion_defaults()
    a.update(image_size=image_size, num_channels=num_channels, num_res_blocks=num_res_blocks, learn_sigma=True,
             diffusion_steps=steps, noise_schedule=schedule, dropout=dropout)
    model, diffusion = create_model_and_diffusion(**a)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.to(device).eval().requires_grad_(False)
    ac = torch.tensor(np.asarray(diffusion.alphas_cumprod), dtype=torch.float64, device=device)
    logsig = 0.5 * (torch.log1p(-ac) - torch.log(ac))
    def fn(y, sigma):
        t = (logsig[None, :] - sigma.double().log()[:, None]).abs().argmin(1)
        a_t = ac[t].sqrt().float().view(-1, 1, 1, 1)
        s_t = logsig[t].exp().float().view(-1, 1, 1, 1)
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
            out = model(a_t * y, t.float() * (1000.0 / steps))
        return y - s_t * out[:, :y.shape[1]].float()
    return Denoiser(fn), model


def load_vpsde(path, device, fp16=True):
    """VP-SDE model of SVHN (diffusers UNet2DModel, beta from 0.1 to 20, continuous t in [0, 1]); the network predicts -eps."""
    from diffusers import UNet2DModel
    net = UNet2DModel(sample_size=32, in_channels=3, out_channels=3, layers_per_block=2,
                      block_out_channels=[128, 128, 256, 256, 512, 512],
                      down_block_types=('DownBlock2D',) * 4 + ('AttnDownBlock2D', 'DownBlock2D'),
                      up_block_types=('UpBlock2D', 'AttnUpBlock2D') + ('UpBlock2D',) * 4)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    pre = 'score_network.score_network.'
    net.load_state_dict({k[len(pre):]: v for k, v in ck['module_state_dict'].items() if k.startswith(pre)})
    net.to(device).eval().requires_grad_(False)
    b0, b1 = 0.1, 20.0
    def fn(y, sigma):
        s2 = sigma.double() ** 2
        L = torch.log1p(s2)                                            # -log(alpha^2) = 0.5 (b1 - b0) t^2 + b0 t
        t = (-b0 + torch.sqrt(b0 ** 2 + 2 * (b1 - b0) * L)) / (b1 - b0)
        alpha = (1 / (1 + s2)).sqrt().float().view(-1, 1, 1, 1)
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
            out = net(alpha * y, t.float()).sample
        return y + sigma.view(-1, 1, 1, 1).float() * out.float()
    return Denoiser(fn), net


def load_own(path, device, fp16=True):
    """The FashionMNIST model (fashionmnist_model/train.py): a checkpoint dict(cfg=..., ema=state_dict, ...); the EMA weights are used."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fashionmnist_model'))
    from dgnet import build_net
    ck = torch.load(path, map_location='cpu', weights_only=False)
    net = build_net(ck['cfg']).to(device)
    net.load_state_dict(ck['ema']); net.eval().requires_grad_(False)
    if not fp16: net.fp16 = False
    return Denoiser(lambda y, sigma: net(y, sigma)), net


LOADERS = dict(edm=load_edm, edm2=load_edm2, iddpm=load_iddpm, vpsde=load_vpsde, own=load_own)


def load(kind, path, device, fp16=True):
    return LOADERS[kind](path, device, fp16=fp16)
