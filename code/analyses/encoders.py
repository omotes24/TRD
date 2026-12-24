"""encoders.py -- the reference distance in the features of public encoders (Appendix P, "Features of Public Encoders" and "Nearest Neighbors in Encoder
Features on the Test Images").

  python analyses/encoders.py --encoder dinov2 --what development --data DIR --out runs/reference   -> encoder_<enc>.json
  python analyses/encoders.py --encoder dinov2 --what own         --data DIR --out runs/reference   -> encoder_own_<enc>.json
  python analyses/encoders.py --encoder dinov2 --what test        --data DIR --out runs/reference   -> encoder_test_<enc>.json

Encoders (frozen, features of unit length, images enlarged to 224 x 224): dinov2 (ViT-B/14, class token), clip (ViT-L/14, projected image embedding),
vgg (VGG-16 trained on ImageNet labels, last hidden layer).  No denoiser is used.
development: the score with one descriptor, B(x) = sum_k w_k log(tau(i_k) / r(x, i_k)), bank of 5,000 training images; references: transposition,
             left-right flip, 180-degree rotation, vertical flip, the transposition shuffled among the bank images (five permutations), none.
own:         how far the images of val2 themselves move when they are transposed (first 500 images of every set): AUROC of "farther on ID images".
test:        nearest-neighbor detectors on the test images with the full bank: distance to the k-th neighbor, and the no-reference score ('all')."""
import os
import numpy as np, torch
import torch.nn.functional as F
from common import CONFIG, KEYS, T, TRANSFORMS, arguments, auroc, bank_indices, dev_bank_indices, fpr95, log, natural, neg_log_dist, pair_aurocs, save, split_rows, to_tensor

a = arguments(__doc__, ('--encoder', dict(choices=['dinov2', 'clip', 'vgg'], required=True)), ('--what', dict(choices=['development', 'own', 'test'], required=True)), model=False)
dev = torch.device(a.device); IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
if a.encoder == 'dinov2':
    os.environ['XFORMERS_DISABLED'] = '1'; net = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', skip_validation=True); forward, norm = net, IMAGENET
elif a.encoder == 'clip':
    from transformers import CLIPVisionModelWithProjection
    net = CLIPVisionModelWithProjection.from_pretrained('openai/clip-vit-large-patch14', use_safetensors=True); norm = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    forward = lambda x: net(pixel_values=x).image_embeds
else:
    import torchvision
    net = torchvision.models.vgg16(weights='IMAGENET1K_V1'); norm = IMAGENET; forward = lambda x: net.classifier[:5](torch.flatten(net.avgpool(net.features(x)), 1))
net = net.to(dev).eval().requires_grad_(False); mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in norm)


@torch.no_grad()
def features(images, idx, transform='none', then=None):
    out = []
    for i in range(0, len(idx), 50):
        x = TRANSFORMS[transform](to_tensor(np.stack([images[int(j)] for j in idx[i:i + 50]]), dev)); x = x if then is None else then(x); x = x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x
        y = F.interpolate((x + 1) / 2, size=(224, 224), mode='bicubic', align_corners=False).clamp(0, 1)
        with torch.autocast('cuda', dtype=torch.float16): f = forward((y - mean) / std)
        out.append(F.normalize(f.float(), dim=-1))
    return torch.cat(out)


array = lambda name: np.load(os.path.join(a.data, f'{name}.npy'), mmap_mode='r'); weights = lambda n: (lambda w: w / w.sum())(1.0 / torch.arange(1, n + 1, device=dev).double())


class Sets:                                                                                         # the names that pair_aurocs needs
    def __init__(self, key):
        v1, v2 = split_rows('val1', key), split_rows('val2', key); self.rows = v1 + v2; self.id1, self.id2 = v1[0][0], v2[0][0]
        self.ood1 = [r[0] for r in v1[1:] if natural(r[0])]; self.ood2 = [r[0] for r in v2[1:] if natural(r[0])]


def development(key):
    st = Sets(key); train = array(CONFIG[key]['train']); bank = dev_bank_indices(len(train)); N = len(bank); U = features(train, bank); w = weights(N); gen = torch.Generator().manual_seed(20261126)
    V = {k: features(train, bank, 'none', TRANSFORMS[k]) for k in ('transp', 'hflip', 'rot180', 'vflip')}; LT = {k: 0.5 * ((U - v) ** 2).sum(1).clamp_min(1e-12).log().double() for k, v in V.items()}
    for j in range(5): LT[f'shuf{j}'] = LT['transp'][torch.randperm(N, generator=gen).to(dev)]

    def other(Q):                                                                                    # -log distance to the nearest other bank image
        out = []
        for i in range(0, N, 500): l = neg_log_dist(Q[i:i + 500], U, True); l[torch.arange(len(l), device=dev), torch.arange(i, i + len(l), device=dev)] = -float('inf'); out.append(l.max(1).values)
        return torch.cat(out).cpu().numpy()
    l0 = other(U); S = {}
    for name, data, idx, pre in st.rows:
        Q = features(array(data), idx, pre); s = {k: [] for k in ['none'] + list(LT)}
        for i in range(0, len(Q), 256):
            l, ix = neg_log_dist(Q[i:i + 256], U, True).sort(1, descending=True); b = (l * w[None]).sum(1); s['none'].append(b)
            for k, lt in LT.items(): s[k].append(b + (lt[ix] * w[None]).sum(1))
        S[name] = {k: torch.cat(v).cpu().numpy() for k, v in s.items()}
    R = pair_aurocs(S, st, ['none'] + list(LT)); log(a.encoder, key, {k: (round(R[k]['val1'], 2), round(R[k]['val2'], 2)) for k in ('none', 'transp', 'hflip')})
    return dict(res=R, disc={k: auroc(l0, other(v)) for k, v in V.items()}, mean_log_tau={k: float(v.mean()) for k, v in LT.items()}, mean_log_nn=float(-l0.mean()))


def own(key):
    st = Sets(key); S = {}
    for name, data, idx, pre in st.rows:
        if name == st.id2 or name in st.ood2: S[name] = (features(array(data), idx[:500], pre) - features(array(data), idx[:500], pre, T)).norm(dim=1).cpu().numpy()
    R = {n: dict(auc=auroc(S[st.id2], v), med=float(np.median(v))) for n, v in S.items()}; log(a.encoder, key, 'sets on which the ID images move farther:', sum(R[n]['auc'] > 50 for n in st.ood2), 'of', len(st.ood2)); return R


def test(key):
    train = array(CONFIG[key]['train']); U = features(train, bank_indices(len(train))); w = weights(len(U)); rows = split_rows('test', key); KS = [1, 5, 10, 50, 100, 200]; S = {}
    for name, data, idx, pre in rows:
        Q = features(array(data), idx, pre); s = {f'k{k}': [] for k in KS}; s['all'] = []
        for i in range(0, len(Q), 100):
            v = (2 - 2 * Q[i:i + 100] @ U.T).clamp_min(1e-12).sqrt().double().sort(1).values; s['all'].append(-(v.log() * w[None]).sum(1))
            for k in KS: s[f'k{k}'].append(-v[:, k - 1])
        S[name] = {k: torch.cat(v).cpu().numpy() for k, v in s.items()}
    i = rows[0][0]; sets = {n: {k: [auroc(S[i][k], S[n][k]), fpr95(S[i][k], S[n][k])] for k in S[n]} for n in S if n != i}; nat = [n for n in sets if natural(n)]
    log(a.encoder, key, {k: round(float(np.mean([sets[n][k][0] for n in nat])), 2) for k in S[i]}); return dict(N=len(U), n_id=len(S[i]['k1']), sets=sets, nat=nat)


name = {'development': 'encoder', 'own': 'encoder_own', 'test': 'encoder_test'}[a.what]
save(os.path.join(a.out, f'{name}_{a.encoder}.json'), {key: globals()[a.what](key) for key in KEYS})
