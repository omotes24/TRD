# rv_dev_score.py <gpu> [tags] -- runs/rv/PROTOCOL_RV.md, part D (DEVELOPMENT ONLY): the score of BURST with the distance r and the reference distance tau taken in data space, in the
#   denoiser's output space, at every block, and in simpler forms of BURST.  Metrics as addendum M (val1: devall-ID against the sel- sets; val2: fresh-ID against the natural fresh- sets).
#   -> runs/rv/dev/score_<tag>.json : {variant: {'none': [val1, val2], 'unit': [val1, val2]}}
import os, sys, json, time
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'prior_detectors'))   # dgcore.py, ct_extract_defs.py
from dgcore import ROOT, NPY, to_t, TF, shared_noise
from ct_extract_defs import SPEC, bank_indices
from sx_m_burst_score import build_bank, term, neg_log_dist
dev = torch.device(f'cuda:{int(sys.argv[1])}'); TAGS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['edmc10', 'l6svhn', 'dpceleba', 'in64', 'fmnist']; log = lambda *s: print(*s, flush=True)
IDN = {'edmc10': 'cifar10_test', 'l6svhn': 'svhn_test', 'dpceleba': 'celeba_test', 'in64': 'in64_imagenet_test', 'fmnist': 'g32_fmnist_test'}
def auc(x, y): r = rankdata(np.concatenate([x, y])); return 100 * float((r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)))
t_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev).float(); un = lambda a: F.normalize(a, dim=-1)
T = TF['transp'][0]
for tag in TAGS:
    t0 = time.time(); D = f'{ROOT}/runs/rv/dev/{tag}'; M = json.load(open(f'{D}/meta.json')); names = [s[0] for s in M['sets']]; dims = M['dims']; o = np.concatenate([[0], np.cumsum(dims)]); nbk = len(dims); bu, bx = M['i_upright'], M['i_exit']
    idv, idf = f'devall-{IDN[tag]}', f'fresh-{IDN[tag]}'; sel = [n for n in names if n.startswith('sel-')]; nat = [n for n in names if n.startswith('fresh-') and n != idf and '__' not in n and 'synth' not in n]
    spec, bankset, _ = SPEC[tag]; full = np.load(f'{NPY}/{bankset}.npy', mmap_mode='r'); bidx, _ = bank_indices(len(full)); bi = bidx[np.load(f'{ROOT}/runs/up/feat/s0/{tag}/views__idx.npy')]
    XB = to_t(np.stack([full[j] for j in bi]), dev); eps = shared_noise(XB.shape[1:], 0, 0, 0, dev); rows = {r[0]: r for r in json.load(open(f'{ROOT}/runs/ok/sets_{tag}.json'))}
    PIX = {}
    def pix(name):
        if name not in PIX:
            _, data, idx, pre = rows[name]; xs = np.load(f'{NPY}/{data}.npy', mmap_mode='r'); x = to_t(np.stack([xs[j] for j in np.asarray(idx, np.int64)]), dev); PIX[name] = x if pre in ('none', 'id') else TF[pre][0](x)
        return PIX[name]
    L = lambda f: np.load(f'{D}/{f}.npy')                    # whole arrays in memory: slicing a memory map block by block reads the file again and again
    RES = {}; SC = {}
    def val(S): return [float(np.mean([auc(S[idv], S[n]) for n in sel])), float(np.mean([auc(S[idf], S[n]) for n in nat]))]
    def run(key, U, V, q, unit=False, lt=None, keep=False):
        """U [N, D] upright bank descriptors; V [N, D] the copies (tau = |U - V|) or None with lt = log tau given; q(name) -> [n, D] query descriptors"""
        U = U.float().contiguous(); b = build_bank(torch.stack([U, V.float() if V is not None else U], 1), unit); lt = b[1] if lt is None else lt.double(); z0 = torch.zeros_like(lt); out = {}
        Sn, Su = {}, {}
        for n in names:
            Q = q(n).float(); Sn[n] = term(Q, b[0], z0, unit, 256).cpu().numpy(); Su[n] = term(Q, b[0], lt, unit, 256).cpu().numpy()
        RES[key] = dict(none=val(Sn), unit=val(Su), d=b[2])
        if keep: SC[key] = (Sn, Su, b[2])
        return b, lt
    fl = lambda x: x.flatten(1)
    # ---- (1) data space
    run('pix', fl(XB), fl(T(XB)), lambda n: fl(pix(n)))
    lt_pix = 0.5 * ((fl(XB) - fl(T(XB))) ** 2).sum(1).clamp_min(1e-12).log().double()
    # controls in data space: other symmetries of the square, the contrast of the image, shuffled tau, a local scale (distance to the 10th nearest bank image)
    for nm in ('hflip', 'vflip', 'rot90', 'rot180', 'atransp'): run(f'pix|{nm}', fl(XB), fl(TF[nm][0](XB)), lambda n: fl(pix(n)))
    cen = fl(XB) - fl(XB).mean(1, keepdim=True); run('pix|contrast', fl(XB), None, lambda n: fl(pix(n)), lt=cen.norm(dim=1).clamp_min(1e-6).log().double())
    perm = torch.randperm(len(XB), generator=torch.Generator().manual_seed(0)).to(dev); run('pix|shuffled', fl(XB), None, lambda n: fl(pix(n)), lt=lt_pix[perm])
    nl = torch.cat([(lambda l, i: l.scatter_(1, torch.arange(i, i + len(l), device=dev)[:, None], -float('inf')).topk(10, dim=1).values[:, 9])(neg_log_dist(fl(XB)[i:i + 500], fl(XB)), i) for i in range(0, len(XB), 500)])
    run('pix|knn10', fl(XB), None, lambda n: fl(pix(n)), lt=-nl)
    cn = lambda x: un(fl(x) - fl(x).mean(1, keepdim=True)); run('pixn', cn(XB), cn(T(XB)), lambda n: cn(pix(n)), unit=True)
    p8 = lambda x: fl(F.adaptive_avg_pool2d(x, 8)); _, lt_pix8 = run('pix8', p8(XB), p8(T(XB)), lambda n: p8(pix(n)))
    # ---- (2) the denoiser's output space
    LT_DEF = {}
    for sk, sig in (('010', 0.01), ('100', 0.1), ('500', 0.5)):
        O = t_(L(f'bank__id__o{sk}')); OT = t_(L(f'bank__oT__o{sk}')); OH = t_(L(f'bank__oH__o{sk}')); qo = lambda n, sk=sk: fl(t_(L(f'{n}__o{sk}')))
        _, LT_DEF[sk] = run(f'out{sk}', fl(O), fl(OT), qo); run(f'out{sk}|hflip', fl(O), fl(OH), qo)
        run(f'res{sk}', fl(O - (XB + sig * eps)), fl(OT - (XB + sig * eps)), lambda n, sk=sk, sig=sig: fl(t_(L(f'{n}__o{sk}')) - (pix(n) + sig * eps)))
        dn = lambda O, sig=sig: un(fl(O - (XB + sig * eps))); run(f'resn{sk}', dn(O), dn(OT), lambda n, sk=sk, sig=sig: un(fl(t_(L(f'{n}__o{sk}')) - (pix(n) + sig * eps))), unit=True)
    # ---- (3) every block
    MSb = {v: L(f'bank__{v}__ms') for v in ('id', 'transp', 'hflip')}; LAb = {v: L(f'bank__{v}__la') for v in ('id', 'transp', 'hflip')}
    msq = {n: L(f'{n}__ms') for n in names}; laq = {n: L(f'{n}__la') for n in names}
    fb = lambda A, b: un(t_(np.asarray(A[:, 2 * o[b]:2 * o[b + 1]], np.float32)))
    for b in range(nbk):
        run(f'f@{b}', fb(MSb['id'], b), fb(MSb['transp'], b), lambda n, b=b: fb(msq[n], b), unit=True, keep=True)
        A = np.asarray(LAb['id'][:, o[b]:o[b + 1]], np.float32); mu, sd = A.mean(0), A.std(0) + 1e-6; lb = lambda X, b=b, mu=mu, sd=sd: t_((np.asarray(X[:, o[b]:o[b + 1]], np.float32) - mu) / sd)
        run(f'la@{b}', lb(LAb['id']), lb(LAb['transp']), lambda n, lb=lb: lb(laq[n]), keep=(b == bu))
    run(f'f@U|hflip', fb(MSb['id'], bu), fb(MSb['hflip'], bu), lambda n: fb(msq[n], bu), unit=True)
    # ---- (4) BURST's parts and simpler forms
    prof = lambda X: np.stack([np.asarray(X[:, o[i]:o[i + 1]], np.float32).mean(1) for i in range(nbk)], 1); PB = {v: prof(LAb[v]) for v in ('id', 'transp')}; PQ = {n: prof(laq[n]) for n in names}; mu, sd = PB['id'].mean(0), PB['id'].std(0) + 1e-6
    zz = lambda P, k: t_(((P - mu) / sd)[:, :k + 1])
    for nm, k in (('zX', bx), ('zU', bu), ('zall', nbk - 1)): run(nm, zz(PB['id'], k), zz(PB['transp'], k), lambda n, k=k: zz(PQ[n], k), keep=True)
    def add(key, parts):
        Sn = {n: sum(SC[p][2] * SC[p][0][n] for p in parts) for n in names}; Su = {n: sum(SC[p][2] * SC[p][1][n] for p in parts) for n in names}; RES[key] = dict(none=val(Sn), unit=val(Su))
        Sp = {n: sum(SC[p][1][n] for p in parts) for n in names}; RES[key]['unit_no_d'] = val(Sp)
    fU = f'f@{bu}'; add('f+zX (BURST)', [fU, 'zX']); add('f+zU', [fU, 'zU']); add('f+zall', [fU, 'zall'])
    add('f+la@U', [fU, f'la@{bu}'])                                   # one block, two statistics of its channels
    for b in range(nbk): add(f'f@{b}+zX', [f'f@{b}', 'zX'])           # BURST with f read at another block (the exit block stays)
    # one relative distance over the two descriptors: rho = max_g r_g / tau_g (and the l2 combination); 'med': tau replaced by its bank median (one constant per descriptor)
    def joint(key, zk, mode):
        Bf = build_bank(torch.stack([fb(MSb['id'], bu), fb(MSb['transp'], bu)], 1), True); Bz = build_bank(torch.stack([zz(PB['id'], zk), zz(PB['transp'], zk)], 1), False); N = len(Bf[0])
        w = 1.0 / torch.arange(1, N + 1, device=dev).double(); w = w / w.sum(); out = {}
        for tau in ('unit', 'med'):
            ltf = Bf[1] if tau == 'unit' else Bf[1].median().expand(N); ltz = Bz[1] if tau == 'unit' else Bz[1].median().expand(N); S = {}
            for n in names:
                Qf = fb(msq[n], bu); Qz = zz(PQ[n], zk); s = []
                for i in range(0, len(Qf), 256):
                    a = -(neg_log_dist(Qf[i:i + 256], Bf[0], True) + ltf[None]); c = -(neg_log_dist(Qz[i:i + 256], Bz[0], False) + ltz[None])       # log(r / tau) per descriptor
                    l = torch.maximum(a, c) if mode == 'max' else 0.5 * torch.log(torch.exp(2 * a) + torch.exp(2 * c)); s.append(-(l.sort(1).values * w[None]).sum(1))
                S[n] = torch.cat(s).cpu().numpy()
            out[tau] = val(S)
        RES[key] = dict(none=out['med'], unit=out['unit'])
    joint('joint-max(f,zX)', bx, 'max'); joint('joint-max(f,zU)', bu, 'max'); joint('joint-l2(f,zX)', bx, 'l2'); joint('joint-l2(f,zU)', bu, 'l2')
    # mixed: r from f_U, tau from data space or from the output defect
    lt_con = (fl(XB) - fl(XB).mean(1, keepdim=True)).norm(dim=1).clamp_min(1e-6).log().double()
    for nm, lt in (('f@U|tau=contrast', lt_con), ('f@U|tau=pix', lt_pix), ('f@U|tau=pix8', lt_pix8), ('f@U|tau=defect010', LT_DEF['010']), ('f@U|tau=defect100', LT_DEF['100']), ('f@U|tau=defect500', LT_DEF['500'])):
        run(nm, fb(MSb['id'], bu), None, lambda n: fb(msq[n], bu), unit=True, lt=lt)
    json.dump(dict(tag=tag, U=bu, X=bx, n_blocks=nbk, res=RES), open(f'{D}/../score_{tag}.json', 'w'), indent=1)
    B = RES['f+zX (BURST)']; log(tag, 'BURST (f+zX): none', [round(v, 2) for v in B['none']], 'unit', [round(v, 2) for v in B['unit']], f'| {time.time() - t0:.0f}s')
log('RV_DEV_SCORE_DONE')
