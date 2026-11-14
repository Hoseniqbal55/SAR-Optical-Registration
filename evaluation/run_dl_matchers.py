# run_dl_matchers.py  --  deep-learning baselines on the exported test pairs
# =============================================================================
# Runs on Google Colab (Runtime > Change runtime type > T4 GPU) or any GPU PC.
# Reads  export/list.csv + PNGs written by Evaluate_GT.m (cfg.mode='export')
# Writes dl_matches/<METHOD>/<id>.csv       x0,y0,x1,y1,conf  (1-based MATLAB px)
#        dl_matches/<METHOD>/<id>_time.txt  seconds per pair
# Only PUTATIVE matches are saved; RANSAC and all metrics are done in MATLAB
# (commonRansac.m), identically for every method.
# One fixed setting per method for ALL datasets (no per-dataset tuning).
#
#   python run_dl_matchers.py --method LoFTR
#   python run_dl_matchers.py --method XoFTR       --repo /content/XoFTR
#   python run_dl_matchers.py --method MINIMA-RoMa --repo /content/MINIMA
#   python run_dl_matchers.py --method ReDFeat     --repo /content/ReDFeat
# =============================================================================
import argparse, csv, os, sys, time
import numpy as np, cv2, torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['LoFTR', 'XoFTR', 'MINIMA-RoMa', 'ReDFeat'])
ap.add_argument('--repo', default='', help='root of the cloned official repository')
ap.add_argument('--export', default='export')
ap.add_argument('--out', default='dl_matches')
args = ap.parse_args()
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '')
if args.repo:
    sys.path.insert(0, args.repo)


# ----------------------------------------------------------------- LoFTR
def build_loftr():
    import kornia.feature as KF
    m = KF.LoFTR(pretrained='outdoor').eval().to(DEV)          # official weights
    def match(p0, p1):
        def load(p):                                            # pad to multiple of 8
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            H, W = g.shape
            g = np.pad(g, ((0, (-H) % 8), (0, (-W) % 8)))
            return torch.from_numpy(g)[None, None].to(DEV)
        with torch.inference_mode():
            o = m({'image0': load(p0), 'image1': load(p1)})
        return o['keypoints0'].cpu().numpy(), o['keypoints1'].cpu().numpy(), o['confidence'].cpu().numpy()
    return match


# ----------------------------------------------------------------- XoFTR
def build_xoftr():
    # from your xoftr_test_1.py, WITHOUT the per-dataset thresholds (repo defaults)
    from src.config.default import get_cfg_defaults
    from src.utils.misc import lower_config
    from src.xoftr import XoFTR
    cfg = lower_config(get_cfg_defaults())
    model = XoFTR(config=cfg['xoftr'])
    ck = torch.load(os.path.join(args.repo, 'weights', 'weights_xoftr_640.ckpt'), map_location='cpu')
    sd = {k.replace('matcher.', ''): v for k, v in ck.get('state_dict', ck).items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert len(missing) == 0, f'XoFTR weights do not fit the model: {missing[:5]}'
    model = model.eval().to(DEV)
    S = 640
    def prep(p):
        img = Image.open(p).convert('L'); W, H = img.size
        a = np.asarray(img.resize((S, S), Image.BILINEAR), np.float32) / 255.0
        return torch.from_numpy(a)[None, None].to(DEV), W / S, H / S
    def match(p0, p1):
        t0, sx0, sy0 = prep(p0); t1, sx1, sy1 = prep(p1)
        b = {'image0': t0, 'image1': t1}
        with torch.inference_mode():
            model(b)
        k0 = b['mkpts0_f'].cpu().numpy(); k1 = b['mkpts1_f'].cpu().numpy(); c = b['mconf'].cpu().numpy()
        n = min(len(k0), len(k1), len(c)); k0, k1, c = k0[:n], k1[:n], c[:n]
        k0 = k0 * [sx0, sy0]; k1 = k1 * [sx1, sy1]
        return k0, k1, c
    return match


# ----------------------------------------------------------- MINIMA-RoMa
def build_minima_roma():
    # from your minima_roma_test.py; run inside the MINIMA repo (RoMa submodule)
    sys.path.insert(0, os.path.join(args.repo, 'RoMa'))
    from romatch import roma_outdoor
    model = roma_outdoor(device=DEV, coarse_res=560, upsample_res=864)
    ck = torch.load(os.path.join(args.repo, 'weights', 'minima_roma.pth'), map_location='cpu')
    sd = {k.replace('roma.', ''): v for k, v in ck.get('state_dict', ck).items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'MINIMA-RoMa weights: {len(missing)} missing, {len(unexpected)} unexpected keys')
    assert len(missing) == 0, 'MINIMA weights not loaded -> this would silently be vanilla RoMa'
    model.eval()
    def match(p0, p1):
        a = Image.open(p0).convert('RGB'); b = Image.open(p1).convert('RGB')
        (Wa, Ha), (Wb, Hb) = a.size, b.size
        with torch.inference_mode():
            warp, cert = model.match(a, b, device=DEV)
            m, c = model.sample(warp, cert, num=5000)
            k0, k1 = model.to_pixel_coordinates(m, Ha, Wa, Hb, Wb)
        return k0.cpu().numpy(), k1.cpu().numpy(), c.cpu().numpy()
    return match


# --------------------------------------------------------------- ReDFeat
def build_redfeat():
    # from your ReDFeat_Batch_Processor.py, single scale, original (V1) settings
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from lib.model import MMNet
    REP_THR, RATIO, MAXF, BORDER = 0.3, 0.85, 4096, 10
    ck = torch.load(os.path.join(args.repo, 'Pretrained', 'VIS_SAR.pth'), map_location='cpu', weights_only=False)
    net = MMNet(); net.load_state_dict({k.replace('module.', ''): v for k, v in ck['model'].items()})
    net = net.eval().to(DEV)
    pool = torch.nn.MaxPool2d(3, 1, 1)
    def extract(p, kind):
        t = TF.to_tensor(Image.open(p).convert('RGB'))[None]
        t = ((t - t.mean(dim=[-1, -2], keepdim=True)) / (t.std(dim=[-1, -2], keepdim=True) + 1e-5)).to(DEV)
        with torch.inference_mode():
            d, rep = net.forward1(t) if kind == 1 else net.forward2(t)
        mx = (rep == pool(rep)) & (rep >= REP_THR)
        mask = torch.zeros_like(mx); mask[:, :, BORDER:-BORDER, BORDER:-BORDER] = 1
        y, x = (mx & mask.bool()).nonzero(as_tuple=False).t()[2:4]
        s = rep[0, 0, y, x]; o = s.argsort(descending=True)[:MAXF]
        y, x = y[o], x[o]
        return torch.stack([x, y], 1).float().cpu().numpy(), d[0, :, y, x].t().cpu().numpy()
    def match(p0, p1):
        k0, d0 = extract(p0, 1); k1, d1 = extract(p1, 2)          # 1 = SAR branch, 2 = optical
        if len(k0) < 2 or len(k1) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        ms = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0.astype(np.float32), d1.astype(np.float32), k=2)
        g = [m for m, n in (q for q in ms if len(q) == 2) if m.distance < RATIO * n.distance]
        return (np.float32([k0[m.queryIdx] for m in g]).reshape(-1, 2),
                np.float32([k1[m.trainIdx] for m in g]).reshape(-1, 2),
                np.float32([1.0 / (1e-6 + m.distance) for m in g]))
    return match


match = {'LoFTR': build_loftr, 'XoFTR': build_xoftr,
         'MINIMA-RoMa': build_minima_roma, 'ReDFeat': build_redfeat}[args.method]()

# --------------------------------------------------------------------- run
od = os.path.join(args.out, args.method); os.makedirs(od, exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(args.export, 'list.csv'))))
for i, r in enumerate(rows):
    f = os.path.join(od, r['id'] + '.csv')
    if os.path.exists(f):
        continue                                                  # resume after disconnect
    p0 = os.path.join(args.export, r['sar']); p1 = os.path.join(args.export, r['opt'])
    try:
        if DEV == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        k0, k1, c = match(p0, p1)
        if DEV == 'cuda': torch.cuda.synchronize()
        dt = time.time() - t0
    except Exception as e:
        print(f'[{i+1}/{len(rows)}] {r["id"]}: ERROR {e}'); k0 = k1 = np.zeros((0, 2)); c = np.zeros(0); dt = float('nan')
    H, W = cv2.imread(p0, cv2.IMREAD_GRAYSCALE).shape
    if len(k0):
        keep = (k0[:, 0] < W) & (k0[:, 1] < H)                    # drop padding matches
        k0, k1, c = k0[keep], k1[keep], c[keep]
    M = np.column_stack([k0 + 1, k1 + 1, c]) if len(k0) else np.zeros((0, 5))
    np.savetxt(f, M, delimiter=',', fmt='%.4f')
    open(os.path.join(od, r['id'] + '_time.txt'), 'w').write(f'{dt:.4f}')
    print(f'[{i+1}/{len(rows)}] {r["id"]}: {len(M)} matches, {dt:.2f}s')
print('done ->', od)
