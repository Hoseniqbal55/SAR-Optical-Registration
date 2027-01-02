"""
run_redfeat_E26.py  -  ReDFeat with the CORRECT branch order (professor, 28 Dec 2026)
====================================================================================
The ReDFeat network has two input branches. In the authors' code (train.py, dataset.py and
extract_ReDFeat.py of the evaluation benchmark) branch 1 receives the VISIBLE image and
branch 2 the SAR image. The earlier runs of this project used the opposite order (SAR ->
branch 1). This script repeats ReDFeat with the authors' order and the authors' evaluation
settings (extract_ReDFeat.py / match.py): repeatability threshold 0.01, scale factor 2,
smallest scale 256 px, 4096 features, border 5 (10 at the detector), warp borders masked,
ratio test 0.9. Nothing is tuned.

The correspondences are written as x1,y1 = SAR, x2,y2 = optical (MATLAB 1-based pixels),
as before, so MATLAB reads them without any change. The old results are not touched.

Google Colab (GPU runtime), files already in /content/drive/MyDrive/revision:
    ReDFeat.zip, export_T120.zip, export_E10.zip   (the same files as last time)
    !python /content/drive/MyDrive/revision/run_redfeat_E26.py --set t120      # about 5 min
    !python /content/drive/MyDrive/revision/run_redfeat_E26.py --set os        # about 15 min
Output: revision/dl_matches_T120_E26/ReDFeat  and  revision/dl_matches_E10_E26/ReDFeat
"""
import argparse, csv, glob, os, sys, time, types, zipfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--set', default='t120', choices=['os', 't120'])
ap.add_argument('--drive', default='/content/drive/MyDrive/revision')
ap.add_argument('--work', default='/content/work')
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEV, flush=True)


def unzip_once(name, dest):
    out = os.path.join(a.work, dest)
    flag = os.path.join(out, '.unzipped')
    if not os.path.exists(flag):
        src = os.path.join(a.drive, name)
        if not os.path.exists(src):
            sys.exit(f'[STOP] {src} not found. Upload it to the revision folder.')
        os.makedirs(out, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            z.extractall(out)
        open(flag, 'w').close()
    return out


def find(root, pattern):
    h = sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))
    return h[0] if h else None


# ------------------------------------------------------------------ pairs
exp = unzip_once(*(('export_E10.zip', 'export') if a.set == 'os' else ('export_T120.zip', 'export_T120')))
lst = find(exp, 'list.csv')
if lst is None:
    sys.exit('[STOP] list.csv not found in the export zip')
rows = list(csv.DictReader(open(lst)))
is_os = rows[0]['id'].startswith('OSdataset__')
if is_os != (a.set == 'os'):
    sys.exit('[STOP] The export zip does not contain the expected pairs.')
base = os.path.dirname(lst)
if a.limit:
    rows = rows[:a.limit]
out = os.path.join(a.drive, 'dl_matches_E10_E26' if a.set == 'os' else 'dl_matches_T120_E26', 'ReDFeat')
os.makedirs(out, exist_ok=True)

# ------------------------------------------------------------------ network
root = unzip_once('ReDFeat.zip', 'ReDFeat')
model_py = find(root, os.path.join('lib', 'model.py'))
weights = find(root, 'VIS_SAR.pth')
if model_py is None or weights is None:
    sys.exit('[STOP] lib/model.py or VIS_SAR.pth not found in ReDFeat.zip')
sys.path.insert(0, os.path.dirname(os.path.dirname(model_py)))
sys.modules.setdefault('turtle', types.SimpleNamespace(forward=None))   # unused import in model.py
from lib.model import MMNet
torch.serialization.add_safe_globals([argparse.Namespace])
ck = torch.load(weights, map_location='cpu', weights_only=True)
net = MMNet()
print(net.load_state_dict({k.replace('module.', ''): v for k, v in ck['model'].items()}), flush=True)
net = net.eval().to(DEV)
avg = torch.nn.AvgPool2d(9, stride=1, padding=4)
nms = torch.nn.MaxPool2d(3, 1, 1)
THR, SCALE_F, MIN_SIZE, MAX_SIZE, NFEAT, BORDER, RATIO = 0.01, 2.0, 256, 1000, 4096, 5, 0.9


def features(path, branch):
    """extract_multiscale + NonMaxSuppression of extract_ReDFeat.py; branch 1 = optical, 2 = SAR"""
    im = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
    img = torch.from_numpy(im).permute(2, 0, 1)[None].to(DEV)
    H, W = img.shape[2:]
    X, Y, S, D = [], [], [], []
    s = 1.0
    while s + 0.001 >= max(0.0, MIN_SIZE / max(H, W)):
        if s - 0.001 <= min(1.0, MAX_SIZE / max(H, W)):
            nh, nw = img.shape[2:]
            m = (avg((img > 1e-12).sum(dim=1, keepdim=True).float()) > 1e-5).float()
            for _ in range(3):
                m = (avg(m) > 0.99).float()                    # removes the black warp borders
            t = (img - img.mean(dim=[-1, -2], keepdim=True)) / img.std(dim=[-1, -2], keepdim=True)
            with torch.no_grad():
                d, rep = net.forward1(t) if branch == 1 else net.forward2(t)
            b = torch.zeros_like(rep)
            b[:, :, BORDER:-BORDER, BORDER:-BORDER] = 1
            rep = rep * b * m
            mx = (rep == nms(rep)) & (rep >= THR)
            keep = torch.zeros_like(mx)
            keep[:, :, 10:-10, 10:-10] = True
            y, x = (mx & keep).nonzero().t()[2:4]
            X.append(x.float() * W / nw); Y.append(y.float() * H / nh)
            S.append(rep[0, 0, y, x]); D.append(d[0, :, y, x].t())
        s /= SCALE_F
        img = F.interpolate(img, (round(H * s), round(W * s)), mode='bilinear', align_corners=False)
    X, Y, S, D = torch.cat(X), torch.cat(Y), torch.cat(S), torch.cat(D)
    i = S.topk(min(NFEAT, len(S)))[1]
    return torch.stack([X, Y], -1)[i].cpu().numpy(), D[i].cpu().numpy()


def match(sar, opt):
    k1, d1 = features(sar, 2)                                  # SAR     -> branch 2  (corrected)
    k2, d2 = features(opt, 1)                                  # optical -> branch 1  (corrected)
    if len(k1) < 2 or len(k2) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    mm = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1.astype(np.float32), d2.astype(np.float32), k=2)
    g = [m for m, n in (p for p in mm if len(p) == 2) if m.distance < RATIO * n.distance]
    return (np.array([k1[m.queryIdx] for m in g]).reshape(-1, 2) + 1.0,
            np.array([k2[m.trainIdx] for m in g]).reshape(-1, 2) + 1.0)


match(os.path.join(base, rows[0]['sar']), os.path.join(base, rows[0]['opt']))    # warm-up
fails = 0
for i, r in enumerate(rows):
    f = os.path.join(out, r['id'] + '.csv')
    if os.path.exists(f):
        continue
    try:
        if DEV == 'cuda': torch.cuda.synchronize()
        t = time.time(); p1, p2 = match(os.path.join(base, r['sar']), os.path.join(base, r['opt']))
        if DEV == 'cuda': torch.cuda.synchronize()
        t = time.time() - t
    except Exception as e:
        print(f'  {r["id"]}: error {e!r}'); fails += 1
        p1 = p2 = np.zeros((0, 2)); t = float('nan')
    with open(f + '.tmp', 'w') as g:
        g.write('x1,y1,x2,y2\n')
        for (x1, y1), (x2, y2) in zip(p1, p2):
            g.write(f'{x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f}\n')
    with open(os.path.join(out, r['id'] + '_time.txt'), 'w') as g:
        g.write(f'{t:.4f}')
    os.replace(f + '.tmp', f)
    if (i + 1) % 20 == 0 or i == len(rows) - 1:
        print(f'  {i + 1}/{len(rows)}  last pair: {len(p1)} matches, {t:.2f} s', flush=True)
print(f'Finished: {len(rows)} pairs -> {out}  ({fails} errors)')
