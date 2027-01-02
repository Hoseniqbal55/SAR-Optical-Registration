"""
run_dl_E10.py  -  deep-learning baselines for E10 (OSdataset, 424 held-out pairs)
==========================================================================
Runs ONE method on all pairs in export_E10.zip and writes, per pair,
    dl_matches_E10/<METHOD>/<id>.csv       x1,y1,x2,y2  (SAR -> optical,
                                            MATLAB 1-based pixel coordinates)
    dl_matches_E10/<METHOD>/<id>_time.txt  matching time in seconds (GPU)
directly into your Google Drive folder, so a Colab disconnect loses nothing:
just run the same cell again and finished pairs are skipped.

No RANSAC or other filtering is done here. MATLAB (E10, runFromCSV) applies the
same commonRansac as for every other method.

Usage in Colab (GPU runtime):
    !python /content/drive/MyDrive/revision/run_dl_E10.py --method LoFTR
    methods: LoFTR | XoFTR | ReDFeat | MINIMA-RoMa
Expected files in /content/drive/MyDrive/revision:
    export_E10.zip, XoFTR.zip, ReDFeat.zip, MINIMA.zip
"""
import argparse, csv, glob, os, sys, time, zipfile, urllib.request
import numpy as np
import torch
from PIL import Image

DRIVE = '/content/drive/MyDrive/revision'
WORK = '/content/work'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cuda':
    # the default MAGMA linear-algebra kernels crash on the T4 with this PyTorch
    # build ("illegal memory access in magma_sgetrf_batched"); use cuSOLVER instead
    torch.backends.cuda.preferred_linalg_library('cusolver')


# ---------------------------------------------------------------- helpers
def unzip_once(zip_name, dest):
    """Unzip DRIVE/zip_name into WORK/dest (only the first time)."""
    out = os.path.join(WORK, dest)
    flag = os.path.join(out, '.unzipped')
    if not os.path.exists(flag):
        src = os.path.join(DRIVE, zip_name)
        if not os.path.exists(src):
            sys.exit(f'[STOP] {src} not found. Upload it to the revision folder.')
        print(f'Unzipping {zip_name} ...', flush=True)
        os.makedirs(out, exist_ok=True)
        with zipfile.ZipFile(src) as z:
            z.extractall(out)
        open(flag, 'w').close()
    return out


def find_dir(root, must_contain):
    """First folder under root that contains the relative path must_contain."""
    for d, _, _ in os.walk(root):
        if os.path.exists(os.path.join(d, must_contain)):
            return d
    return None


def find_file(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))
    return hits[0] if hits else None


def to_matlab(xy, scale=1.0):
    """0-based pixel-centre coords in an image resized by 1/scale -> MATLAB 1-based
    coords in the original image."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return (xy + 0.5) * scale - 0.5 + 1.0


def load_checked(model, sd, name):
    """Load weights and STOP if they do not fit the model (no silent fallback)."""
    res = model.load_state_dict(sd, strict=False)
    n_model = len(model.state_dict())
    n_missing = len(res.missing_keys)
    print(f'{name}: {n_model - n_missing}/{n_model} model tensors loaded, '
          f'{len(res.unexpected_keys)} unused tensors in the file', flush=True)
    if n_missing > 0.02 * n_model:
        print('  first missing keys:', res.missing_keys[:5])
        sys.exit(f'[STOP] {name} weights do not match the model. Send me this output.')


def read_list(export_dir, prefix):
    lst = find_file(export_dir, 'list.csv')
    if lst is None:
        sys.exit('[STOP] list.csv not found inside export_E10.zip')
    base = os.path.dirname(lst)
    with open(lst) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['sar'] = os.path.join(base, r['sar'])
        r['opt'] = os.path.join(base, r['opt'])
    if prefix and not rows[0]['id'].startswith(prefix):
        sys.exit(f'[STOP] This export is not the expected one (ids must start with {prefix}).')
    if not prefix and rows[0]['id'].startswith('OSdataset__'):
        sys.exit('[STOP] export_T120.zip contains the OSdataset export. Re-export with E10 mode "export120".')
    print(f'{len(rows)} pairs in the export', flush=True)
    return rows


# ---------------------------------------------------------------- methods
def build_loftr():
    import kornia.feature as KF
    m = KF.LoFTR(pretrained='outdoor').eval().to(DEVICE)

    def match(sar, opt):
        def prep(p):
            a = np.asarray(Image.open(p).convert('L'), dtype=np.float32) / 255.0
            return torch.from_numpy(a)[None, None].to(DEVICE)
        with torch.no_grad():
            out = m({'image0': prep(sar), 'image1': prep(opt)})
        k0 = out['keypoints0'].cpu().numpy(); k1 = out['keypoints1'].cpu().numpy()
        # LoFTR outputs pixel coordinates at full resolution (512 is a multiple of 8)
        return to_matlab(k0), to_matlab(k1)
    return match


def build_xoftr():
    root = unzip_once('XoFTR.zip', 'XoFTR')
    repo = find_dir(root, os.path.join('src', 'config', 'default.py'))
    if repo is None:
        sys.exit('[STOP] XoFTR repo (src/config/default.py) not found in XoFTR.zip')
    sys.path.insert(0, repo); os.chdir(repo)
    from src.config.default import get_cfg_defaults
    from src.utils.misc import lower_config
    try:
        cfg = get_cfg_defaults(inference=True)
    except TypeError:
        cfg = get_cfg_defaults()
    cfg = lower_config(cfg)
    key = 'xoftr' if 'xoftr' in cfg else 'loftr'
    cfg[key]['match_coarse']['thr'] = 0.3
    cfg[key]['fine']['thr'] = 0.1
    try:
        from src.xoftr import XoFTR as Model
    except ImportError:
        from src.loftr import LoFTR as Model
    model = Model(config=cfg[key])
    ck = find_file(root, '*xoftr*640*.ckpt') or find_file(root, '*xoftr*.ckpt') or find_file(root, '*.ckpt')
    if ck is None:
        sys.exit('[STOP] XoFTR weights (.ckpt) not found in XoFTR.zip')
    print('XoFTR weights:', ck)
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd)
    sd = {k.replace('matcher.', '', 1): v for k, v in sd.items()}
    load_checked(model, sd, 'XoFTR')
    model = model.eval().to(DEVICE)
    S = 640  # the 640 weights expect 640 x 640 input

    def match(sar, opt):
        def prep(p):
            im = Image.open(p).convert('L'); W, H = im.size
            a = np.asarray(im.resize((S, S), Image.BILINEAR), dtype=np.float32) / 255.0
            return torch.from_numpy(a)[None, None].to(DEVICE), W / S, H / S
        t0, sx0, sy0 = prep(sar); t1, sx1, sy1 = prep(opt)
        batch = {'image0': t0, 'image1': t1}
        with torch.no_grad():
            model(batch)
        k0 = batch['mkpts0_f'].cpu().numpy(); k1 = batch['mkpts1_f'].cpu().numpy()
        a = to_matlab(k0); b = to_matlab(k1)
        a[:, 0] = (k0[:, 0] + 0.5) * sx0 + 0.5; a[:, 1] = (k0[:, 1] + 0.5) * sy0 + 0.5
        b[:, 0] = (k1[:, 0] + 0.5) * sx1 + 0.5; b[:, 1] = (k1[:, 1] + 0.5) * sy1 + 0.5
        return a, b
    return match


def build_redfeat():
    import cv2
    import torchvision.transforms.functional as TF
    root = unzip_once('ReDFeat.zip', 'ReDFeat')
    repo = find_dir(root, os.path.join('lib', 'model.py'))
    if repo is None:
        sys.exit('[STOP] ReDFeat repo (lib/model.py) not found in ReDFeat.zip')
    sys.path.insert(0, repo); os.chdir(repo)
    from lib.model import MMNet
    w = find_file(root, 'VIS_SAR.pth')
    if w is None:
        sys.exit('[STOP] ReDFeat weights VIS_SAR.pth not found in ReDFeat.zip')
    ck = torch.load(w, map_location='cpu', weights_only=False)
    net = MMNet()
    load_checked(net, {k.replace('module.', ''): v for k, v in ck['model'].items()}, 'ReDFeat')
    net = net.eval().to(DEVICE)
    # same settings as your ReDFeat_Batch_Processor.py (V2)
    BORDER, REP_THR, MAX_F, RATIO, SCALES = 5, 0.05, 8000, 0.90, [1.0, 0.75, 0.5]
    pool = torch.nn.MaxPool2d(3, 1, 1)

    def features(p, branch):
        im = Image.open(p).convert('RGB'); W, H = im.size
        kps, ds, ss = [], [], []
        for s in SCALES:
            w_, h_ = (W, H) if s == 1.0 else (max(64, int(W * s)), max(64, int(H * s)))
            t = TF.to_tensor(im if s == 1.0 else im.resize((w_, h_), Image.BILINEAR))[None]
            t = ((t - t.mean(dim=[-1, -2], keepdim=True)) /
                 (t.std(dim=[-1, -2], keepdim=True) + 1e-5)).to(DEVICE)
            with torch.no_grad():
                d, rep = net.forward1(t) if branch == '1' else net.forward2(t)
            mask = torch.zeros_like(rep); mask[:, :, BORDER:-BORDER, BORDER:-BORDER] = 1
            rep = rep * mask
            mx = (rep == pool(rep)) & (rep >= REP_THR)
            y, x = mx[0, 0].nonzero(as_tuple=True)
            if len(y) == 0:
                continue
            kps.append(np.stack([(x.cpu().numpy() + 0.5) * W / w_ - 0.5,
                                 (y.cpu().numpy() + 0.5) * H / h_ - 0.5], 1))
            ds.append(d[0, :, y, x].t().cpu().numpy()); ss.append(rep[0, 0, y, x].cpu().numpy())
        if not kps:
            return np.zeros((0, 2)), np.zeros((0, 1))
        k = np.concatenate(kps); d = np.concatenate(ds); s = np.concatenate(ss)
        # remove duplicates within 3 px, strongest first (as in your script)
        # (same result as before, but with a k-d tree: ~10x faster)
        from scipy.spatial import cKDTree
        nb = cKDTree(k).query_ball_point(k, r=np.nextafter(3.0, 0))
        order = np.argsort(-s); used = np.zeros(len(k), bool); keep = []
        for i in order:
            if used[i]:
                continue
            keep.append(i); used[nb[i]] = True
            if len(keep) >= MAX_F:
                break
        return k[keep], d[keep]

    def match(sar, opt):
        k1, d1 = features(sar, '1')   # SAR -> branch 1, optical -> branch 2 (as in your script)
        k2, d2 = features(opt, '2')
        if len(k1) < 2 or len(k2) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        mm = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1.astype(np.float32), d2.astype(np.float32), k=2)
        g = [m for m, n in (p for p in mm if len(p) == 2) if m.distance < RATIO * n.distance]
        a = np.array([k1[m.queryIdx] for m in g]).reshape(-1, 2)
        b = np.array([k2[m.trainIdx] for m in g]).reshape(-1, 2)
        return a + 1.0, b + 1.0
    return match


def build_minima_roma():
    root = unzip_once('MINIMA.zip', 'MINIMA')
    pkg = find_dir(root, os.path.join('romatch', '__init__.py'))
    if pkg is None:
        sys.exit('[STOP] RoMa (romatch) not found in MINIMA.zip')
    sys.path.insert(0, pkg)
    from romatch import roma_outdoor
    w = find_file(root, 'minima_roma.pth')
    if w is None:
        w = os.path.join(WORK, 'minima_roma.pth')
        if not os.path.exists(w):
            print('Downloading minima_roma.pth ...', flush=True)
            urllib.request.urlretrieve(
                'https://github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth', w)
    print('MINIMA-RoMa weights:', w)
    sd = torch.load(w, map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd)
    if all(k.startswith('roma.') for k in list(sd)[:20]):
        sd = {k[5:]: v for k, v in sd.items()}
    try:
        model = roma_outdoor(device=DEVICE, coarse_res=560, upsample_res=864)
    except TypeError:
        model = roma_outdoor(device=DEVICE)
    load_checked(model, sd, 'MINIMA-RoMa')
    model = model.eval()

    def match(sar, opt):
        Ws, Hs = Image.open(sar).size; Wo, Ho = Image.open(opt).size
        with torch.no_grad():
            warp, cert = model.match(sar, opt, device=DEVICE)
            m, c = model.sample(warp, cert, num=5000)
            ka, kb = model.to_pixel_coordinates(m, Hs, Ws, Ho, Wo)
        c = c.cpu().numpy(); keep = c >= 0.05
        # RoMa pixel coordinates put pixel centres at i + 0.5 (0-based): MATLAB = v + 0.5
        return ka.cpu().numpy()[keep] + 0.5, kb.cpu().numpy()[keep] + 0.5
    return match


BUILD = {'LoFTR': build_loftr, 'XoFTR': build_xoftr,
         'ReDFeat': build_redfeat, 'MINIMA-RoMa': build_minima_roma}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=list(BUILD))
    ap.add_argument('--set', default='os', choices=['os', 't120'],
                    help='os = 424 OSdataset pairs, t120 = the 120 test pairs of the paper')
    ap.add_argument('--limit', type=int, default=0, help='only the first N pairs (test run)')
    a = ap.parse_args()
    print(f'Method {a.method} on {DEVICE}', flush=True)
    if DEVICE == 'cpu':
        print('[WARN] No GPU. Runtime > Change runtime type > T4 GPU.')
    if a.set == 'os':
        rows = read_list(unzip_once('export_E10.zip', 'export'), 'OSdataset__')
        outname = 'dl_matches_E10'
    else:
        rows = read_list(unzip_once('export_T120.zip', 'export_T120'), '')
        outname = 'dl_matches_T120'
    if a.limit:
        rows = rows[:a.limit]
    out = os.path.join(DRIVE, outname, a.method)
    os.makedirs(out, exist_ok=True)
    match = BUILD[a.method]()

    # warm-up so the first pair's time does not include CUDA start-up
    try:
        match(rows[0]['sar'], rows[0]['opt'])
    except Exception as e:
        sys.exit(f'[STOP] {a.method} failed on the first pair: {e!r}. Send me this output.')

    done = fails = 0
    for i, r in enumerate(rows):
        f = os.path.join(out, r['id'] + '.csv')
        if os.path.exists(f):
            done += 1; continue
        try:
            if DEVICE == 'cuda': torch.cuda.synchronize()
            t = time.time()
            p1, p2 = match(r['sar'], r['opt'])
            if DEVICE == 'cuda': torch.cuda.synchronize()
            t = time.time() - t
        except Exception as e:
            print(f'  {r["id"]}: error {e!r}'); fails += 1
            p1 = p2 = np.zeros((0, 2)); t = float('nan')
        tmp = f + '.tmp'
        with open(tmp, 'w') as g:
            g.write('x1,y1,x2,y2\n')
            for (x1, y1), (x2, y2) in zip(p1, p2):
                g.write(f'{x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f}\n')
        with open(os.path.join(out, r['id'] + '_time.txt'), 'w') as g:
            g.write(f'{t:.4f}')
        os.replace(tmp, f)
        done += 1
        if (i + 1) % 25 == 0 or i == len(rows) - 1:
            print(f'  {i + 1}/{len(rows)}  last pair: {len(p1)} matches, {t:.2f} s', flush=True)
    print(f'Finished {a.method}: {done} pairs written to {out}  ({fails} errors)')


if __name__ == '__main__':
    main()
