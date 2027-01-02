"""
run_dl_E27.py  -  LoFTR, XoFTR, MINIMA-RoMa on the new sets (same settings as run_dl_E10.py)
    !python run_dl_E27.py --method LoFTR --set new        (sets: new = 300 3MOS pairs, val = 130)
Uses the functions of run_dl_E10.py, which must be in the same Drive folder.
ReDFeat is NOT run here: use run_redfeat_E27.py (corrected branch order).
"""
import argparse, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_dl_E10 as B

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['LoFTR', 'XoFTR', 'MINIMA-RoMa'])
ap.add_argument('--set', required=True, choices=['new', 'val'])
a = ap.parse_args()
if B.DEVICE == 'cpu':
    sys.exit('[STOP] No GPU. Runtime > Change runtime type > T4 GPU.')
zipn, dest, outn = (('export_E27.zip', 'export_E27', 'dl_matches_E27') if a.set == 'new'
                    else ('export_VAL.zip', 'export_VAL', 'dl_matches_VAL'))
rows = B.read_list(B.unzip_once(zipn, dest), '3MOS__' if a.set == 'new' else '')
out = os.path.join(B.DRIVE, outn, a.method)
os.makedirs(out, exist_ok=True)
match = B.BUILD[a.method]()
match(rows[0]['sar'], rows[0]['opt'])                          # warm-up
fails = 0
for i, r in enumerate(rows):
    f = os.path.join(out, r['id'] + '.csv')
    if os.path.exists(f):
        continue
    try:
        torch.cuda.synchronize(); t = time.time()
        p1, p2 = match(r['sar'], r['opt'])
        torch.cuda.synchronize(); t = time.time() - t
    except Exception as e:
        print(f"  {r['id']}: error {e!r}"); fails += 1
        p1 = p2 = np.zeros((0, 2)); t = float('nan')
    with open(f + '.tmp', 'w') as g:
        g.write('x1,y1,x2,y2\n')
        for (x1, y1), (x2, y2) in zip(p1, p2):
            g.write(f'{x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f}\n')
    with open(os.path.join(out, r['id'] + '_time.txt'), 'w') as g:
        g.write(f'{t:.4f}')
    os.replace(f + '.tmp', f)
    if (i + 1) % 25 == 0 or i == len(rows) - 1:
        print(f'  {i + 1}/{len(rows)}  last pair: {len(p1)} matches', flush=True)
print(f'Finished {a.method}: {len(rows)} pairs -> {out}  ({fails} errors)')
