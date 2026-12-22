"""Render a few simulated frames with their labels. usage: python preview_sim.py [n] -> previews/sim_preview.jpg"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys
import time

import cv2
import numpy as np
import torch

from depth_sim import DepthSim
from model_depth import H, W

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
import os
DEV = os.environ.get("DEVICE", "cuda")
sim = DepthSim("train", device=DEV, seed=int(os.environ.get("SEED", 1)))
sim.batch(2)
torch.cuda.synchronize() if DEV == "cuda" else None
t = time.time()
x, targets, raw = sim.batch(n)
torch.cuda.synchronize() if DEV == "cuda" else None
print(f"{n} frames in {time.time() - t:.2f} s, people per frame: {[len(tg['box']) for tg in targets]}")
tiles = []
for b in range(n):
    d = raw["noisy"][b].cpu().numpy()
    img = cv2.applyColorMap((np.clip(d / 6, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[d == 0] = 0
    fg = (x[b, 1].cpu().numpy() * 255).astype(np.uint8)
    fg = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
    for tg in [targets[b]]:
        for k, bx, r in zip(tg["kp2d"].cpu().numpy(), tg["box"].cpu().numpy(), tg["root"].cpu().numpy()):
            for u, v, vis in k:
                if vis:
                    cv2.circle(img, (int(u * W), int(v * H)), 3, (255, 255, 255), -1)
            cx, cy, w, h = bx
            p1, p2 = (int((cx - w / 2) * W), int((cy - h / 2) * H)), (int((cx + w / 2) * W), int((cy + h / 2) * H))
            cv2.rectangle(img, p1, p2, (255, 255, 255), 1)
            cv2.putText(img, f"{r[2]:.1f}m", (p1[0], p1[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(np.concatenate([img, fg], 1))
rows = [np.concatenate(tiles[i:i + 2], 1) for i in range(0, n, 2)]
out = np.concatenate(rows, 0)
out = cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
cv2.imwrite(os.environ.get("OUT", "previews/sim_preview.jpg"), out)
print("wrote previews/sim_preview.jpg")
