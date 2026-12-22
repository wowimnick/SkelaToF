"""Checks the new keypoint head's geometry with ground truth in place of predictions:
1. Gaussian heatmap targets (as built in train_depth.kp_loss) decode back to the true 2D joint (sub-pixel).
2. Sensor readout + true offset + back-projection reproduces the true 3D joint for visible joints.
3. Oracle fused skeleton error with an imperfect depth guess (what the depth path can reach).
4. Visibility label rates. 5. The model runs end to end (training and inference paths) with the right shapes.

usage: DEVICE=cpu python check_kphead.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os

import numpy as np
import torch

from depth_sim import DepthSim
from model_depth import CX, CY, FX, FY, H, HH, HW, STRIDE, W, ZMAX_IN, NJ, OneStageDepth, decode, readout

DEV = os.environ.get("DEVICE", "cpu")
torch.manual_seed(0)
sim = DepthSim("val", device=DEV, seed=3)
ys, xs = torch.arange(HH).float(), torch.arange(HW).float()
e2d, e3d, eora, vis_rate, ok_rate = [], [], [], [], []
for it in range(4):
    x, targets, raw = sim.batch(8)
    for b, t in enumerate(targets):
        if len(t["root"]) == 0:
            continue
        k, a = t["kp2d"], t["abs3d"]
        m = k[..., 2] > 0
        cx, cy = (k[..., 0] * W - 1.5) / STRIDE, (k[..., 1] * H - 1.5) / STRIDE
        g = torch.exp(-((ys[None, None, :, None] - cy[..., None, None]) ** 2 + (xs[None, None, None, :] - cx[..., None, None]) ** 2) / 2)
        u, v, _ = decode(torch.log(g + 1e-12))
        e2d.append(torch.hypot((u - k[..., 0]) * W, (v - k[..., 1]) * H)[m])
        depth = x[b, 0] * ZMAX_IN
        z, ok = readout(depth, k[..., 0], k[..., 1], a[..., 2])
        vis = t["vis"] > 0
        vis_rate.append(float(vis[m].float().mean()))
        ok_rate.append(float(ok[m & vis].float().mean()))
        # 2. with the true offset (z - readout), back-projection must give the true joint exactly
        zz = z + (a[..., 2] - z)
        p = torch.stack([(u * W - CX) / FX * zz, (v * H - CY) / FY * zz, zz], -1)
        e3d.append((p - a).norm(dim=-1)[m & vis & ok])
        # 3. oracle depth path: guess off by 9 cm (today's depth error), a fixed per-joint offset of 6 cm
        zg = a[..., 2] + torch.randn_like(a[..., 2]) * 0.09
        z2, ok2 = readout(depth, k[..., 0], k[..., 1], zg)
        p2 = torch.stack([(k[..., 0] * W - CX) / FX * (z2 + 0.06), (k[..., 1] * H - CY) / FY * (z2 + 0.06), z2 + 0.06], -1)
        eora.append((p2 - a).norm(dim=-1)[m & vis & ok2])
cat = lambda l: torch.cat(l).numpy() * (1 if l is e2d else 1000)
print(f"1. heatmap target -> decoded 2D: max error {cat(e2d).max():.3f} px, mean {cat(e2d).mean():.3f} px")
print(f"2. readout + true offset -> 3D: max error {cat(e3d).max():.2f} mm (should be ~0)")
print(f"3. oracle depth path (true 2D, 9 cm guess error, fixed 6 cm offset): median {np.median(cat(eora)):.0f} mm, "
      f"mean {cat(eora).mean():.0f} mm on visible joints")
print(f"4. in-frame joints labelled visible: {np.mean(vis_rate) * 100:.0f}%, of those with a usable readout: "
      f"{np.mean(ok_rate) * 100:.0f}%")

mdl = OneStageDepth().to(DEV)
outs = mdl(x[:2], aux=True)
print(f"5. training path: {len(outs)} decoder outputs, h {tuple(outs[-1]['h'].shape)}, dense features "
      f"{tuple(mdl.last_feat.shape)}")
mdl.eval()
with torch.no_grad():
    o = mdl(x[:2])
print(f"   inference path: abs3d {tuple(o['abs3d'].shape)}, abs3d_reg {tuple(o['abs3d_reg'].shape)}, "
      f"kp2d {tuple(o['kp2d'].shape)}, finite {bool(torch.isfinite(o['abs3d']).all())}")
n_new = sum(p.numel() for p in mdl.kp.parameters())
print(f"   new head parameters: {n_new / 1e6:.2f} M (whole model {sum(p.numel() for p in mdl.parameters()) / 1e6:.1f} M)")
