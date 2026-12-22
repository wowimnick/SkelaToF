"""Where does the joint error come from? Breaks the held-out error of a checkpoint down by joint, by visibility
(visible / hidden behind something / outside the frame), by axis (image plane vs depth), and estimates what a head
that reads depth from the sensor at the predicted 2D joint would reach.

usage: DEVICE=cpu python diag_error.py [ckpt] [frames]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from depth_sim import DepthSim
from model_depth import CX, CY, FX, FY, H, W, NJ, OneStageDepth, _names

CK = sys.argv[1] if len(sys.argv) > 1 else "depth_best.pt"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 96
DEV = os.environ.get("DEVICE", "cpu")
torch.set_grad_enabled(False)
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))

m = OneStageDepth().to(DEV).eval()
sd = torch.load(CK, map_location=DEV)
m.load_state_dict(sd.get("model", sd))
sim = DepthSim("val", device=DEV, seed=1234)

rows = []  # per (person, joint): err3d, err_xy (image plane, m), err_z, err2d_px, status, z, oracle_z_err, joint
for it in range(N // 8):
    x, targets, raw = sim.batch(8)
    out = m(x)
    clean, noisy = raw["depth"], raw["noisy"]
    for b, t in enumerate(targets):
        keep = out["score"][b].sigmoid() > 0.5
        if keep.sum() == 0 or len(t["root"]) == 0:
            continue
        p = {k: v[b][keep] for k, v in out.items()}
        D = torch.cdist(p["root"], t["root"])
        qi, ti = linear_sum_assignment(D.numpy())
        for q, j in zip(qi, ti):
            if D[q, j] > 0.5:
                continue
            pr = p["rel3d"][q] + t["root"][j]  # pelvis-aligned, as on the dashboard
            gt = t["abs3d"][j]
            e = pr - gt
            for k in range(NJ):
                u, v, inside = t["kp2d"][j, k].tolist()
                z = float(gt[k, 2])
                if inside < 0.5:
                    status, oz = "outside frame", np.nan
                else:
                    ui, vi = min(int(u * W), W - 1), min(int(v * H), H - 1)
                    surf = float(clean[b, vi, ui])
                    hidden = surf == 0 or surf < z - 0.25  # something more than 25 cm in front of the joint
                    status = "hidden" if hidden else "visible"
                    nz = float(noisy[b, vi, ui])
                    oz = abs(nz + 0.06 - z) if (nz > 0 and not hidden) else np.nan
                pu = (p["kp2d"][q, k, 0] * W).item()
                pv = (p["kp2d"][q, k, 1] * H).item()
                e2 = np.hypot(pu - u * W, pv - v * H) if inside > 0.5 else np.nan
                ek = e[k]
                rows.append((float(ek.norm()), float(ek[:2].norm()), abs(float(ek[2])), e2, status, z, oz, k))
    print(f"{(it + 1) * 8}/{N} frames", flush=True)

err = np.array([r[0] for r in rows]) * 1000
exy = np.array([r[1] for r in rows]) * 1000
ez = np.array([r[2] for r in rows]) * 1000
e2 = np.array([r[3] for r in rows])
st = np.array([r[4] for r in rows])
zz = np.array([r[5] for r in rows])
oz = np.array([r[6] for r in rows]) * 1000
jj = np.array([r[7] for r in rows])

print(f"\nall joints: mean {err.mean():.0f} mm (n={len(err)}), median {np.median(err):.0f} mm")
print("by visibility:  share   mean error   share of total error")
for s in ("visible", "hidden", "outside frame"):
    sel = st == s
    print(f"  {s:14s} {sel.mean() * 100:4.0f}%   {err[sel].mean():5.0f} mm   {err[sel].sum() / err.sum() * 100:4.0f}%")
vis = st == "visible"
print(f"\nvisible joints, by axis: image-plane {exy[vis].mean():.0f} mm, depth {ez[vis].mean():.0f} mm")
print(f"visible joints, 2D error of the kp2d head: median {np.nanmedian(e2[vis]):.1f} px, mean {np.nanmean(e2[vis]):.1f} px")
pxmm = np.nanmedian(e2[vis]) * np.median(zz[vis]) / FX * 1000
print(f"  -> at the median joint depth ({np.median(zz[vis]):.1f} m) the median 2D error is {pxmm:.0f} mm sideways")
print(f"oracle depth readout (true 2D joint, sensor depth + 6 cm): median {np.nanmedian(oz):.0f} mm, "
      f"mean {np.nanmean(oz):.0f} mm in depth (vs {ez[vis].mean():.0f} mm now)")
print("\nper joint (all / visible-only):")
for k in np.argsort([-err[jj == k].mean() for k in range(NJ)]):
    s = jj == k
    print(f"  {_names[k]:8s} {err[s].mean():5.0f} / {err[s & vis].mean():5.0f} mm   visible {np.mean(st[s] == 'visible') * 100:3.0f}%")
