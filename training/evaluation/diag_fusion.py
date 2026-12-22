"""Why is the fused (heatmap + sensor depth) skeleton not much better than the regression head? Splits the error of
matched people by joint source and axis, and checks how the pelvis used for alignment affects the score.

usage: DEVICE=cpu python diag_fusion.py [ckpt] [frames]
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
from model_depth import CX, CY, FX, FY, H, W, L_HIP, R_HIP, NJ, OneStageDepth, ZMAX_IN, decode, readout

CK = sys.argv[1] if len(sys.argv) > 1 else "depth_last.pt"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 48
torch.set_grad_enabled(False)
torch.set_num_threads(4)
m = OneStageDepth().eval()
ck = torch.load(CK, map_location="cpu")
m.load_state_dict(ck["model"] if "model" in ck else ck)
sim = DepthSim("val", device="cpu", seed=1234)
sim.reseed(1234)
R = dict(src=[], vis=[], e_f=[], e_r=[], exy_f=[], exy_r=[], ez_f=[], ez_r=[], e2d_h=[], e2d_r=[], rel_f=[], rel_r=[],
         rel_f_rootreg=[], rel_f_gtroot=[], hip_z_f=[], hip_z_r=[], vis_acc=[])
for it in range(N // 8):
    x, targets, raw = sim.batch(8)
    o = m(x)
    raw_o = m(x, aux=True)[-1]
    for b, t in enumerate(targets):
        keep = o["score"][b].sigmoid() > 0.5
        if keep.sum() == 0 or len(t["root"]) == 0:
            continue
        qs = torch.nonzero(keep).flatten()
        D = torch.cdist(o["root"][b][qs], t["root"])
        qi, ti = linear_sum_assignment(D.numpy())
        lg = m.kp.logits(m.last_feat[b], raw_o["h"][b][qs], raw_o["box"][b][qs])
        uh, vh, _ = decode(lg)
        for a, j in zip(qi, ti):
            if D[a, j] > 0.5:
                continue
            q = int(qs[a])
            gt, af, ar = t["abs3d"][j], o["abs3d"][b, q], o["abs3d_reg"][b, q]
            k2 = t["kp2d"][j]
            # which source each fused joint used: heatmap 2D + sensor depth / heatmap 2D + regressed depth / regression
            used_hm = (af - ar).abs().sum(-1) > 1e-6
            used_rd = used_hm & ((af[:, 2] - ar[:, 2]).abs() > 1e-6)
            src = np.where(used_rd.numpy(), 2, np.where(used_hm.numpy(), 1, 0))
            R["src"].append(src)
            R["vis"].append(t["vis"][j].numpy())
            R["vis_acc"].append(((o["vis"][b, q] > 0.5).float() == t["vis"][j]).float().numpy())
            for key, a3 in (("f", af), ("r", ar)):
                e = (a3 - gt)
                R["e_" + key].append(e.norm(dim=-1).numpy())
                R["exy_" + key].append(e[:, :2].norm(dim=-1).numpy())
                R["ez_" + key].append(e[:, 2].abs().numpy())
            ins = k2[:, 2] > 0
            e2h = torch.hypot((uh[a] - k2[:, 0]) * W, (vh[a] - k2[:, 1]) * H)
            kr = o["kp2d"][b, q] if False else None
            pr = ar[:, :2] / ar[:, 2:].clamp(min=0.1) * torch.tensor([FX, FY]) + torch.tensor([CX, CY])
            e2r = torch.hypot(pr[:, 0] - k2[:, 0] * W, pr[:, 1] - k2[:, 1] * H)
            R["e2d_h"].append(np.where(ins.numpy(), e2h.numpy(), np.nan))
            R["e2d_r"].append(np.where(ins.numpy(), e2r.numpy(), np.nan))
            gr = (gt[L_HIP] + gt[R_HIP]) / 2
            rf = (af[L_HIP] + af[R_HIP]) / 2
            rr = o["root_reg"][b, q]
            R["rel_f"].append(((af - rf) - (gt - gr)).norm(dim=-1).mean().item())
            R["rel_r"].append((o["rel3d_reg"][b, q] - (gt - gr)).norm(dim=-1).mean().item())
            R["rel_f_rootreg"].append(((af - rr) - (gt - gr)).norm(dim=-1).mean().item())
            R["rel_f_gtroot"].append(((af - gt) - ((af - gt)[[L_HIP, R_HIP]].mean(0) * 0)).norm(dim=-1).mean().item())
            R["hip_z_f"].append(float((rf - gr)[2].abs()))
            R["hip_z_r"].append(float((((ar[L_HIP] + ar[R_HIP]) / 2) - gr)[2].abs()))
    print(f"{(it + 1) * 8}/{N}", flush=True)

c = {k: np.concatenate(v) if isinstance(v[0], np.ndarray) else np.array(v) for k, v in R.items()}
src, vis = c["src"], c["vis"] > 0.5
print(f"\ncheckpoint {CK} step {ck.get('step', '?')}, {len(c['rel_f'])} matched people")
print(f"joint source: regression only {np.mean(src == 0) * 100:.0f}% | heatmap 2D + regressed depth "
      f"{np.mean(src == 1) * 100:.0f}% | heatmap 2D + SENSOR depth {np.mean(src == 2) * 100:.0f}%")
print(f"visibility head accuracy: {np.mean(c['vis_acc']) * 100:.0f}% (labelled visible {vis.mean() * 100:.0f}%)")
print(f"2D error on in-frame joints: heatmap median {np.nanmedian(c['e2d_h']):.1f} px vs regression "
      f"{np.nanmedian(c['e2d_r']):.1f} px")
for s, name in ((2, "heatmap+sensor"), (1, "heatmap+regressed z"), (0, "regression only")):
    sel = src == s
    if sel.any():
        print(f"  joints using {name:20s}: absolute 3D error fused {np.mean(c['e_f'][sel]) * 1000:5.0f} mm vs regression "
              f"{np.mean(c['e_r'][sel]) * 1000:5.0f} mm | xy {np.mean(c['exy_f'][sel]) * 1000:4.0f} vs "
              f"{np.mean(c['exy_r'][sel]) * 1000:4.0f} | z {np.mean(c['ez_f'][sel]) * 1000:4.0f} vs {np.mean(c['ez_r'][sel]) * 1000:4.0f}")
print(f"\npelvis-aligned error: fused {np.mean(c['rel_f']) * 1000:.0f} mm, regression {np.mean(c['rel_r']) * 1000:.0f} mm")
print(f"  fused joints aligned with the REGRESSION pelvis instead: {np.mean(c['rel_f_rootreg']) * 1000:.0f} mm")
print(f"  fused absolute (no alignment): {np.mean(c['rel_f_gtroot']) * 1000:.0f} mm")
print(f"  pelvis depth error: fused hips {np.mean(c['hip_z_f']) * 1000:.0f} mm vs regression hips {np.mean(c['hip_z_r']) * 1000:.0f} mm")
