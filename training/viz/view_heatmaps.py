"""Left/right heatmap viewer: renders held-out frames from the latest saved checkpoint, on the CPU, without touching
the running training.

Per frame, two full-size panels:
  left  - depth image; label skeleton thin green; model skeleton with LEFT-side bones/joints in cyan, RIGHT-side in
          orange, centre (nose, neck, hip line) in white. Filled dot = joint judged visible, hollow = judged hidden.
  right - the model's joint heatmaps over the dimmed depth image: left-side joints' maps in cyan, right-side in
          orange, centre joints in white. Where cyan and orange glow on the same limb, the model is torn between
          left and right there.

usage: python view_heatmaps.py [ckpt] [frames]      (default: newest of depth_last.pt / depth_best.pt, 6 frames)
writes previews/lr/lr_<i>.png and previews/lr/lr_sheet.png
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from depth_sim import DepthSim
from model_depth import CX, CY, FX, FY, H, W, NJ, OneStageDepth, _names

torch.set_grad_enabled(False)
torch.set_num_threads(4)  # leave CPU for the training process
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(here)
if len(sys.argv) > 1:
    CK = sys.argv[1]
else:
    CK = max((p for p in ("depth_last.pt", "depth_best.pt") if os.path.exists(p)), key=os.path.getmtime)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6
OUT = os.path.join("previews", "lr")
os.makedirs(OUT, exist_ok=True)

side = np.array([1 if _names[j].startswith("l_") else 2 if _names[j].startswith("r_") else 0 for j in range(NJ)])
COL = {1: (255, 210, 40), 2: (40, 140, 255), 0: (235, 235, 235)}  # BGR: cyan-ish left, orange right, white centre
BONES = [(0, 29), (29, 5), (29, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13),
         (10, 12), (12, 14), (13, 17), (13, 15), (14, 20), (14, 18)]

ck = torch.load(CK, map_location="cpu")
step = ck.get("step", "?") if isinstance(ck, dict) and "model" in ck else "best"
m = OneStageDepth()
m.load_state_dict(ck["model"] if "model" in ck else ck)
m.eval()
sim = DepthSim("val", device="cpu", seed=0)
sim.reseed(999)  # same scenes as the dashboard preview (sensor noise differs on CPU)
x, targets, _ = sim.batch(max(N, 1))
x, targets = x[:N], targets[:N]

out = m(x)
raw = m(x, aux=True)[-1]
feat = m.last_feat
tiles = []
for b in range(N):
    d = x[b, 0].numpy() * 6
    base = cv2.applyColorMap((np.clip(d / 6, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    base[d == 0] = 0
    sk = base.copy()
    t = targets[b]
    for k in t["kp2d"].numpy():  # labels, thin green
        for a, c in BONES:
            if k[a, 2] and k[c, 2]:
                cv2.line(sk, (int(k[a, 0] * W), int(k[a, 1] * H)), (int(k[c, 0] * W), int(k[c, 1] * H)), (90, 200, 90), 1,
                         cv2.LINE_AA)
    keep = out["score"][b].sigmoid() > 0.5
    acc = np.zeros((H, W, 3), np.float32)
    if keep.any():
        lg = m.kp.logits(feat[b], raw["h"][b][keep], raw["box"][b][keep]).float()
        p = lg.flatten(2).softmax(-1).view_as(lg)
        p = p / p.flatten(2).max(-1).values[..., None, None].clamp(min=1e-9)
        for s in (0, 1, 2):
            mp = p[:, torch.as_tensor(side == s)].amax((0, 1))
            mp = F.interpolate(mp[None, None], size=(H, W), mode="bilinear")[0, 0].numpy()
            acc += mp[..., None] * np.array(COL[s], np.float32)[None, None]
    hm = np.clip(base.astype(np.float32) * 0.35 + acc, 0, 255).astype(np.uint8)
    for a3, vv in zip(out["abs3d"][b][keep].numpy(), out["vis"][b][keep].numpy()):
        z = np.clip(a3[:, 2], 0.1, None)
        u, v = a3[:, 0] / z * FX + CX, a3[:, 1] / z * FY + CY
        for a, c in BONES:
            s = side[a] if side[a] == side[c] else 0
            cv2.line(sk, (int(u[a]), int(v[a])), (int(u[c]), int(v[c])), COL[s], 2, cv2.LINE_AA)
        for j in range(NJ):
            for im in (sk, hm):
                cv2.circle(im, (int(u[j]), int(v[j])), 4, COL[side[j]], -1 if vv[j] > 0.5 else 1, cv2.LINE_AA)
    cv2.putText(sk, f"frame {b}: label green | model: left cyan, right orange", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hm, "heatmaps: left cyan, right orange, centre white", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hm, "dot filled = visible (sensor depth), hollow = hidden", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    tile = np.concatenate([sk, np.full((H, 6, 3), 40, np.uint8), hm], 1)
    cv2.imwrite(os.path.join(OUT, f"lr_{b}.png"), tile)
    tiles.append(tile)
rows = [np.concatenate(tiles[i:i + 2], 0) if i + 1 < len(tiles) else tiles[i] for i in range(0, len(tiles), 2)]
sheet = np.concatenate([np.pad(r, ((0, 0), (0, 6), (0, 0))) for r in rows], 1) if len(rows) > 1 else rows[0]
cv2.putText(sheet, f"checkpoint {os.path.basename(CK)} (step {step})", (10, sheet.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(OUT, "lr_sheet.png"), sheet)
print(f"checkpoint {CK} (step {step}); wrote {len(tiles)} frames to {OUT}/")
