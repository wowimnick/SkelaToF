"""Render simulated depth + active-IR frames with their joint labels.

usage: python preview_ir.py [n]   (env DEVICE=cpu|cuda, SEED, OUT_DIR)
-> OUT_DIR/ir_frame_<i>.png  (depth | IR, skeletons drawn) and OUT_DIR/ir_joints.json / ir_joints.csv
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import csv
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

from depth_sim import DepthSim
from model_depth import H, W, L_HIP, R_HIP, _names

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
DEV = os.environ.get("DEVICE", "cuda")
OUT = os.environ.get("OUT_DIR", "previews/ir")
os.makedirs(OUT, exist_ok=True)
NAMES = [_names[i] for i in range(30)]
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 29), (29, 5), (29, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10),
         (9, 10), (9, 11), (11, 13), (13, 17), (13, 15), (10, 12), (12, 14), (14, 20), (14, 18)]
COLS = [(80, 220, 255), (120, 255, 120), (255, 160, 80), (230, 120, 255), (90, 140, 255), (255, 255, 120)]


def facing(k):
    """Body yaw relative to the camera from shoulders + spine: 0 deg = facing the camera, 180 = back to it."""
    up = k[29] - (k[L_HIP] + k[R_HIP]) / 2
    left = k[5] - k[6]
    fwd = np.cross(left, up)
    fwd[1] = 0
    to_cam = -((k[L_HIP] + k[R_HIP]) / 2)
    to_cam[1] = 0
    c = fwd @ to_cam / (np.linalg.norm(fwd) * np.linalg.norm(to_cam) + 1e-9)
    ang = math.degrees(math.acos(max(-1, min(1, c))))
    side = "toward camera" if ang < 60 else "away from camera" if ang > 120 else "side-on"
    return ang, side


sim = DepthSim("train", device=DEV, seed=int(os.environ.get("SEED", 3)))
# keep frames with 3-4 people (the target setup); sample until we have n
frames = []
for _ in range(20):
    x, targets, raw = sim.batch(4, ir=True)
    for b in range(4):
        if 3 <= len(targets[b]["box"]) <= 4 and len(frames) < n:
            frames.append((x[b].cpu(), {k: v.cpu() for k, v in targets[b].items()},
                           {k: raw[k][b].cpu() for k in ("noisy", "ir", "albedo")}, raw["ir_meta"][b],
                           raw["scenes"][b]))
    if len(frames) >= n:
        break

records, rows = [], []
for i, (xb, tg, rw, meta, scene) in enumerate(frames):
    d = rw["noisy"].numpy()
    dep = cv2.applyColorMap((np.clip(d / 6, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dep[d == 0] = 0
    ir = rw["ir"].numpy()
    ir8 = (np.clip(np.sqrt(ir / max(np.percentile(ir, 99.5), 1)), 0, 1) * 255).astype(np.uint8)
    irc = cv2.cvtColor(ir8, cv2.COLOR_GRAY2BGR)
    frame = dict(frame=i, people=[])
    # the label set only keeps visible people; match them back to scene metadata by distance
    for pi, (k2, k3, bx, ch) in enumerate(zip(tg["kp2d"].numpy(), tg["abs3d"].numpy(), tg["box"].numpy(),
                                              tg["child"].numpy())):
        col = COLS[pi % len(COLS)]
        ang, side = facing(k3)
        pts = [(int(u * W), int(v * H)) for u, v, _ in k2]
        for img in (dep, irc):
            for a, b2 in EDGES:
                if k2[a, 2] and k2[b2, 2]:
                    cv2.line(img, pts[a], pts[b2], col, 2, cv2.LINE_AA)
            for (u, v), vis in zip(pts, k2[:, 2]):
                if vis:
                    cv2.circle(img, (u, v), 3, col, -1, cv2.LINE_AA)
            cx, cy, w, h = bx
            p1 = (int((cx - w / 2) * W), int((cy - h / 2) * H))
            cv2.putText(img, f"P{pi}{' CHILD' if ch else ''} {k3[9:11, 2].mean():.1f}m {side}", (p1[0], max(14, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        person = dict(id=pi, child=bool(ch), distance_m=round(float(k3[9:11, 2].mean()), 3), facing_deg=round(ang, 1), facing=side,
                      joints=[])
        for j in range(30):
            person["joints"].append(dict(name=NAMES[j], x=round(float(k3[j, 0]), 4), y=round(float(k3[j, 1]), 4),
                                         z=round(float(k3[j, 2]), 4), u_px=round(float(k2[j, 0] * W), 1),
                                         v_px=round(float(k2[j, 1] * H), 1), in_frame=bool(k2[j, 2])))
            rows.append([i, pi, NAMES[j], *[round(float(c), 4) for c in k3[j]], round(float(k2[j, 0] * W), 1),
                         round(float(k2[j, 1] * H), 1), int(k2[j, 2])])
        frame["people"].append(person)
    frame["ir_appearance"] = meta
    records.append(frame)
    for img, lab in ((dep, "DEPTH (m, 0-6)"), (irc, "ACTIVE IR (sim, sqrt scale)")):
        cv2.putText(img, lab, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, f"ir_frame_{i}.png"), np.concatenate([dep, irc], 1))
    cv2.imwrite(os.path.join(OUT, f"ir_raw_{i}.png"), ir.astype(np.uint16))  # raw 16-bit IR counts

json.dump(dict(camera="OpenCV: x right, y down, z forward, metres; u/v pixels in 640x576 NFOV",
               joints=NAMES, frames=records), open(os.path.join(OUT, "ir_joints.json"), "w"), indent=1)
with open(os.path.join(OUT, "ir_joints.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "person", "joint", "x_m", "y_m", "z_m", "u_px", "v_px", "in_frame"])
    w.writerows(rows)
print(f"wrote {len(frames)} frames to {OUT}")
for r in records:
    print(r["frame"], [(p["distance_m"], p["facing"], "child" if p["child"] else "adult") for p in r["people"]])
