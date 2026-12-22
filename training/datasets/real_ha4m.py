"""Real Azure Kinect training/eval frames from HA4M (CC BY 4.0, https://baltig.cnr.it/ISP/ha4m; fetched by
ha4m_fetch.py): raw NFOV-unbinned depth + IR, one worker at a table, labelled by the Azure Kinect Body Tracking SDK.

Batches come out in the simulator's format (model input (B, 3, H, W) + list of target dicts), with two differences:
- only the joints whose definition matches the SDK's (nose, shoulders, elbows, wrists, knees, ankles) and that the
  SDK reports with at least medium confidence are supervised: kp2d[..., 2] and "m3d" are that mask;
- no pose/shape parameters, and target["real"] = True so the trainer uses real_set_loss for them.
The SDK is itself 20-60 mm off mocap, so these frames mainly teach "this is a real person / this is not", real
sensor appearance and gross pose; the simulator stays the source of exact 3D labels.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import re

import cv2
import numpy as np
import torch

from model_depth import CX, CY, FLIP, FX, FY, H, W
from real_io import ZMAX_IN, ZMIN, model_input

# our joint slot -> Azure Kinect SDK joint
SDK_TO_OURS = [27, 28, 30, 29, 31, 5, 12, 6, 13, 18, 22, 19, 23, 20, 24, 21, 21, 20, 25, 25, 24, 14, 7, 6, 13, 6, 13,
               5, 12, 3]
SUPERVISED = [0, 5, 6, 7, 8, 11, 12, 13, 14, 21, 22]  # same definition as the SDK's joints


def intrinsics_maps(path):
    t = open(path).read().split("DEPTH")[1]
    g = lambda k: float(re.search(rf"{k}:\s*([-\d.]+)", t).group(1))
    rad = [float(v) for v in re.search(r"RadDist:\s*((?:[-\d.]+\s*){6})", t).group(1).split()]
    tan = [float(a) * 1e-4 for a in re.findall(r"([-\d.]+) \* 1\.0e-04", t)]
    K = np.array([[g("Fx"), 0, g("Cx")], [0, g("Fy"), g("Cy")], [0, 0, 1]])
    dist = np.array([rad[0], rad[1], tan[0], tan[1], rad[2], rad[3], rad[4], rad[5]])
    Kn = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
    return cv2.initUndistortRectifyMap(K, dist, None, Kn, (W, H), cv2.CV_32FC1)


def read_skeleton(path):
    """-> (32, 3) metres, (32,) confidence, or None when the SDK reports no body or more than one."""
    rows = [l.split() for l in open(path).read().splitlines()[1:] if l.strip()]
    if len(rows) != 32:
        return None
    a = np.array([[float(v) for v in r[2:6]] for r in rows])
    return a[:, 1:] / 1000, a[:, 0]


class RealSet:
    def __init__(self, root, device="cuda"):
        self.dev = device
        self.maps = {os.path.basename(p)[11:-4]: intrinsics_maps(p) for p in glob.glob(os.path.join(root, "intrinsics_*.txt"))}
        self.items = []
        for seq in sorted(os.listdir(root)):
            cf = os.path.join(root, seq, "camera.txt")
            if not os.path.exists(cf):
                continue
            cam = open(cf).read().strip()
            for d in sorted(glob.glob(os.path.join(root, seq, "Depth", "*.png"))):
                n = os.path.basename(d)[:-4]
                ir, sk = os.path.join(root, seq, "Infrared", n + ".png"), os.path.join(root, seq, "Skeletons", n + ".txt")
                if os.path.exists(ir) and os.path.exists(sk):
                    self.items.append((d, ir, sk, cam, seq))
        self.seqs = sorted({i[4] for i in self.items})

    def __len__(self):
        return len(self.items)

    def load(self, i):
        d, ir, sk, cam, _ = self.items[i]
        mx, my = self.maps[cam]
        und = lambda a: cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        D = und(cv2.imread(d, cv2.IMREAD_UNCHANGED)).astype(np.float32) / 1000
        IR = und(cv2.imread(ir, cv2.IMREAD_UNCHANGED)).astype(np.float32)
        D[(D < ZMIN) | (D > ZMAX_IN)] = 0
        return D, IR, read_skeleton(sk)

    def target(self, sk, flip):
        j3, conf = sk
        a = j3[SDK_TO_OURS].copy()
        m = np.zeros(len(a), np.float32)
        m[SUPERVISED] = conf[[SDK_TO_OURS[k] for k in SUPERVISED]] >= 0.6
        if flip:
            a[:, 0] *= -1
            a, m = a[FLIP], m[FLIP]
        z = np.clip(a[:, 2], 0.1, None)
        u, v = (a[:, 0] / z * FX + CX) / W, (a[:, 1] / z * FY + CY) / H
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (a[:, 2] > 0.1)
        if inside.sum() < 6:
            return None
        lo = np.array([u[inside].min(), v[inside].min()])
        hi = np.array([u[inside].max(), v[inside].max()])
        pad = 0.05 * (hi - lo)
        lo, hi = np.clip(lo - pad, 0, 1), np.clip(hi + pad, 0, 1)
        m = m * inside
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
        root = (a[9] + a[10]) / 2
        return dict(box=t(np.concatenate([(lo + hi) / 2, hi - lo]))[None], kp2d=t(np.stack([u, v, m], -1))[None],
                    abs3d=t(a)[None], root=t(root)[None], rel3d=t(a - root)[None], vis=t(m)[None], m3d=t(m)[None],
                    child=t([0.0]), real=True)

    def batch(self, n, rng, ir_drop=0.15):
        xs, ts = [], []
        while len(xs) < n:
            i = int(rng.integers(len(self.items)))
            D, IR, sk = self.load(i)
            if sk is None:
                continue
            flip = bool(rng.random() < 0.5)
            if flip:
                D, IR = D[:, ::-1].copy(), IR[:, ::-1].copy()
            t = self.target(sk, flip)
            if t is None:
                continue
            x = model_input(D[None], IR[None])[0]
            if rng.random() < ir_drop:
                x[2] = 0
            xs.append(x)
            ts.append(t)
        return torch.stack(xs).to(self.dev), ts
