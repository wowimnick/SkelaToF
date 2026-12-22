r"""Dataset clips -> .kjrec recordings for the debug viewer / engine (<KJT_DATA>\kjt_recordings).

  unipd     real Azure Kinect depth (UNIPD-BPE held-out subjects 1-2, 15 fps, one person, no IR), already on the model grid
  ha4m      real Azure Kinect depth + IR (HA4M clips, raw sensor images WITH lens distortion: the engine's remap
            undistorts them exactly like live frames)
  crossing  2-3 people built from real UNIPD depth: each extra person is cut out of its own take (depth in front of the
            take's static background), moved along a path that crosses the base person, and z-buffered in, so the ID
            tracker can be tested on real-looking crossings

usage: python export_recordings.py [unipd] [ha4m] [crossing]
"""
import os as _os
import glob
import os
import re
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
from skeleton import CX, CY, FX, FY, H, W  # noqa: E402
from sources import write_kjrec  # noqa: E402

OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\kjt_recordings")
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
K_MODEL = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])


def unipd_takes():
    return torch.load((_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_viewer.pt"), weights_only=False)


def unipd(takes):
    for tk in takes:
        D = (tk["depth"].float().numpy() * 1000).round().astype(np.uint16)
        name = "UNIPD " + tk["name"].split("__")[0].replace("_", " ")
        write_kjrec(os.path.join(OUT, f"unipd_{tk['name']}.kjrec"), name, tk["fps"], D, None, K_MODEL, None,
                    note="real Azure Kinect depth, 1 person, no IR (UNIPD-BPE)")
        print(name, len(D))


def ha4m():
    d = os.path.join(ROOT, "real_data", "ha4m")
    for clip in sorted(glob.glob(os.path.join(d, "*_clip"))):
        serial = open(os.path.join(clip, "camera.txt")).read().split()[0]
        t = open(os.path.join(d, f"intrinsics_{serial}.txt")).read().split("DEPTH")[1]
        g = lambda k: float(re.search(rf"{k}:\s*([-\d.]+)", t).group(1))
        rad = [float(v) for v in re.search(r"RadDist:\s*((?:[-\d.]+\s*){6})", t).group(1).split()]
        tan = [float(a) * 1e-4 for a in re.findall(r"([-\d.]+) \* 1\.0e-04", t)]
        K = np.array([[g("Fx"), 0, g("Cx")], [0, g("Fy"), g("Cy")], [0, 0, 1]])
        dist = np.array([rad[0], rad[1], tan[0], tan[1], rad[2], rad[3], rad[4], rad[5]])
        fs = sorted(glob.glob(os.path.join(clip, "Depth", "*.png")))
        D, I, ts = [], [], []
        for f in fs:
            irf = os.path.join(clip, "Infrared", os.path.basename(f))
            if not os.path.exists(irf):
                continue
            D.append(cv2.imread(f, cv2.IMREAD_UNCHANGED))
            I.append(cv2.imread(irf, cv2.IMREAD_UNCHANGED))
            ts.append(int(re.search(r"TimeStamp(\d+)us", f).group(1)))
        fps = round(1e6 / np.median(np.diff(ts)), 1)
        name = "HA4M " + os.path.basename(clip).replace("_clip", "")
        write_kjrec(os.path.join(OUT, f"ha4m_{os.path.basename(clip)}.kjrec"), name, fps, np.stack(D), np.stack(I),
                    K, dist, note="real Azure Kinect depth + IR, raw sensor (lens distortion), 1 person at a workbench")
        print(name, len(D), "frames", fps, "fps", D[0].shape)


def person_layer(Dm):
    """(T, H, W) metres -> person-only depth (static background removed)"""
    bg = np.percentile(np.where(Dm > 0, Dm, np.nan), 90, axis=0)
    bg = np.nan_to_num(bg, nan=0)
    fg = (Dm > 0) & ((bg == 0) | (Dm < bg - 0.15))
    out = np.where(fg, Dm, 0).astype(np.float32)
    for t in range(len(out)):  # keep the biggest blob (the person), drop speckle
        m = (out[t] > 0).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            out[t] = np.where(lab == k, out[t], 0)
        else:
            out[t] = 0
    return out


def move(Dp, dx, dz):
    """person-only depth (H, W) metres -> the same points moved by (dx, 0, dz) metres, re-projected (z-buffer)"""
    v, u = np.nonzero(Dp)
    z = Dp[v, u]
    x = (u - CX) / FX * z + dx
    y = (v - CY) / FY * z
    z2 = z + dz
    ok = z2 > 0.3
    u2 = np.round(x[ok] / z2[ok] * FX + CX).astype(int)
    v2 = np.round(y[ok] / z2[ok] * FY + CY).astype(int)
    z2 = z2[ok]
    out = np.full((H, W), np.inf, np.float32)
    k = (u2 >= 0) & (u2 < W) & (v2 >= 0) & (v2 < H)
    np.minimum.at(out, (v2[k], u2[k]), z2[k])
    for du, dv in ((1, 0), (0, 1), (1, 1)):  # fill the holes moving closer opens up
        u3, v3 = np.clip(u2[k] + du, 0, W - 1), np.clip(v2[k] + dv, 0, H - 1)
        np.minimum.at(out, (v3, u3), z2[k])
    out[np.isinf(out)] = 0
    return out


def crossing(takes):
    by = {tk["name"].split("__")[0]: tk for tk in takes}
    plans = [
        ("cross2_jump_walk", "Crossing: 2 people (jumper + walker passing in front)", "sbj02_jump1",
         [("sbj01_walk2", (-1.6, 1.6), (-0.45, -0.45))]),
        ("cross2_same_depth", "Crossing: 2 people at the same depth (walk through each other)", "sbj02_jog1",
         [("sbj01_jog1", (1.5, -1.5), (0.0, 0.0))]),
        ("cross3_mixed", "Crossing: 3 people (two passing, one behind)", "sbj02_bend1",
         [("sbj01_walk2", (-1.7, 1.7), (-0.5, -0.5)), ("sbj01_squat1", (1.6, -1.6), (0.6, 0.6))]),
    ]
    T = 240
    for fn, title, base, extras in plans:
        B = by[base]["depth"].float().numpy()
        idx = np.arange(T) % len(B)
        idx = np.where((np.arange(T) // len(B)) % 2 == 1, len(B) - 1 - idx, idx)  # ping-pong loop
        out = B[idx].copy()
        for take, (x0, x1), (z0, z1) in extras:
            S = by[take]["depth"].float().numpy()
            Sp = person_layer(S)
            j = np.arange(T) % len(S)
            j = np.where((np.arange(T) // len(S)) % 2 == 1, len(S) - 1 - j, j)
            # each extra person's own position: centre of its blob in the first frame
            m = Sp[0] > 0
            v, u = np.nonzero(m)
            z = np.median(Sp[0][m])
            px = np.median((u - CX) / FX * Sp[0][v, u])
            # where to put it: lateral path x0 -> x1 (relative to the base person), depth offset z0 -> z1
            bm = person_layer(B[:30])[0]
            bv, bu = np.nonzero(bm)
            bz = np.median(bm[bm > 0])
            bx = np.median((bu - CX) / FX * bm[bv, bu])
            for t in range(T):
                a = 0.5 - 0.5 * np.cos(np.pi * t / (T - 1))  # ease in / out
                dx = bx + x0 + (x1 - x0) * a - px
                dz = bz + z0 + (z1 - z0) * a - z
                L = move(Sp[j[t]], dx, dz)
                out[t] = np.where((L > 0) & ((out[t] == 0) | (L < out[t])), L, out[t])
        D = (out * 1000).round().astype(np.uint16)
        write_kjrec(os.path.join(OUT, f"{fn}.kjrec"), title, 15.0, D, None, K_MODEL, None,
                    note="composite of real UNIPD depth takes for ID-tracking tests (no IR)")
        print(title, T)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1:] or ["unipd", "ha4m", "crossing"]
    takes = unipd_takes() if {"unipd", "crossing"} & set(what) else None
    if "unipd" in what:
        unipd(takes)
    if "ha4m" in what:
        ha4m()
    if "crossing" in what:
        crossing(takes)
