"""Analyse unipd_diag.py caches. usage: python unipd_analyze.py videos/unipd_diag_base_s16000.npz [more caches...]"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys

import numpy as np

from model_depth import CX, CY, FX, FY
from unipd_eval import NAMES, OURS, rigid

LEG, ARM = slice(0, 6), slice(6, 12)


def yaw(Q):
    v = (Q[1] - Q[0]) + (Q[7] - Q[6])
    return np.degrees(np.arctan2(v[2], v[0]))


def wrap(a):
    return (a + 180) % 360 - 180


def proj(P):
    return np.stack([P[..., 0] / P[..., 2] * FX + CX, P[..., 1] / P[..., 2] * FY + CY], -1)


def summary(path):
    Z = np.load(path, allow_pickle=True)
    has_az = bool(Z["az_found"].any())
    ok = Z["found"].astype(bool) & (Z["az_found"].astype(bool) if has_az else True)
    G, F, R, A = Z["G"][ok], Z["fused"][ok][:, OURS], Z["reg"][ok][:, OURS], Z["az"][ok]
    V, Wt, zs = Z["vis"][ok][:, OURS], Z["w"][ok][:, OURS], Z["zs_true"][ok]
    take = Z["take"][ok]
    n = len(G)
    face = np.abs(wrap(np.array([yaw(g) for g in G])))
    back = face >= 135
    print(f"\n=== {path}: {n} frames with both models matched (back to camera {back.mean() * 100:.0f}%)")

    def ra(P):
        return np.array([np.linalg.norm(rigid(G[i], P[i]) - G[i], axis=1) for i in range(n)]) * 1000
    E = {"ours final": ra(F), "ours regression only": ra(R)}
    if has_az:
        E["Azure"] = ra(A)
    print("rigid-aligned error, 12 joints (mm):    all | legs | arms | facing camera | back to camera")
    for k, e in E.items():
        print(f"  {k:24s} {e.mean():6.0f} {e[:, LEG].mean():6.0f} {e[:, ARM].mean():6.0f} {e[~back].mean():8.0f} {e[back].mean():10.0f}")
    # 2D vs depth, after aligning the mid-hip point (removes the suit's position offset; heading error remains)
    print("after matching the mid-hip point: error across the image (mm) vs along the camera ray (depth, mm)")
    for k, P in (("ours final", F), ("ours regression only", R)) + ((("Azure", A),) if has_az else ()):
        Pc = P - P[:, :2].mean(1, keepdims=True) + G[:, :2].mean(1, keepdims=True)
        dxy = np.linalg.norm((Pc - G)[..., :2], axis=-1) * 1000
        dz = np.abs((Pc - G)[..., 2]) * 1000
        print(f"  {k:24s} across {dxy.mean():5.0f} (legs {dxy[:, LEG].mean():4.0f}, arms {dxy[:, ARM].mean():4.0f}) | depth {dz.mean():5.0f} (legs {dz[:, LEG].mean():4.0f}, arms {dz[:, ARM].mean():4.0f})")
    # true visibility from the sensor: reading at the true joint pixel more than 12 cm in front of the joint = hidden
    hid = (zs > 0) & (zs < G[..., 2] - 0.12)
    vis_t = (zs > 0) & ~hid
    pv = V > 0.5
    print(f"truly hidden joints (something > 12 cm in front at the joint pixel): {hid.mean() * 100:.0f}% (legs {hid[:, LEG].mean() * 100:.0f}%, hips {hid[:, :2].mean() * 100:.0f}%)")
    print(f"  model's visibility: truly visible judged visible {pv[vis_t].mean() * 100:.0f}% | truly HIDDEN judged visible {pv[hid].mean() * 100:.0f}%")
    eF, eR = E["ours final"], E["ours regression only"]
    for lab, s in (("truly visible, judged visible", vis_t & pv), ("truly visible, judged hidden", vis_t & ~pv),
                   ("truly HIDDEN, judged visible (reads the occluder)", hid & pv), ("truly hidden, judged hidden", hid & ~pv)):
        if s.any():
            print(f"  {lab:52s} {s.mean() * 100:4.0f}% of joints | final {eF[s].mean():4.0f} mm, regression {eR[s].mean():4.0f} mm" + (f", Azure {E['Azure'][s].mean():4.0f} mm" if has_az else ""))
    # how far behind the visible surface the joint centre is: truth vs the model (joints read from the sensor)
    thick_true = (G[..., 2] - zs)
    thick_ours = (F[..., 2] - zs)
    s = vis_t & (Wt > 0.5)
    print("joint centre behind the visible surface at that pixel (mm), truth vs ours (joints read from the sensor):")
    print("  " + "  ".join(f"{NAMES[j]} {np.median(thick_true[:, j][s[:, j]]) * 1000:+.0f}/{np.median(thick_ours[:, j][s[:, j]]) * 1000:+.0f}"
                          for j in range(12) if s[:, j].sum() > 20))
    # facing
    for k, P in (("ours final", F),) + ((("Azure", A),) if has_az else ()):
        dy = np.abs(wrap(np.array([yaw(p) for p in P]) - np.array([yaw(g) for g in G])))
        sq = np.minimum(np.linalg.norm(P[:, 6] - P[:, 7], axis=1) / np.linalg.norm(G[:, 6] - G[:, 7], axis=1),
                        np.linalg.norm(P[:, 0] - P[:, 1], axis=1) / np.linalg.norm(G[:, 0] - G[:, 1], axis=1))
        print(f"  {k:12s} front/back flipped {np.mean(dy >= 150) * 100:3.0f}% (back views {np.mean(dy[back] >= 150) * 100:3.0f}%), squashed {np.mean(sq < 0.6) * 100:3.0f}%"
              f" | error when NOT flipped {E[k][dy < 150].mean():.0f} mm, when flipped {E[k][dy >= 150].mean():.0f} mm")
    # per action
    act = np.array([t.split("_")[1].rstrip("1234") for t in take])
    if has_az:
        print("per action (rigid-aligned all joints, ours / Azure):  " + "  ".join(
            f"{a} {E['ours final'][act == a].mean():.0f}/{E['Azure'][act == a].mean():.0f}" for a in sorted(set(act))))
    return E


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summary(p)
