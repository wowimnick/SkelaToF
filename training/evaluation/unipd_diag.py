"""Root-cause diagnostics on real UNIPD-BPE frames (all downloaded takes, camera k01). Runs a checkpoint once per frame
and caches, for the person matched to the Xsens suit: final joints, regression-only joints, visibility, sensor-depth
weight, 2D joints, the sensor depth at the true joint pixels, truth, Azure. -> videos/unipd_diag_<variant>.npz

variants (input perturbations, to test the sim-to-real gap):
  base     real depth + empty-room background (as deployed)
  simnoise real depth with simulator-like per-pixel noise (5 mm) and 8% speckle dropout added
  smooth   real depth with a 3x3 median filter (even cleaner than the sensor)

usage: python unipd_diag.py <checkpoint> <variant> [every=3]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import sys

import cv2
import numpy as np
import torch

import unipd_io as U
import viewer_export as ve
from model_depth import CX, CY, FX, FY, H, W, ZMAX_IN
from real_ha4m import SDK_TO_OURS
from unipd_eval import DATA, OURS, XS, to_model

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(ck, variant, every):
    torch.set_grad_enabled(False)
    m, step = ve.load(ck)
    m = m.cuda().half().eval()
    bgimg = torch.from_numpy(np.load(os.path.join(DATA, "k01_background.npy")))[None]
    g = np.random.default_rng(0)
    keys = ["take", "frame", "fused", "reg", "vis", "w", "uv", "G", "zs_true", "az", "found", "az_found"]
    C = {k: [] for k in keys}
    for bag in sorted(glob.glob(os.path.join(DATA, "sbj*", "k01", "*.bag"))):
        name = os.path.basename(bag)[:-4]
        sbj = name.split("_")[0]
        B = U.read_bag(bag, every=every)
        X = U.read_mvnx(os.path.join(DATA, sbj, "xsens", name + ".mvnx"))
        Tcw = np.linalg.inv(B["T_world_cam"])
        Ds = np.stack([to_model(d, B["K"]) for d in B["depth"]])
        if variant == "simnoise":
            Ds = np.where(Ds > 0, Ds + g.normal(0, 0.005, Ds.shape).astype(np.float32), 0)
            Ds[g.random(Ds.shape) < 0.08] = 0
        elif variant == "smooth":
            Ds = np.stack([cv2.medianBlur(d, 3) for d in Ds])
        d = torch.from_numpy(Ds)
        x = torch.zeros(len(Ds), 3, H, W)
        x[:, 0] = d / ZMAX_IN
        x[:, 1] = torch.where((d > 0) & (bgimg > 0), (bgimg - d).clamp(0, 2) / 2, torch.zeros_like(d))
        for i0 in range(0, len(x), 4):
            o = m(x[i0:i0 + 4].cuda().half())
            for b in range(o["score"].shape[0]):
                i = i0 + b
                t = B["t"][i]
                k = int(np.argmin(np.abs(X["t"] - t)))
                if abs(X["t"][k] - t) > 0.02:
                    continue
                G = (X["pos"][k] @ Tcw[:3, :3].T + Tcw[:3, 3])[XS]
                gp = G[:2].mean(0)
                # sensor depth at the true joint pixels (median of a 5x5 window; 0 = no reading)
                u = np.clip((G[:, 0] / G[:, 2] * FX + CX).round().astype(int), 2, W - 3)
                v = np.clip((G[:, 1] / G[:, 2] * FY + CY).round().astype(int), 2, H - 3)
                zs = []
                for uu, vv in zip(u, v):
                    w_ = Ds[i, vv - 2:vv + 3, uu - 2:uu + 3]
                    w_ = w_[w_ > 0]
                    zs.append(np.median(w_) if len(w_) else 0.0)
                sc = o["score"][b].float().sigmoid()
                keep = torch.nonzero(sc > 0.5).flatten()
                found = False
                F, Rg = np.full((30, 3), np.nan), np.full((30, 3), np.nan)
                V, Wt, UV = np.full(30, np.nan), np.full(30, np.nan), np.full((30, 2), np.nan)
                if len(keep):
                    A = o["abs3d"][b, keep].float().cpu().numpy()
                    dd = np.linalg.norm(A[:, [9, 10]].mean(1) - gp, axis=1)
                    q = int(np.argmin(dd))
                    if dd[q] < 0.6:
                        qi = int(keep[q])
                        found = True
                        F = o["abs3d"][b, qi].float().cpu().numpy()
                        Rg = o["abs3d_reg"][b, qi].float().cpu().numpy()
                        V = o["vis"][b, qi].float().cpu().numpy()
                        Wt = o["w_sensor"][b, qi].float().cpu().numpy()
                        UV = o["kp2d"][b, qi].float().cpu().numpy()
                ai = int(np.argmin(np.abs(B["t_azure"] - t)))
                az, azf = np.full((12, 3), np.nan), False
                if abs(B["t_azure"][ai] - t) < 0.04:
                    for J in B["azure"][ai].values():
                        P = J[SDK_TO_OURS][OURS]
                        if np.isfinite(P).all() and np.linalg.norm(P[:2].mean(0) - gp) < 0.6:
                            az, azf = P, True
                            break
                for kk, val in zip(keys, [name, i, F, Rg, V, Wt, UV, G, np.array(zs), az, found, azf]):
                    C[kk].append(val)
        print(name, len(C["take"]), flush=True)
    out = os.path.join(HERE, "videos", f"unipd_diag_{variant}_s{step}.npz")
    np.savez(out, **{k: np.array(v) for k, v in C.items()})
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
