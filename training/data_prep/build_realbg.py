"""Real empty-room backgrounds for compositing simulated / BEDLAM people (training). UNIPD rooms are NOT used: they
stay unseen for the real-world test.

Sources:
  HA4M training recordings (real Azure Kinect): per recording, the median depth / IR over the frames with the worker's
       area masked out (from the Kinect SDK skeleton, padded) -> one clean background per camera setup
  Azure office sample (Microsoft, empty room): raw frames (real per-frame noise), several per recording
Camera pose from the floor: RANSAC plane through the lower image (normal near "up"), giving height, pitch, roll in the
simulator's convention (Rwc = Rz(roll) Rx(pitch) diag(1,-1,1)).
-> <KJT_DATA>\\realbg.npz: depth (N, H, W) uint16 mm, ir (N, H, W) uint16 counts, cam (N, 3) [h m, pitch rad, roll rad],
   raw (N,) 1 = a single real frame (keep its noise), name (N,)
usage: python build_realbg.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import math
import os

import cv2
import numpy as np

import real_ha4m
import real_io
from depth_sim import rot_x, rot_z
from model_depth import CX, CY, FX, FY, H, W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\realbg.npz")


def floor_pose(D, g=np.random.default_rng(0)):
    """depth (H, W) m -> (h, pitch, roll) or None. RANSAC plane on the lower 60% of the image, normal pointing up."""
    v, u = np.nonzero(D[int(H * 0.4):] > 0)
    v = v + int(H * 0.4)
    if len(v) < 2000:
        return None
    sel = g.choice(len(v), min(20000, len(v)), replace=False)
    d = D[v[sel], u[sel]]
    P = np.stack([(u[sel] - CX) / FX * d, (v[sel] - CY) / FY * d, d], 1)
    cands = []
    for _ in range(600):
        a, b, c = P[g.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[1] > 0:  # camera y points down; the floor's upward normal has negative y
            n = -n
        if n[1] > -0.8:  # near-horizontal planes only
            continue
        dist = -(P - a) @ n  # signed distance above the plane
        inl = np.abs(dist) < 0.03
        if inl.mean() > 0.08:
            cands.append((float(-(a @ n)), int(inl.sum()), n))  # (camera height above it, support, normal)
    if not cands:
        return None
    # the floor is the LOWEST well-supported horizontal plane (tables / benches are higher)
    top = max(c[1] for c in cands)
    k, _, n = max((c for c in cands if c[1] > 0.3 * top), key=lambda c: abs(c[0]))
    h = abs(k)
    # find pitch / roll whose world-up maps to n in the camera frame
    up_c = n
    bestpr, err = None, 9
    for pitch in np.radians(np.arange(-10, 75, 0.5)):
        for roll in np.radians(np.arange(-15, 15.5, 0.5)):
            R = rot_z(roll) @ rot_x(pitch) @ np.diag([1, -1, 1])
            e = np.linalg.norm(R @ np.array([0, 1.0, 0]) - up_c)
            if e < err:
                bestpr, err = (pitch, roll), e
    return (h, bestpr[0], bestpr[1]) if err < 0.05 else None


def main():
    D_out, I_out, C_out, R_out, N_out = [], [], [], [], []
    # HA4M: one background per recording
    rs = real_ha4m.RealSet(os.path.join(HERE, "..", "real_data", "ha4m_train"), "cpu")
    by = {}
    for i, it in enumerate(rs.items):
        by.setdefault(it[4], []).append(i)
    for seq, idx in sorted(by.items()):
        Ds, Is = [], []
        for i in idx[:: max(1, len(idx) // 40)]:
            D, IR, sk = rs.load(i)
            m = np.ones((H, W), bool)
            if sk is not None:
                J = sk[0][real_ha4m.SDK_TO_OURS]
                z = np.clip(J[:, 2], 0.3, None)
                u, v = J[:, 0] / z * FX + CX, J[:, 1] / z * FY + CY
                pad = 0.45 * FX / np.median(z)
                y0, y1 = int(max(v.min() - pad * 1.3, 0)), int(min(v.max() + pad, H))
                x0, x1 = int(max(u.min() - pad, 0)), int(min(u.max() + pad, W))
                m[y0:y1, x0:x1] = False
            Ds.append(np.where(m & (D > 0), D, np.nan))
            Is.append(np.where(m, IR, np.nan))
        Ds, Is = np.stack(Ds), np.stack(Is)
        seen = np.isfinite(Ds).sum(0)
        with np.errstate(all="ignore"):
            bg = np.nanmedian(Ds, 0)
            bi = np.nanmedian(Is, 0)
        bg[(seen < 5) | ~np.isfinite(bg)] = 0
        bi[~np.isfinite(bi)] = 0
        pose = floor_pose(bg)
        if pose is None:
            print(f"{seq}: no floor found, skipped")
            continue
        # the worker's spot was never seen empty: fill it with the floor plane (rays that hit the floor within 6 m)
        hole = bg == 0
        hgt, pit, rol = pose
        Rwc = rot_z(rol) @ rot_x(pit) @ np.diag([1, -1, 1])
        vv, uu = np.mgrid[0:H, 0:W]
        dcam = np.stack([(uu - CX) / FX, (vv - CY) / FY, np.ones_like(uu, float)], -1)
        dw = dcam @ Rwc  # world directions (rows), z = 1 in the camera
        t = np.where(dw[..., 1] < -1e-3, hgt / -dw[..., 1], np.inf)  # depth along the optical axis to the floor
        fill = hole & (t < 6.0)
        bg = np.where(fill, t, bg)
        # the rest of the never-seen spot (above the floor horizon: wall / furniture behind the worker) and its IR:
        # fill from the surrounding pixels, so no flat black box is left for the model to learn from
        rest = hole & ~fill
        if rest.any():
            bg = cv2.inpaint(bg.astype(np.float32), rest.astype(np.uint8), 7, cv2.INPAINT_TELEA)
        bi = cv2.inpaint(bi.astype(np.float32), (hole | (bi <= 0) & (bg > 0)).astype(np.uint8), 7, cv2.INPAINT_TELEA)
        bi[bg <= 0] = 0
        D_out.append((bg * 1000).astype(np.uint16)); I_out.append(bi.astype(np.uint16))
        C_out.append(np.array(pose, np.float32)); R_out.append(0); N_out.append(f"ha4m_{seq}")
        print(f"{seq}: camera {pose[0]:.2f} m, pitch {math.degrees(pose[1]):.1f}, roll {math.degrees(pose[2]):.1f}", flush=True)
    # Azure office (empty room): raw frames
    rd = os.path.join(HERE, "..", "real_data", "azure_office_nfov", "extracted")
    if os.path.exists(os.path.join(rd, "frames.npz")):
        D, IR, _ = real_io.load(rd)
        pose = floor_pose(np.nanmedian(np.where(D > 0, D, np.nan), 0))
        if pose is not None:
            for i in np.linspace(0, len(D) - 1, 12).astype(int):
                D_out.append((D[i] * 1000).astype(np.uint16)); I_out.append(IR[i].astype(np.uint16))
                C_out.append(np.array(pose, np.float32)); R_out.append(1); N_out.append(f"office_{i}")
            print(f"office: camera {pose[0]:.2f} m, pitch {math.degrees(pose[1]):.1f}, roll {math.degrees(pose[2]):.1f}")
    np.savez_compressed(OUT, depth=np.stack(D_out), ir=np.stack(I_out), cam=np.stack(C_out), raw=np.array(R_out),
                        name=np.array(N_out))
    print(f"{len(D_out)} backgrounds -> {OUT}")


if __name__ == "__main__":
    main()
