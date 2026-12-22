"""Our model vs the Azure Kinect Body Tracking SDK on REAL Azure Kinect recordings, scored against Xsens MVN inertial
motion capture (UNIPD-BPE, real_data/unipd_bpe, camera k01, person ~3.2-3.6 m away).

Inputs to our model: real rectified depth only (resampled to the model's pinhole camera). No IR and no empty-room
background are released, so those two channels are blank, as in the training frames where they are dropped.
Azure's skeletons were computed live on the same sensor WITH its IR.

Scoring, 12 joints both skeletons and Xsens define alike (hips, knees, ankles, shoulders, elbows, wrists):
  rigid-aligned  per frame, the best rotation + translation onto the Xsens skeleton (no scale), then mean joint error.
                 The Xsens-to-camera alignment is imperfect (heading drift, per-take calibration), so this is the
                 main, fair number: it scores pose and limb lengths, not where the suit thinks the body is.
  pelvis-aligned mean joint error after matching mid-hip points (also sensitive to the suit's heading error).
A person counts as found when a predicted mid-hip point is within 0.6 m of the suit's (the suit's position itself can
be ~0.3 m off).

usage: python unipd_eval.py <checkpoint> [<checkpoint> ...]   -> table, videos/unipd_eval.txt, viewer clips
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

import unipd_io as U
import viewer_export as ve
from model_depth import CX, CY, FX, FY, H, W, ZMAX_IN
from real_ha4m import SDK_TO_OURS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "..", "real_data", "unipd_bpe")
NAMES = ["L hip", "R hip", "L knee", "R knee", "L ankle", "R ankle", "L shoulder", "R shoulder", "L elbow", "R elbow",
         "L wrist", "R wrist"]
OURS = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]
AZ = [18, 22, 19, 23, 20, 24, 5, 12, 6, 13, 7, 14]
XS = [19, 15, 20, 16, 21, 17, 12, 8, 13, 9, 14, 10]
LEGS = slice(0, 6)
# Xsens segment origins -> our 30-joint layout (display only; face points use the head segment origin)
XS_TO_OURS = [6, 6, 6, 6, 6, 12, 8, 13, 9, 19, 15, 20, 16, 21, 17, 22, 22, 21, 18, 18, 17, 10, 14, 13, 9, 13, 9, 12, 8, 5]
VIEW_EVERY = 4
# UNIPD_BG=1: fill the background-difference channel from an empty-room estimate (k01_background.npy: per-pixel
# median depth over all takes with the person's area masked out using the suit skeleton; pixels never seen empty = 0)
USE_BG = int(os.environ.get("UNIPD_BG", 0))
LRFIX = int(os.environ.get("LRFIX", 0))  # 1: lr_fix.infer (collapsed-pair repair + left/right relabelling)
TAKES = os.environ.get("TAKES", "*")  # glob on the take name, e.g. "*1" for repetition 1 only
TAG = ("_bg" if USE_BG else "") + ("_lrfix" if LRFIX else "")  # viewer clips: every 4th frame (7.5 fps) to keep the files small


def rigid(A, B):
    """Align B onto A (rotation + translation). Returns aligned B."""
    ma, mb = A.mean(0), B.mean(0)
    u, s, vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(u @ vt))
    return (B - mb) @ (u @ D @ vt) + ma


def scores(P, G):
    """P, G (12, 3) -> rigid-aligned, pelvis-aligned, legs rigid-aligned (mm)"""
    ra = np.linalg.norm(rigid(G, P) - G, axis=1)
    pa = np.linalg.norm((P - P[:2].mean(0)) - (G - G[:2].mean(0)), axis=1)
    rl = np.linalg.norm(rigid(G[LEGS], P[LEGS]) - G[LEGS], axis=1)
    return ra.mean() * 1000, pa.mean() * 1000, rl.mean() * 1000, ra * 1000


BONE_NAMES = ["hip width", "thigh", "shin", "shoulder width", "upper arm", "forearm", "hip to shoulder"]


def bones(P):
    L = lambda a, b: np.linalg.norm(P[a] - P[b])
    return np.array([L(0, 1), (L(0, 2) + L(1, 3)) / 2, (L(2, 4) + L(3, 5)) / 2, L(6, 7), (L(6, 8) + L(7, 9)) / 2,
                     (L(8, 10) + L(9, 11)) / 2, (L(0, 6) + L(1, 7)) / 2]) * 1000


def body_frame(G):
    x = G[1] - G[0]
    x /= np.linalg.norm(x)
    y = G[6:8].mean(0) - G[0:2].mean(0)
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)])


def to_model(d, K):
    """rectified depth (mm) with intrinsics K -> metres on the model's pinhole grid (nearest neighbour)"""
    Kn = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
    mx, my = cv2.initUndistortRectifyMap(K, np.zeros(5), None, Kn, (W, H), cv2.CV_32FC1)
    D = cv2.remap(d, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 1000
    D[(D < 0.5) | (D > ZMAX_IN)] = 0
    return D


def match(people, gp, key):
    """nearest person (list of (30, 3) arrays) by mid-hip distance to gp, within 0.6 m"""
    best = None
    for i, p in enumerate(people):
        dd = np.linalg.norm(p[key].mean(0) - gp)
        if np.isfinite(dd) and dd < 0.6 and (best is None or dd < best[0]):
            best = (dd, i)
    return None if best is None else best[1]


def main(ckpts):
    torch.set_grad_enabled(False)
    models = []
    for c in ckpts:
        m, step = ve.load(c)
        models.append((os.path.basename(c), str(step), m.cuda().half().eval()))
    takes = sorted(glob.glob(os.path.join(DATA, "sbj*", "k01", f"{TAKES}.bag")))
    R = {n: dict(ra=[], pa=[], rl=[], perj=[], found=0, n=0, bones=[], bias=[], face=[], flip=[], squash=[]) for n in [m[0] for m in models] + ["azure"]}
    XB = []  # Xsens bone lengths
    per_take = []
    entries = []
    for bag in takes:
        name = os.path.basename(bag)[:-4]
        sbj = name.split("_")[0]
        B = U.read_bag(bag, every=2)
        X = U.read_mvnx(os.path.join(DATA, sbj, "xsens", name + ".mvnx"))
        Tcw = np.linalg.inv(B["T_world_cam"])
        Ds = np.stack([to_model(d, B["K"]) for d in B["depth"]])
        x = torch.zeros(len(Ds), 3, H, W)
        x[:, 0] = torch.from_numpy(Ds) / ZMAX_IN
        if USE_BG:
            bg = torch.from_numpy(np.load(os.path.join(DATA, "k01_background.npy")))[None]
            d = torch.from_numpy(Ds)
            x[:, 1] = torch.where((d > 0) & (bg > 0), (bg - d).clamp(0, 2) / 2, torch.zeros_like(d))
        preds = {}
        for mn, step, m in models:
            out = []
            for i in range(0, len(x), 4):
                if LRFIX:
                    from lr_fix import infer
                    o = infer(m, x[i:i + 4].cuda().half())
                else:
                    o = m(x[i:i + 4].cuda().half())
                sc = o["score"].float().sigmoid()
                for b in range(len(sc)):
                    keep = torch.nonzero(sc[b] > 0.5).flatten()
                    out.append(dict(j=[o["abs3d"][b, q].float().cpu().numpy() for q in keep],
                                    vis=[(o["vis"][b, q] > 0.5).int().cpu().tolist() for q in keep]))
            preds[mn] = out
        tk = {k: dict(ra=[], found=0, n=0) for k in R}
        frames = []
        for i, t in enumerate(B["t"]):
            k = int(np.argmin(np.abs(X["t"] - t)))
            if abs(X["t"][k] - t) > 0.02:
                continue
            g30 = (X["pos"][k] @ Tcw[:3, :3].T + Tcw[:3, 3])[XS_TO_OURS]
            G = (X["pos"][k] @ Tcw[:3, :3].T + Tcw[:3, 3])[XS]
            gp = G[:2].mean(0)
            ai = int(np.argmin(np.abs(B["t_azure"] - t)))
            az = [J[SDK_TO_OURS] for J in B["azure"][ai].values()] if abs(B["t_azure"][ai] - t) < 0.04 else []
            cmp = []
            XB.append(bones(G))
            for key, people in [(mn, preds[mn][i]["j"]) for mn, _, _ in models] + [("azure", az)]:
                R[key]["n"] += 1
                tk[key]["n"] += 1
                q = match(people, gp, [9, 10])
                if q is None or not np.isfinite(people[q][OURS]).all():
                    cmp.append(None)
                    continue
                ra, pa, rl, perj = scores(people[q][OURS], G)
                for kk, v in (("ra", ra), ("pa", pa), ("rl", rl)):
                    R[key][kk].append(v)
                R[key]["perj"].append(perj)
                R[key]["found"] += 1
                Pq = people[q][OURS]
                yaw = lambda Q: np.degrees(np.arctan2(*((Q[1] - Q[0]) + (Q[7] - Q[6]))[[2, 0]]))
                dy = abs((yaw(Pq) - yaw(G) + 180) % 360 - 180)
                fg = abs((yaw(G) + 180) % 360 - 180)  # 0 = facing the camera, 180 = back to the camera
                R[key]["face"].append(fg)
                R[key]["flip"].append(dy)
                R[key]["squash"].append(min(np.linalg.norm(Pq[6] - Pq[7]) / np.linalg.norm(G[6] - G[7]),
                                            np.linalg.norm(Pq[0] - Pq[1]) / np.linalg.norm(G[0] - G[1])))
                R[key]["bones"].append(bones(people[q][OURS]))
                # systematic offset per joint in a body frame (x: left hip -> right hip, y: up the spine, z: forward)
                Pa = rigid(G, people[q][OURS])
                R[key]["bias"].append(((Pa - G) @ body_frame(G).T) * 1000)
                tk[key]["found"] += 1
                tk[key]["ra"].append(ra)
                cmp.append(round(ra))
            if i % VIEW_EVERY == 0:
                mn = models[-1][0]
                pts, ir, n = ve.cloud(Ds[i], np.full_like(Ds[i], 0.55))
                frames.append(dict(
                    name=f"{name} frame {i}", n=n, pts=pts, ir=ir, gt_label="Xsens suit",
                    gt=[dict(j=ve.skel(g30), child=False)],
                    pred=[dict(j=ve.skel(p), vis=v, score=1.0) for p, v in zip(preds[mn][i]["j"], preds[mn][i]["vis"])],
                    az=[dict(j=ve.skel(a)) for a in az if np.isfinite(a).all()],
                    err_note="12 joints, rigid-aligned", err_mm=[cmp[-2]] if cmp[-2] is not None else [],
                    cmp11=[[cmp[-2], cmp[-1]]], cmp_n=12))
        per_take.append((name, {k: (np.mean(v["ra"]) if v["ra"] else np.nan, v["found"] / max(v["n"], 1)) for k, v in tk.items()}))
        path = os.path.join(HERE, "clips", f"real_unipd_{name}{TAG}.json")
        json.dump(dict(frames=frames, step=models[-1][1]), open(path, "w"))
        o_ra, a_ra = per_take[-1][1][models[-1][0]][0], per_take[-1][1]["azure"][0]
        entries.append(dict(name=f"REAL Azure Kinect + Xsens suit truth (UNIPD-BPE {name}, ~3.4 m): our model (depth only) "
                                 f"{o_ra:.0f} mm vs Azure SDK {a_ra:.0f} mm (12 joints, rigid-aligned)" + (", with background" if USE_BG else ""),
                            fps=7.5, file=f"clips/real_unipd_{name}{TAG}.json", step=models[-1][1], seq=f"real_unipd_{name}{TAG}",
                            kind="real"))
        print(name, {k: f"{v[0]:.0f} mm, found {v[1] * 100:.0f}%" for k, v in per_take[-1][1].items()}, flush=True)
    # ---- report
    lab = {m[0]: f"ours {m[0]} (step {m[1]})" for m in models}
    lab["azure"] = "Azure Kinect SDK"
    L = []
    p = L.append
    p("REAL Azure Kinect depth (UNIPD-BPE, camera k01, 2 people x 5 takes: jump, jog, squat, walk, bend; ~3.4 m), "
      "scored against Xsens inertial motion capture, 12 joints. Ours: depth only (no IR released)" + (" + empty-room background estimate" if USE_BG else "") + ". Azure: live, with IR.")
    p(f"{'':40s}{'rigid-aligned':>15s}{'legs only':>11s}{'pelvis-aligned':>16s}{'found':>8s}")
    for k, v in R.items():
        p(f"{lab[k]:40s}{np.mean(v['ra']):12.0f} mm{np.mean(v['rl']):8.0f} mm{np.mean(v['pa']):13.0f} mm"
          f"{v['found'] / max(v['n'], 1) * 100:7.0f}%")
    p("per joint, rigid-aligned (mm):")
    for k, v in R.items():
        pj = np.mean(v["perj"], 0)
        p(f"  {lab[k]:38s} " + "  ".join(f"{n} {e:.0f}" for n, e in zip(NAMES, pj)))
    p("bone lengths (mm; same 12 joints):  " + ", ".join(BONE_NAMES))
    p(f"  {'Xsens suit (truth)':38s} " + "  ".join(f"{b:.0f}" for b in np.mean(XB, 0)))
    for k in list(R):
        if R[k]["bones"]:
            p(f"  {lab[k]:38s} " + "  ".join(f"{b:.0f}" for b in np.mean(R[k]["bones"], 0)))
    p("systematic offset after alignment, body frame (mm, x = towards the right hip, y = up, z = forward):")
    for k in list(R):
        if R[k].get("bias"):
            bb = np.mean(R[k]["bias"], 0)
            p(f"  {lab[k]:38s} " + "  ".join(f"{n} ({bb[i, 0]:.0f},{bb[i, 1]:.0f},{bb[i, 2]:.0f})" for i, n in enumerate(NAMES) if i in (0, 2, 4, 6, 8, 10)))
    p("after removing each skeleton's own constant per-joint offset (joint-definition differences; same treatment for all):")
    for k in list(R):
        if R[k].get("bias"):
            Bi = np.array(R[k]["bias"])  # (N, 12, 3) residuals in the body frame, mm
            res = np.linalg.norm(Bi - Bi.mean(0, keepdims=True), axis=2)
            p(f"  {lab[k]:38s} all 12 joints {res.mean():.0f} mm, legs {res[:, :6].mean():.0f} mm, arms {res[:, 6:].mean():.0f} mm")
    p("by facing direction (truth): rigid-aligned error / front-back flipped (> 150 deg) / turned sideways (30-150) / squashed (< 60% width)")
    for k in list(R):
        if not R[k]["face"]:
            continue
        fa, fl, sq, ra = map(np.array, (R[k]["face"], R[k]["flip"], R[k]["squash"], R[k]["ra"]))
        parts = []
        for lab_, s_ in (("facing camera", fa < 45), ("side-on", (fa >= 45) & (fa < 135)), ("back to camera", fa >= 135)):
            if s_.any():
                parts.append(f"{lab_} ({s_.sum()}): {ra[s_].mean():.0f} mm / {np.mean(fl[s_] >= 150) * 100:.0f}% / "
                             f"{np.mean((fl[s_] >= 30) & (fl[s_] < 150)) * 100:.0f}% / {np.mean(sq[s_] < 0.6) * 100:.0f}%")
        p(f"  {lab[k]:38s} " + " | ".join(parts))
    p("per take, rigid-aligned (mm) / found:")
    for name, d in per_take:
        p(f"  {name:14s} " + " | ".join(f"{lab[k].split(' (')[0]} {v[0]:.0f} ({v[1] * 100:.0f}%)" for k, v in d.items()))
    txt = "\n".join(L)
    print(txt)
    os.makedirs(os.path.join(HERE, "videos"), exist_ok=True)
    open(os.path.join(HERE, "videos", f"unipd_eval{TAG}.txt"), "w").write(txt + "\n")
    json.dump(entries, open(os.path.join(HERE, "videos", f"unipd_viewer_entries{TAG}.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(HERE, "_archive", "depth_step16000.pt")])
