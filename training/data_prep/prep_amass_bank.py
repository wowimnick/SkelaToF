"""AMASS (SMPL-X neutral, locked head, 16 betas; personal / non-commercial use) -> pose bank for SMPL-X people in the
simulator: <KJT_DATA>\\amass_bank.npz

Per kept frame:
  pose (165) SMPL-X pose; pose[:3] = the body's tilt against gravity in a y-up frame (heading removed: the simulator
             chooses the facing direction). Hands flat (zeroed) - hands are not tracked and add nothing in depth.
  shape (16) the recorded subject's body shape
  air        lowest foot point above the clip's floor (m), only for jump-like clips that are not on objects
  clip       collection/subject/clip name
  weight     sampling weight (rare limb layouts drawn more often, as in prep_mocap_bank.py)
Frames thinned to 5 fps (7.5 for fast motions); near-duplicates (no joint moved 3 cm) dropped. CMU is skipped (already
in the CMU bank).

usage: python prep_amass_bank.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import re

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_bank.npz")
MODELS = (_os.environ.get("KJT_DATA", "kjt_data") + r"\models\models_lockedhead")
JUMPY = re.compile(r"jump|hop|leap|bounc|skip|jacks|trampolin", re.I)
ONOBJ = re.compile(r"climb|ledge|box|stool|platform|step|stair|onto|over|chair|sit|table|bench|lie|lying|floor|crawl", re.I)
FAST = re.compile(r"run|jog|sprint|jump|hop|leap|kick|punch|dance|karate|box|throw|skip|jacks", re.I)
ZUP_TO_YUP = Rotation.from_euler("x", -90, degrees=True)


def tilt_only(R):
    """R (N,) Rotations in the y-up frame -> same rotations with the heading about y removed"""
    M = R.as_matrix()
    f = M @ np.array([0, 0, 1.0])
    u = M @ np.array([0, 1.0, 0])
    h = np.where(np.hypot(f[:, 0], f[:, 2]) > 0.3, np.arctan2(f[:, 0], f[:, 2]), np.arctan2(u[:, 0], u[:, 2]))
    return Rotation.from_matrix(Rotation.from_euler("y", -h[:, None]).as_matrix() @ M)


def main():
    import smplx
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False, flat_hand_mean=True).to(dev)
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "**", "*.npz"), recursive=True)
                   if not f.endswith("shape.npz") and "neutral_stagei" not in f)
    P, S, A, C, K = [], [], [], [], []
    for n, f in enumerate(files):
        try:
            z = np.load(f, allow_pickle=True)
            if "poses" not in z.files or len(z["poses"]) < 10:
                continue
            fps = float(z["mocap_frame_rate"])
        except Exception:
            continue
        name = os.path.relpath(f, ROOT).replace("\\", "/")
        step = max(1, int(round(fps / (7.5 if FAST.search(name) else 5.0))))
        poses = z["poses"].astype(np.float32)
        trans = z["trans"].astype(np.float32)
        betas = np.asarray(z["betas"], np.float32)[:16]
        # joints in the recorded (z-up) world for the foot height (jumps)
        with torch.no_grad():
            T = len(poses)
            idx = np.arange(0, T, max(1, step // 2))
            pp = torch.tensor(poses[idx], device=dev)
            o = m(global_orient=pp[:, :3], body_pose=pp[:, 3:66], betas=torch.tensor(betas, device=dev)[None].expand(len(idx), -1),
                  transl=torch.tensor(trans[idx], device=dev), left_hand_pose=torch.zeros(len(idx), 45, device=dev),
                  right_hand_pose=torch.zeros(len(idx), 45, device=dev), jaw_pose=torch.zeros(len(idx), 3, device=dev),
                  leye_pose=torch.zeros(len(idx), 3, device=dev), reye_pose=torch.zeros(len(idx), 3, device=dev),
                  expression=torch.zeros(len(idx), 10, device=dev))
            J = o.joints[:, :66].cpu().numpy()
        low = np.min(J[:, [7, 8, 10, 11, 60, 61, 62, 63, 64, 65], 2], axis=1)  # ankles, feet, toes, heels (z up)
        jumpy = bool(JUMPY.search(name)) and not ONOBJ.search(name)
        air_s = np.clip(low - np.percentile(low, 3), 0, 2.0) if jumpy else np.zeros(len(idx))
        air_s[air_s < 0.03] = 0
        air = np.interp(np.arange(T), idx, air_s)
        keep = np.arange(0, T, step)
        g = tilt_only(ZUP_TO_YUP * Rotation.from_rotvec(poses[keep, :3]))
        q = poses[keep].copy()
        q[:, :3] = g.as_rotvec()
        q[:, 66:] = 0  # jaw, eyes, hands flat
        P.append(q)
        S.append(np.repeat(betas[None], len(keep), 0))
        A.append(air[keep].astype(np.float32))
        C += [name] * len(keep)
        if n % 500 == 0:
            print(f"{n}/{len(files)} files, {sum(len(p) for p in P)} frames", flush=True)
    P, S, A = np.concatenate(P), np.concatenate(S), np.concatenate(A)
    C = np.array(C)
    # near-duplicates and rare-pose weights on body-frame joints (root at origin, tilt kept)
    with torch.no_grad():
        Jr = []
        for i in range(0, len(P), 4096):
            pp = torch.tensor(P[i:i + 4096], device=dev)
            k = len(pp)
            o = m(global_orient=pp[:, :3], body_pose=pp[:, 3:66], betas=torch.tensor(S[i:i + 4096], device=dev),
                  left_hand_pose=torch.zeros(k, 45, device=dev), right_hand_pose=torch.zeros(k, 45, device=dev),
                  jaw_pose=torch.zeros(k, 3, device=dev), leye_pose=torch.zeros(k, 3, device=dev),
                  reye_pose=torch.zeros(k, 3, device=dev), expression=torch.zeros(k, 10, device=dev))
            j = o.joints[:, :22]
            Jr.append((j - j[:, :1]).cpu().numpy())
        Jr = np.concatenate(Jr)
    keep = np.ones(len(P), bool)
    last = 0
    for i in range(1, len(P)):
        if C[i] == C[last] and abs(A[i] - A[last]) < 0.05 and np.linalg.norm(Jr[i] - Jr[last], axis=1).max() < 0.03:
            keep[i] = False
        else:
            last = i
    P, S, A, C, Jr = P[keep], S[keep], A[keep], C[keep], Jr[keep]
    # limb directions (thighs, shins, upper arms, forearms) + airborne -> k-means groups -> weight ~ 1/sqrt(size)
    L = [(1, 4), (2, 5), (4, 7), (5, 8), (16, 18), (17, 19), (18, 20), (19, 21)]
    F = [(Jr[:, b] - Jr[:, a]) / np.linalg.norm(Jr[:, b] - Jr[:, a], axis=1, keepdims=True).clip(1e-6) for a, b in L]
    X = torch.tensor(np.concatenate(F + [(A > 0.05)[:, None].astype(np.float32)], 1), device=dev)
    k = min(600, len(X) // 30)
    gen = torch.Generator(device="cpu").manual_seed(0)
    Cn = X[torch.randperm(len(X), generator=gen)[:k].to(dev)].clone()
    for _ in range(25):
        lab = torch.cdist(X, Cn).argmin(1)
        for j in range(k):
            mm = lab == j
            if mm.any():
                Cn[j] = X[mm].mean(0)
    lab = torch.cdist(X, Cn).argmin(1).cpu().numpy()
    w = 1 / np.sqrt(np.bincount(lab)[lab])
    w = np.minimum(w / w.mean(), 4.0)
    np.savez(OUT, pose=P.astype(np.float32), shape=S.astype(np.float32), air=A.astype(np.float32), clip=C,
             weight=(w / w.sum()).astype(np.float64))
    print(f"{len(P)} poses from {len(set(C))} clips -> {OUT}; in the air: {(A > 0.05).sum()} ({(A > 0.05).mean() * 100:.1f}%), "
          f"up to {A.max():.2f} m; {k} limb-layout groups")


if __name__ == "__main__":
    main()
