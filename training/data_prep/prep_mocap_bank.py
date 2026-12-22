"""Fitted CMU mocap clips (cmu_mocap.py -> real_data/cmu_mocap/fit/*.npz) -> one pose bank for the simulator
(real_data/cmu_mocap/bank.npz, used with depth_sim MOCAP_P).

Per kept frame:
  pose (204): MHR pose, MHR's own global part zero; pose[3:6] = the body's tilt against gravity (axis-angle, heading
              removed: the simulator chooses the facing direction itself)
  shape (45)
  air: height of the lowest foot point above the floor (m), for jumping clips only (everything else stands on the
       floor). Recording glitches (the whole skeleton teleporting faster than 6 m/s in one frame) are removed first.
  weight: sampling weight. Poses are grouped by limb layout (thigh / shin / upper-arm / forearm directions in the
       body frame, tilt, airborne or not) and rare groups are drawn more often (weight ~ 1/sqrt(group size), capped).
Frames whose fit is worse than MAX_ERR mm are dropped; clips are thinned to 5 fps (fast clips: running, jumping,
kicking, dance: 7.5 fps or the fitted rate if lower); consecutive frames that barely changed (every joint < 3 cm) are
dropped as near-duplicates.

usage: python prep_mocap_bank.py   (uses the GPU for the body model when available)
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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMU = os.path.join(HERE, "..", "real_data", "cmu_mocap")
MAX_ERR = 40.0
_IDX = os.path.join(CMU, "_index")
DESC = {}
for line in open(os.path.join(_IDX, "list.txt"), encoding="utf-8", errors="ignore"):
    m = re.match(r"\s*(\d+_\d+)\s*\|\s*(.*)", line)
    if m:
        DESC.setdefault(m.group(1), m.group(2).strip().lower())
JUMPY = re.compile(r"jump|hop|leap|bounc|skip|jacks|trampolin")
ONOBJ = re.compile(r"climb|ledge|box|stool|platform|playground|step|stair|onto|over")
FASTW = re.compile(r"run|jog|sprint|jump|hop|leap|bounc|skip|jacks|kick|dance|ballet|cartwheel|martial|karate|box|punch")
FAST = {l.split(":")[0] for n in ("running.txt", "running2.txt") if os.path.exists(os.path.join(_IDX, n))
        for l in open(os.path.join(_IDX, n)).read().split()}
FAST |= {c for c, d in DESC.items() if FASTW.search(d)}
FAST_FPS = 7.5
# held out for previews / evaluation (never trained on): whole recordings, incl. both people of two-person takes
HOLDOUT = {"22_01", "23_01", "22_14", "23_14", "140_08", "111_06", "115_06", "64_29", "139_09", "82_05", "14_06"}
# held-out jump / raised-leg test clips (preview videos, leg_videos.py): measure the leg/jump retrain on unseen motion
HOLDOUT |= {"13_39", "16_03", "49_02", "85_01", "75_16", "05_05", "05_14", "49_18"}


def tilt_only(aa):
    R = Rotation.from_rotvec(aa).as_matrix()
    f = R @ np.array([0, 0, 1.0])  # body forward; when it points up/down (lying), use the head direction instead
    u = R @ np.array([0, 1.0, 0])
    h = np.where((np.hypot(f[:, 0], f[:, 2]) > 0.3), np.arctan2(f[:, 0], f[:, 2]), np.arctan2(u[:, 0], u[:, 2]))
    Ry = Rotation.from_euler("y", -h[:, None]).as_matrix()
    return Rotation.from_matrix(Ry @ R).as_rotvec()


def foot_air(d):
    """Lowest recorded foot point above the clip's floor, per frame (m), with one-frame teleports removed."""
    low = np.min(np.stack([d[k][:, 1] for k in ("j_lfoot", "j_rfoot", "j_ltoes", "j_rtoes")]), 0)
    fps = float(d["fps"])
    dl = np.diff(low)
    dt = np.linalg.norm(np.diff(d["trans"], axis=0), axis=1)
    gl = (np.abs(dl) * fps > 6) | (dt * fps > 6)
    dl[gl] = 0
    low = np.r_[low[0], low[0] + np.cumsum(dl)]
    air = np.clip(low - np.percentile(low, 3), 0, 2.0)
    air[air < 0.03] = 0
    return air.astype(np.float32), int(gl.sum())


def body_kp(pose, shape):
    from mhr_body import MHRBody
    from depth_sim import BODY
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = MHRBody(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(pose), 1024):
            q = pose[i:i + 1024].copy()
            q[:, :6] = 0
            out.append(b(q, shape[i:i + 1024])[1][:, BODY].cpu().numpy())
    return np.concatenate(out)


def limb_features(kp, tilt, air):
    """Body-frame unit directions of thighs, shins, upper arms, forearms (+ tilt, airborne) for grouping."""
    pel = kp[:, [9, 10]].mean(1)
    x = kp[:, 9] - kp[:, 10]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = kp[:, 29] - pel
    y -= (y * x).sum(1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    z = np.cross(x, y)
    F = []
    for a, b in ((9, 11), (10, 12), (11, 13), (12, 14), (5, 7), (6, 8), (7, 22), (8, 21)):
        v = kp[:, b] - kp[:, a]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        F.append(np.stack([(v * x).sum(1), (v * y).sum(1), (v * z).sum(1)], 1))
    return np.concatenate(F + [np.minimum(tilt, 90)[:, None] / 90, (air > 0.05)[:, None].astype(float)], 1)


def kmeans(X, k, it=25, seed=0):
    X = torch.as_tensor(X, dtype=torch.float32, device="cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(it):
        lab = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return torch.cdist(X, C).argmin(1).cpu().numpy()


P, S, A, src = [], [], [], []
nglitch, ndup = 0, 0
for f in sorted(glob.glob(os.path.join(CMU, "fit", "*.npz"))):
    name = os.path.basename(f)[:-4]
    if name in HOLDOUT:
        continue
    d = np.load(f)
    fps = float(d["fps"])
    step = max(1, int(round(fps / (FAST_FPS if name in FAST else 5))))
    desc = DESC.get(name, "")
    # clips with something to stand on (ledge, box, stool, playground) are not mid-air: the object is not simulated
    jumpy = "j_lfoot" in d.files and JUMPY.search(desc) and not ONOBJ.search(desc)
    air, ng = foot_air(d) if jumpy else (np.zeros(len(d["pose"]), np.float32), 0)
    nglitch += ng
    pose, err, air = d["pose"][::step].copy(), d["err_mm"][::step], air[::step]
    ok = err <= MAX_ERR
    pose[:, 3:6] = tilt_only(pose[:, 3:6])
    pose[:, :3] = 0
    P.append(pose[ok])
    S.append(np.repeat(d["shape"][None], ok.sum(), 0))
    A.append(air[ok])
    src += [name] * int(ok.sum())
P, S, A = np.concatenate(P).astype(np.float32), np.concatenate(S).astype(np.float32), np.concatenate(A)
src = np.array(src)
tilt = np.degrees(np.linalg.norm(P[:, 3:6], axis=1))
kp = body_kp(P, S)
# near-duplicates: consecutive kept frames of the same clip where no joint moved 3 cm (body frame, tilt ignored)
rel = kp - kp[:, [9, 10]].mean(1, keepdims=True)
keep = np.ones(len(P), bool)
last = 0
for i in range(1, len(P)):
    if src[i] == src[last] and np.abs(A[i] - A[last]) < 0.05 and np.linalg.norm(rel[i] - rel[last], axis=1).max() < 0.03:
        keep[i] = False
    else:
        last = i
ndup = int((~keep).sum())
P, S, A, src, tilt, kp = P[keep], S[keep], A[keep], src[keep], tilt[keep], kp[keep]
lab = kmeans(limb_features(kp, tilt, A), k=min(400, len(P) // 20))
size = np.bincount(lab)[lab]
w = 1 / np.sqrt(size)
w = np.minimum(w / w.mean(), 4.0)  # rare layouts up to 4x the average, never 0
W = (w / w.sum()).astype(np.float64)
np.savez(os.path.join(CMU, "bank.npz"), pose=P, shape=S, clip=src, air=A.astype(np.float32), weight=W)
jumping = A > 0.05
print(f"{len(P)} poses from {len(set(src))} clips -> bank.npz ({ndup} near-duplicate frames dropped, {nglitch} teleport "
      f"glitches removed)")
print(f"in the air (> 5 cm): {jumping.sum()} poses ({jumping.mean() * 100:.1f}%), up to {A.max():.2f} m | fast clips: "
      f"{np.isin(src, list(FAST)).sum()} poses | tilt > 45 deg: {(tilt > 45).mean() * 100:.0f}%")
print(f"rare-pose weighting: {lab.max() + 1} limb-layout groups; airborne share of draws "
      f"{W[jumping].sum() * 100:.1f}% (uniform would be {jumping.mean() * 100:.1f}%)")
