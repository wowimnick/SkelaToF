"""Per-frame pose conditions for the poses the model still tracks badly (2026-12-06 analysis), shared by the simulator
pose banks (body frame) and the real UNIPD frames (camera frame, so toward / away / side are relative to the camera).

conditions(kp, up, cam=False) -> dict of (N,) bool; kp (N, 30, 3) in our joint layout, up (N, 3) gravity up.
  hand above shoulder      either wrist > 5 cm above its shoulder
  pointing                 straight arm (elbow > 150 deg, reach > 85% of arm length), hand above the pelvis
  arm toward/away camera   (cam=True) reach > 75% and the arm within ~45 deg of the camera's line of sight
  arm forward/back         (cam=False) the same along the body's own forward axis (any camera view in the sim)
  across body              a wrist > 10 cm past the body midline on the other side
  crossed arms             the wrists have swapped sides (left wrist right of the right wrist, body frame)
  knee 120-150 / 90-120 / <90   the more bent knee
  foot up                  one ankle > 15 cm above the other
  side view / facing away  (cam=True) torso normal vs camera axis: 50-130 deg / > 130 deg
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import numpy as np

ARMS = ((5, 7, 22, 1), (6, 8, 21, -1))  # shoulder, elbow, wrist, side sign (left, right)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9), -1, 1)))


def knee_angle(kp):
    """(N,) the smaller (more bent) knee angle in degrees (180 = straight)"""
    l = _ang(kp[:, 9] - kp[:, 11], kp[:, 13] - kp[:, 11])
    r = _ang(kp[:, 10] - kp[:, 12], kp[:, 14] - kp[:, 12])
    return np.minimum(l, r)


def conditions(kp, up, cam=False):
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    h = lambda j: (kp[:, j] * up).sum(1)
    pel = kp[:, [9, 10]].mean(1)
    side = kp[:, 9] - kp[:, 10]  # body left
    side = side - (side * up).sum(1, keepdims=True) * up
    side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
    fwd = np.cross(side, up)
    out = {k: np.zeros(len(kp), bool) for k in ("hand above shoulder", "pointing", "across body")}
    along = np.zeros(len(kp), bool)
    for sh, el, wr, s in ARMS:
        la = np.linalg.norm(kp[:, sh] - kp[:, el], axis=1) + np.linalg.norm(kp[:, el] - kp[:, wr], axis=1)
        d = kp[:, wr] - kp[:, sh]
        reach = np.linalg.norm(d, axis=1)
        out["hand above shoulder"] |= h(wr) > h(sh) + 0.05
        elbow = _ang(kp[:, sh] - kp[:, el], kp[:, wr] - kp[:, el])
        out["pointing"] |= (elbow > 150) & (reach > 0.85 * la) & (h(wr) - (pel * up).sum(1) > 0.15)
        out["across body"] |= s * ((kp[:, wr] - pel) * side).sum(1) < -0.10
        axis = np.array([0, 0, 1.0]) if cam else fwd
        along |= (reach > 0.75 * la) & (np.abs((d * axis).sum(-1)) / (reach + 1e-9) > 0.7)
    out["arm toward/away camera" if cam else "arm forward/back"] = along
    out["crossed arms"] = ((kp[:, 22] - kp[:, 21]) * side).sum(1) < -0.03
    k = knee_angle(kp)
    out["knee 120-150"] = (k >= 120) & (k < 150)
    out["knee 90-120"] = (k >= 90) & (k < 120)
    out["knee <90"] = k < 90
    out["foot up"] = np.abs(h(13) - h(14)) > 0.15
    if cam:
        a = _ang(fwd, np.tile([0, 0, -1.0], (len(kp), 1)))  # 0 = facing the camera (camera looks along +z)
        out["side view"] = (a >= 50) & (a <= 130)
        out["facing away"] = a > 130
    return out


ORDER = ["hand above shoulder", "pointing", "arm toward/away camera", "arm forward/back", "across body", "crossed arms",
         "knee 120-150", "knee 90-120", "knee <90", "foot up", "side view", "facing away"]
