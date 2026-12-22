"""Per-frame truth check for UNIPD test frames (on top of the take-level unipd_check.py).

truth(z, c, i): the corrected Xsens skeleton of frame i (take-level shift / turn from _check.json), camera frame, (23, 3).
frame_ok(D, K, G12): every one of the 12 test joints must lie ON the person seen in depth: in a small window around its
pixel the nearest surface must not be more than TOL_BEHIND behind the joint (else the joint floats over background:
an arm / leg drawn where there is no body). Surfaces in front of the joint are fine (self-occlusion).
fit_mm / good_frame: also the two-sided body-vs-depth-points fit of the whole frame (catches limbs with no bone).
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import numpy as np

TOL_BEHIND = 0.12  # m: surface may be at most this far behind the joint centre (joints sit 3-10 cm inside the body)
WIN = 4  # +- pixels (native depth image) around the projected joint


def truth(z, c, i):
    Tcw = np.linalg.inv(z["T_world_cam"])
    t = np.array(c["shift_m"], np.float32)
    y = np.radians(c["yaw_deg"])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]], np.float32)
    piv = np.array(c["pivot"], np.float32)
    S = (z["suit"][i, 0] - piv) @ Rz.T + piv + t
    return S @ Tcw[:3, :3].T + Tcw[:3, 3]


def joint_ok(D, K, G):
    """D (h, w) depth mm, K, G (J, 3) camera metres -> (J,) bool"""
    h, w = D.shape
    ok = np.zeros(len(G), bool)
    for k, (x, y, zz) in enumerate(G):
        u, v = int(round(x / zz * K[0, 0] + K[0, 2])), int(round(y / zz * K[1, 1] + K[1, 2]))
        if not (0 <= u < w and 0 <= v < h):
            continue
        win = D[max(v - WIN, 0):v + WIN + 1, max(u - WIN, 0):u + WIN + 1].astype(np.float32) / 1000
        win = win[win > 0]
        ok[k] = len(win) > 0 and win.min() <= zz + TOL_BEHIND
    return ok


def frame_ok(D, K, G12):
    return bool(joint_ok(D, K, G12).all())


FIT_MM = 62.0  # per-frame two-sided suit-vs-depth fit (take acceptance uses 65 averaged over 8 frames)


def fit_mm(z, c, i):
    """two-sided distance (mm) between the corrected suit body and this frame's person depth points"""
    import torch
    from suit_sync import two_sided
    from unipd_align import person_points
    P = person_points(z, [i], n=700)
    if P is None:
        return float("inf")
    t = np.array(c["shift_m"], np.float32)
    y = np.radians(c["yaw_deg"])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]], np.float32)
    piv = np.array(c["pivot"], np.float32)
    S = (z["suit"][[i], 0] - piv) @ Rz.T + piv + t
    with torch.no_grad():
        return float(two_sided(torch.tensor(S), torch.tensor(P, dtype=torch.float32),
                               torch.tensor(z["T_world_cam"][:3, 3], dtype=torch.float32))[0]) * 1000


def good_frame(z, c, i, xs):
    """both checks: every test joint on the body, and the whole body fits the depth points"""
    G = truth(z, c, i)
    return frame_ok(z["depth"][i], z["K"], G[xs]) and fit_mm(z, c, i) <= FIT_MM
