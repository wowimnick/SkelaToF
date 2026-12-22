"""Pose categories from 30 joints (engine joint order), shared by the simulated and real pose tests."""
import numpy as np

NOSE, LSH, RSH, LEL, REL, LHIP, RHIP, LKN, RKN, LANK, RANK, RWR, LWR, NECK = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22, 29
CATS = ["normal", "squat", "t_pose", "arms_up", "arms_bent_up", "leg_up", "knee_up", "leg_side", "point_at_camera"]
TITLES = {"normal": "Normal standing / walking (baseline)", "squat": "Squat", "t_pose": "T-pose", "arms_up": "Arms straight up", "arms_bent_up": "Arms bent, hands up",
          "leg_up": "One leg raised (straight)", "knee_up": "One knee up", "leg_side": "Leg out to the side",
          "point_at_camera": "Arm pointing at the camera"}


def _n(v):
    return v / (np.linalg.norm(v) + 1e-9)


def ang(a, b, c):
    """angle at b (degrees)"""
    u, v = _n(a - b), _n(c - b)
    return float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def classify(J, up=None, cam_forward=None):
    """J (30, 3). up: world up (None: the torso's up). cam_forward: unit vector from the person towards the camera
    (None: the person's own forward, i.e. 'arm pointing forward'). -> list of matching categories"""
    pel = (J[LHIP] + J[RHIP]) / 2
    u = _n(J[NECK] - pel) if up is None else _n(np.asarray(up, float))
    r = J[RHIP] - J[LHIP]
    r = _n(r - (r @ u) * u)
    f = _n(np.cross(r, u))
    if (J[NOSE] - J[NECK]) @ f < 0:
        f = -f
    fwd = f if cam_forward is None else _n(np.asarray(cam_forward, float))
    if up is not None and ang(J[NECK], pel, pel + u) > 45:  # lying, tumbling, deep bow: not one of these poses
        return []
    el = {s: ang(J[sh], J[e], J[w]) for s, (sh, e, w) in dict(l=(LSH, LEL, LWR), r=(RSH, REL, RWR)).items()}
    kn = {s: ang(J[h], J[k], J[a]) for s, (h, k, a) in dict(l=(LHIP, LKN, LANK), r=(RHIP, RKN, RANK)).items()}
    up_arm = {s: ang(J[e], J[sh], J[sh] + u) for s, (sh, e) in dict(l=(LSH, LEL), r=(RSH, REL)).items()}
    W = dict(l=LWR, r=RWR)
    E = dict(l=LEL, r=REL)
    S = dict(l=LSH, r=RSH)
    Hh = dict(l=LHIP, r=RHIP)
    K = dict(l=LKN, r=RKN)
    A = dict(l=LANK, r=RANK)
    o = dict(l="r", r="l")
    out = []
    ank_mid = (J[LANK] + J[RANK]) / 2
    if max(kn.values()) < 105 and (pel - ank_mid) @ u < 0.42 and abs((J[LANK] - J[RANK]) @ u) < 0.15:
        out.append("squat")
    if (min(el.values()) > 145 and all(60 < up_arm[s] < 115 for s in "lr")
            and all(abs((J[W[s]] - J[S[s]]) @ u) < 0.2 for s in "lr")
            and np.linalg.norm((J[LWR] - J[RWR]) - ((J[LWR] - J[RWR]) @ u) * u) > 1.1):
        out.append("t_pose")
    if all((J[W[s]] - J[NOSE]) @ u > 0.12 for s in "lr") and min(el.values()) > 130:
        out.append("arms_up")
    if all(50 < up_arm[s] < 120 and 45 < el[s] < 130 and _n(J[W[s]] - J[E[s]]) @ u > 0.6 for s in "lr"):
        out.append("arms_bent_up")
    for s in "lr":
        if (J[A[s]] - J[A[o[s]]]) @ u > 0.35 and kn[s] > 140 and kn[o[s]] > 120 and (J[K[s]] - J[Hh[s]]) @ u < 0.05:
            out.append("leg_up")
            break
    for s in "lr":
        if (J[K[s]] - J[Hh[s]]) @ u > -0.12 and kn[s] < 125 and (J[K[o[s]]] - J[Hh[o[s]]]) @ u < -0.25:
            out.append("knee_up")
            break
    for s in "lr":
        outward = -r if s == "l" else r
        if ((J[A[s]] - J[Hh[s]]) @ outward > 0.35 and (J[A[s]] - J[A[o[s]]]) @ u > 0.08 and kn[s] > 140
                and (J[A[o[s]]] - J[Hh[o[s]]]) @ outward < 0.2):
            out.append("leg_side")
            break
    for s in "lr":
        d = J[W[s]] - J[S[s]]
        if d @ fwd > 0.45 and abs(d @ u) < 0.3 and el[s] > 140:
            out.append("point_at_camera")
            break
    if not out and min(kn.values()) > 140 and all(up_arm[s] < 60 for s in "lr"):
        out.append("normal")  # plain standing / walking, arms down: the baseline
    return out
