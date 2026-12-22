"""Leg-pose label of one skeleton in our 30-joint layout (any frame; uses only body-relative angles).

  "knee bent"     hip-knee-ankle angle < 135 deg on either leg
  "leg raised"    one ankle >= 25 cm higher than the other along the body axis, or a knee level with / above its hip
  "bent forward"  torso at >= 50 deg to the legs (toe touch, bend)
-> list of labels (empty = standing / walking upright with fairly straight legs), plus a score for ranking
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import numpy as np


def leg_pose(J):
    J = np.asarray(J, np.float64)
    if not np.isfinite(J[[5, 6, 9, 10, 11, 12, 13, 14, 29]]).all():
        return [], 0.0
    pel = J[[9, 10]].mean(0)
    up = J[29] - pel
    up /= np.linalg.norm(up)
    ang = lambda a, b, c: np.degrees(np.arccos(np.clip(np.dot((a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)), -1, 1)))
    knee = min(ang(J[9], J[11], J[13]), ang(J[10], J[12], J[14]))
    feet = abs((J[13] - J[14]) @ up)
    kh = max((J[11] - J[9]) @ up, (J[12] - J[10]) @ up)
    legs = pel - J[[13, 14]].mean(0)
    torso = np.degrees(np.arccos(np.clip(up @ legs / np.linalg.norm(legs), -1, 1)))
    lab = []
    if knee < 135:
        lab.append(f"knee bent {knee:.0f} deg")
    if feet > 0.25 or kh > -0.12:
        lab.append(f"leg raised ({feet * 100:.0f} cm)")
    if torso > 50:
        lab.append(f"bent forward {torso:.0f} deg")
    score = max(0, 135 - knee) / 45 + max(0, feet - 0.25) / 0.25 + max(0, kh + 0.12) / 0.2 + max(0, torso - 50) / 40
    return lab, score
