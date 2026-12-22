"""Skeleton definition shared by the engine, the UDP output and the debug viewer.

The frame model outputs 30 joints per person (order below). Model input grid: 640 x 576 pinhole, the Femto Bolt /
Azure Kinect NFOV unbinned depth camera resampled without lens distortion.
"""
import numpy as np

H, W = 576, 640
FX, FY, CX, CY = 504.0, 504.0, 320.0, 330.0
ZMAX_IN = 6.0  # model input channel 0 = depth (m) / ZMAX_IN

JOINT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
               "left_elbow", "right_elbow", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
               "right_ankle", "left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe",
               "right_heel", "right_wrist", "left_wrist", "left_olecranon", "right_olecranon", "left_cubital",
               "right_cubital", "left_acromion", "right_acromion", "neck"]
NJ = len(JOINT_NAMES)
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 18), (16, 19), (17, 20), (21, 22),
         (23, 24), (25, 26), (27, 28)]
FLIP = list(range(NJ))  # left <-> right relabelling (for mirrored views)
for _a, _b in PAIRS:
    FLIP[_a], FLIP[_b] = _b, _a

# bones drawn in the viewers
BONES = [(29, 0), (5, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13), (10, 12),
         (12, 14), (13, 17), (13, 15), (14, 20), (14, 18), (29, 5), (29, 6)]

# body signature for the ID tracker: (joint a, joint b) segment lengths, left/right averaged
SIG_SEGMENTS = [((9, 11), (10, 12)),   # thigh
                ((11, 13), (12, 14)),  # shin
                ((5, 7), (6, 8)),      # upper arm
                ((7, 22), (8, 21)),    # forearm
                ((5, 6), None),        # shoulder width
                ((9, 10), None),       # hip width
                ((29, 9), (29, 10))]   # torso (neck to hip)
SIG_NAMES = ["thigh", "shin", "upper_arm", "forearm", "shoulders", "hips", "torso"]


def signature(P):
    """P (30, 3) metres -> (7,) segment lengths"""
    out = np.zeros(len(SIG_SEGMENTS), np.float32)
    for k, (a, b) in enumerate(SIG_SEGMENTS):
        l1 = np.linalg.norm(P[a[0]] - P[a[1]])
        out[k] = l1 if b is None else 0.5 * (l1 + np.linalg.norm(P[b[0]] - P[b[1]]))
    return out


def height(P, up):
    """approximate standing height from the segment chain (independent of pose): shin + thigh + torso + neck->head top"""
    s = signature(P)
    return float(s[1] + s[0] + s[6] + 0.25 * s[6] + 0.08)
