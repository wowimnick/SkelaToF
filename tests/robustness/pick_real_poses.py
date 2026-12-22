"""EgoBody held-out test people: each labelled person (SMPL-X fit, camera frame) -> pose categories -> 10 frames per
category from different recordings / moments, with 30 frames of real history before each.
-> <KJT_TEST_OUT>/pose_test/real_picks.json"""
import os as _os
import json, os, sys
import numpy as np
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
sys.path.insert(0, D); import _bootstrap  # noqa: E401,E402,F401

from egobody_set import EgoData, U12
import poses as PZ
from model_depth import CX, CY, FX, FY, H, W

LIMBS = [7, 8, 21, 22, 11, 12, 13, 14]  # elbows, wrists, knees, ankles


def label_ok(D, J):
    """the label's limb joints must sit on the person: in a 9x9 window around each joint's image position there is
    a depth reading within 25 cm behind / 40 cm in front of the joint (nearer = hidden by something, can't judge).
    A joint 'floating' in front of the background means the body fit is wrong there."""
    d = D.astype(np.float32) / 1000
    for j in LIMBS:
        x, y, z = J[j]
        u, v = int(round(x / z * FX + CX)), int(round(y / z * FY + CY))
        if not (4 <= u < W - 4 and 4 <= v < H - 4):
            return False
        w = d[v - 2:v + 3, u - 2:u + 3]
        w = w[w > 0]
        if len(w) == 0:
            continue
        if np.median(w) > z + 0.3:  # the surface at the joint is well behind it: the label's limb is in empty air
            return False
    return True
OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\pose_test")
picks = json.load(open(os.path.join(OUT, "real_picks.json"))) if os.path.exists(os.path.join(OUT, "real_picks.json")) else {}


def run(split):
    E = EgoData((split,))
    m = E.m
    print("test frames", E.N, "recordings", len(set(m["rec"])), flush=True)
    order = np.lexsort((m["frame"], m["view"], m["rec"]))
    pos = np.empty(E.N, int); pos[order] = np.arange(E.N)
    def history(i, n=30):
        p = pos[i]
        if p < n:
            return None
        seq = order[p - n:p + 1]
        if not (all(m["rec"][seq] == m["rec"][i]) and all(m["view"][seq] == m["view"][i])):
            return None
        if np.any(np.diff(m["frame"][seq]) > 2):
            return None
        return [int(x) for x in seq]
    # gravity per camera: median torso direction of people standing straight (both knees > 165 deg) in that view
    ups = {}
    for i in range(E.N):
        for k in range(int(m["n"][i])):
            J = m["J"][i][k]
            if PZ.ang(J[9], J[11], J[13]) > 165 and PZ.ang(J[10], J[12], J[14]) > 165:
                v = J[29] - (J[9] + J[10]) / 2
                ups.setdefault((str(m["rec"][i]), str(m["view"][i])), []).append(v / np.linalg.norm(v))
    UP = {key: np.median(np.array(v), 0) for key, v in ups.items() if len(v) > 50}
    print({k: np.round(v / np.linalg.norm(v), 2).tolist() for k, v in UP.items()}, flush=True)
    cand = {c: [] for c in PZ.CATS}
    for i in range(E.N):
        for k in range(int(m["n"][i])):
            J = m["J"][i][k]
            if not m["inside"][i][k][U12].all():
                continue
            pel = (J[9] + J[10]) / 2
            up = UP.get((str(m["rec"][i]), str(m["view"][i])))
            if up is None:
                continue
            for c in PZ.classify(J, up=up, cam_forward=-pel):
                cand[c].append((i, k))
    print({c: len(v) for c, v in cand.items()}, flush=True)
    rng = np.random.default_rng(4)
    for c, v in cand.items():
        if c == "squat":  # EgoBody has no squats: the matches are people sitting on low seats (UNIPD squats instead)
            continue
        if len(picks.get(c, [])) >= 10:
            continue
        rng.shuffle(v)
        chosen = []
        for i, k in v:
            key = (str(m["rec"][i]), str(m["view"][i]))
            if any(str(m["rec"][j]) == key[0] and abs(int(m["frame"][j]) - int(m["frame"][i])) < 45 for j, _ in chosen):
                continue  # a different moment (any camera) for each pick
            h = history(i)
            if h is None:
                continue
            chosen.append((int(i), int(k)))
            if len(chosen) == 10 - len(picks.get(c, [])):
                break
        picks.setdefault(c, []); picks[c] += [dict(split=split, i=i, k=k, rec=str(m["rec"][i]), view=str(m["view"][i]), frame=int(m["frame"][i]), hist=history(i)) for i, k in chosen][:10 - len(picks[c])]
        print(c, len(chosen), sorted(set(p["rec"] for p in picks[c])), flush=True)


for sp in ("test", "train"):
    run(sp)
json.dump(picks, open(os.path.join(OUT, "real_picks.json"), "w"))
print({c: [p['split'] for p in v].count('test') for c, v in picks.items()}, {c: len(v) for c, v in picks.items()})
