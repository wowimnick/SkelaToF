"""Store a floor plane in .kjrec headers for recordings whose floor returns no depth (EgoBody: the floor is black in
the depth image, so plane fitting on the depth finds walls and tables instead).

The floor is fitted to where people's feet are: the frame model runs on every 3rd frame, the heel and toe joints of
all confident detections are collected (camera frame, lens distortion removed), and a RANSAC plane is fitted with its
normal close to the people's average up direction (hip centre -> neck). Needs the license.

  python floor_from_feet.py [glob]      default: <KJT_DATA>/kjt_recordings/egobody_*.kjrec

Close the app/engine first: the header is rewritten in place (via a temporary file) and Windows locks open files.
"""
import os as _os
import glob
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import geometry as G  # noqa: E402
from sources import MAGIC, RecordingSource, read_header  # noqa: E402

FEET = [15, 16, 17, 18, 19, 20]  # big toe, small toe, heel (left, right)


def feet_and_up(path, fm):
    import torch
    src = RecordingSource(path)
    rm = G.Remap(src.w, src.h, src.K, src.dist, G.orientation_matrix(0))  # virtual = undistorted physical camera
    feet, ups = [], []
    for i in range(0, src.n, 3):
        dm = rm(torch.from_numpy(src.read(i)[0].astype(np.int32)).cuda())
        for P, vis, sc in fm(dm, 0.5):
            if sc < 0.6:
                continue
            feet.append(P[FEET])
            u = P[29] - (P[9] + P[10]) / 2
            ups.append(u / (np.linalg.norm(u) + 1e-9))
    src.close()
    return np.concatenate(feet), np.array(ups)


def fit(feet, up, iters=2000, thr=0.04, rng=np.random.default_rng(0)):
    up = up / np.linalg.norm(up)
    best, best_n = None, 0
    for _ in range(iters):
        s = feet[rng.choice(len(feet), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        n *= np.sign(n @ up)
        if n @ up < 0.87:  # within 30 deg of the people's up direction
            continue
        d = -n @ s[0]
        c = int((np.abs(feet @ n + d) < thr).sum())
        if c > best_n:
            best_n, best = c, (n, d)
    n, d = best
    Q = feet[np.abs(feet @ n + d) < thr]
    c = Q.mean(0)
    n2 = np.linalg.svd(Q - c)[2][2]
    n2 *= np.sign(n2 @ n)
    return n2, float(-n2 @ c), best_n / len(feet)


def set_header(path, **kw):
    hdr, off = read_header(path)
    hdr.update(kw)
    hb = json.dumps(hdr).encode()
    with open(path, "rb") as fi, open(path + ".tmp", "wb") as fo:
        fo.write(MAGIC + struct.pack("<I", len(hb)) + hb)
        fi.seek(off)
        while chunk := fi.read(1 << 24):
            fo.write(chunk)
    os.replace(path + ".tmp", path)


def main():
    import licensing as L
    from infer import FrameModel
    _, key = L.verify()
    _, files = L.open_model(os.path.join(HERE, "..", "engine", "models", "kjt_model.kjm"), key)
    fm = FrameModel(files["frame"])
    pattern = sys.argv[1] if len(sys.argv) > 1 else (_os.environ.get("KJT_DATA", "kjt_data") + "/kjt_recordings/egobody_*.kjrec")
    for path in sorted(glob.glob(pattern)):
        feet, ups = feet_and_up(path, fm)
        n, d, frac = fit(feet, ups.mean(0))
        rep = G.camera_pose_report(n, d)
        print(f"{os.path.basename(path)}: {len(feet) // 6} detections, {frac:.0%} of foot points on the plane, "
              f"camera {rep['height_m']} m high, pitch {rep['pitch_deg']}, roll {rep['roll_deg']}")
        set_header(path, floor=dict(n=n.tolist(), d=d, method="feet", support=round(frac, 3)))


if __name__ == "__main__":
    main()
