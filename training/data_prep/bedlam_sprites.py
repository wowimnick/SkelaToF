"""BEDLAM 2.0 people layers for the simulator ("sprites"), from the frames extracted by bedlam_fetch.py.

A frame is kept when every person inside the sensor's range (depth <= 6.5 m, >= 300 pixels) has a label; each label
row is matched to its person mask by where its joints project. Stored per kept frame (our sensor's pinhole grid):
  crop around the people (box y0, x0, h, w; flattened at off): depth uint16 mm (0 = not a person), pid uint8
  (k + 1 for the k-th labelled person), lum uint8,
  joints (P, 30, 3) camera metres (SMPL-X joints in our layout), cam (height m, pitch deg down, roll deg).
The simulator builds a room around a camera with the same height / pitch / roll, so floor contact, perspective and
the people's own occlusions are exact, then lays these pixels over the room with a depth test.
-> <KJT_DATA>\\bedlam2\\sprites\\<job>.npz

usage: python bedlam_sprites.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import sqlite3

import numpy as np

from bedlam_labels import Labels
from model_depth import CX, CY, FX, FY, H, W

FR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\bedlam2\frames")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\bedlam2\sprites")
DB = (_os.environ.get("KJT_DATA", "kjt_data") + r"\bedlam2\bedlam2.sqlite")
MIN_PX = 300


def main():
    os.makedirs(OUT, exist_ok=True)
    db = sqlite3.connect(DB)
    for job in sorted(d for d in os.listdir(FR) if os.path.isdir(os.path.join(FR, d))):
        out = os.path.join(OUT, job + ".npz")
        files = sorted(glob.glob(os.path.join(FR, job, "seq_*.npz")))
        if os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(f) for f in files):
            continue
        cams = {r[0][:-4]: (r[1] / 100.0, r[2], r[3]) for r in db.execute(
            "select name, height_above_ground, pitch, roll from gt_camera where renderjob = ? and image_id % 5 = 0", (job,))}
        L = Labels(job)
        keep = dict(depth=[], pid=[], lum=[], joints=[], cam=[], name=[], box=[], off=[])  # crops, flattened
        off = 0
        n_frames = n_bad = 0
        for f in files:
            seq = os.path.basename(f)[:-4]
            zf = np.load(f)
            z = {kk: zf[kk] for kk in ("frame", "depth", "actor", "lum")}  # read each array once (npz re-reads per access)
            zf.close()
            for k in range(len(z["frame"])):
                n_frames += 1
                fr = int(z["frame"][k])
                name = f"{seq}_{fr:04d}"
                if name not in cams:
                    continue
                D, A = z["depth"][k], z["actor"][k]
                J = L.people(seq, fr)
                inrange = (D > 0) & (A > 0)
                ids, cnt = np.unique(A[inrange], return_counts=True)
                big = set(ids[cnt >= MIN_PX].tolist())
                if not big:
                    continue
                # match each label to the actor mask its torso joints land on
                lab_actor = {}
                for p, j in enumerate(J):
                    if not (0.5 < j[[9, 10, 5, 6], 2].mean() < 6.5):
                        continue
                    u = np.clip((j[:, 0] / np.clip(j[:, 2], 0.1, None) * FX + CX).round().astype(int), 0, W - 1)
                    v = np.clip((j[:, 1] / np.clip(j[:, 2], 0.1, None) * FY + CY).round().astype(int), 0, H - 1)
                    hit = A[v[[5, 6, 9, 10, 29]], u[[5, 6, 9, 10, 29]]]
                    hit = hit[hit > 0]
                    if len(hit):
                        a = int(np.bincount(hit).argmax())
                        lab_actor.setdefault(a, p)
                if not big.issubset(lab_actor.keys()):  # an unlabelled person in range: skip the frame
                    n_bad += 1
                    continue
                pid = np.zeros_like(A)
                Js = []
                for q, (a, p) in enumerate(sorted(lab_actor.items(), key=lambda t: t[1])):
                    if a in big:
                        pid[(A == a) & inrange] = len(Js) + 1
                        Js.append(J[p])
                if not Js or len(Js) > 8:
                    continue
                ys, xs = np.nonzero(pid)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                pc = pid[y0:y1, x0:x1].astype(np.uint8)
                keep["depth"].append(np.where(pc > 0, D[y0:y1, x0:x1], 0).astype(np.uint16).ravel())
                keep["pid"].append(pc.ravel())
                keep["lum"].append(np.where(pc > 0, z["lum"][k][y0:y1, x0:x1], 0).astype(np.uint8).ravel())
                keep["box"].append(np.array([y0, x0, y1 - y0, x1 - x0], np.int32))
                keep["off"].append(off)
                off += pc.size
                Jp = np.full((8, 30, 3), np.nan, np.float32)
                Jp[:len(Js)] = np.stack(Js)
                keep["joints"].append(Jp)
                keep["cam"].append(np.array(cams[name], np.float32))
                keep["name"].append(name)
            del z
        if keep["depth"]:
            flat = {k: np.concatenate(keep[k]) for k in ("depth", "pid", "lum")}
            rest = {k: np.array(keep[k]) for k in ("joints", "cam", "name", "box", "off")}
            np.savez_compressed(out, **flat, **rest)
        print(f"{job}: {len(keep['depth'])} of {n_frames} frames kept ({n_bad} skipped for an unlabelled person in range)",
              flush=True)


if __name__ == "__main__":
    main()
