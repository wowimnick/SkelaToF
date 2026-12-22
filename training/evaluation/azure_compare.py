"""Our model vs the Azure Kinect Body Tracking SDK on simulated frames with exact (mocap-driven) ground truth.

Input: ../real_data/cmu_mocap/videos/<name>_raw.npz written by `DUMP=1 mocap_render.py` (noisy depth in mm, raw active
IR, ground-truth 30 joints, our checkpoint's Kalman-tracked predictions). Azure's tracker (azure_bt.py, its default
full model, temporal smoothing 0) runs on the same depth + IR frames in sequence.

Scored on the 11 joints both skeletons define the same way (real_ha4m.SUPERVISED: nose, shoulders, elbows, wrists,
knees, ankles), 3D distance in camera space. A ground-truth person counts as found when a body's pelvis is within
0.5 m of theirs; unfound people are reported as missed, not scored.

usage: python azure_compare.py [mode]   (mode: directml (default) | cpu)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import sys
import time

import numpy as np

from azure_bt import AzureTracker
from real_ha4m import SDK_TO_OURS, SUPERVISED

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID = os.path.join(HERE, "..", "real_data", "cmu_mocap", "videos")
NAMES = ["nose", "L shoulder", "R shoulder", "L elbow", "R elbow", "L knee", "R knee", "L ankle", "R ankle",
         "R wrist", "L wrist"]  # order of SUPERVISED: 0, 5, 6, 7, 8, 11, 12, 13, 14, 21, 22


def score(gt_frames, pred_frames, pelvis_of):
    """-> (number of ground-truth person-frames, 11) errors in mm, NaN rows where that person was not found."""
    E = []
    for g, P in zip(gt_frames, pred_frames):
        g, P = np.asarray(g, np.float32).reshape(-1, 30, 3), np.asarray(P, np.float32).reshape(-1, 30, 3)
        for gp in g:
            e = np.full(len(SUPERVISED), np.nan)
            if len(P):
                d = [np.linalg.norm(pelvis_of(p) - gp[[9, 10]].mean(0)) for p in P]
                k = int(np.argmin(d))
                if d[k] <= 0.5:
                    e = np.linalg.norm(P[k][SUPERVISED] - gp[SUPERVISED], axis=1) * 1000
            E.append(e)
    return np.array(E).reshape(-1, len(SUPERVISED))


def summary(E):
    ok = ~np.isnan(E[:, 0])
    F = E[ok]
    r = lambda v: round(float(v), 1)
    return dict(found=f"{int(ok.sum())}/{len(E)}", recall=round(float(ok.mean()), 3) if len(E) else None,
                mean_mm=r(F.mean()) if len(F) else None, median_mm=r(np.median(F)) if len(F) else None,
                p90_mm=r(np.percentile(F, 90)) if len(F) else None,
                per_joint=[r(v) for v in F.mean(0)] if len(F) else None)


def to_viewer(name, gt, ours, az):
    """Add Azure's skeletons (blue in viewer3d.html) and per-person 11-joint errors (ours, Azure) to the clip."""
    path = os.path.join(HERE, "clips", f"mocap_{name}.json")
    if not os.path.exists(path):
        return
    clip = json.load(open(path))
    skel = lambda a: (np.asarray(a, np.float64) * [1, -1, 1]).round(4).tolist()  # camera frame -> y up
    mid = lambda p: p[[9, 10]].mean(0)
    for t, fr in enumerate(clip["frames"]):
        A = np.asarray(az[t], np.float32).reshape(-1, 30, 3)
        fr["az"] = [dict(j=skel(P)) for P in A]
        e_o = score([gt[t]], [ours[t]], mid)
        e_a = score([gt[t]], [A], mid)
        fr["cmp11"] = [[None if np.isnan(o[0]) else round(float(o.mean())),
                        None if np.isnan(a[0]) else round(float(a.mean()))] for o, a in zip(e_o, e_a)]
    json.dump(clip, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    idx_path = os.path.join(HERE, "viewer_extra.json")
    idx = json.load(open(idx_path))
    idx["updated"] = time.time()
    json.dump(idx, open(idx_path + ".tmp", "w"), indent=1)
    os.replace(idx_path + ".tmp", idx_path)


def main(mode):
    files = [f for f in sorted(glob.glob(os.path.join(VID, "*_raw.npz"))) if not f.endswith("_ours_raw.npz")]
    res, allE = {}, {"azure": [], "ours": []}
    for f in files:
        name = os.path.basename(f)[:-8]
        d = np.load(f, allow_pickle=True)
        gt, ours = list(d["gt"]), list(d["ours"])
        rawf = f[:-8] + "_ours_raw.npz"  # our raw per-frame output (raw_viewer.py), preferred: no smoothing
        if os.path.exists(rawf):
            ours = list(np.load(rawf, allow_pickle=True)["ours"])
        cache = f[:-8] + "_azure.npz"
        if os.path.exists(cache):
            az = list(np.load(cache, allow_pickle=True)["az"])
        else:
            az = []
            with AzureTracker(mode) as t:  # fresh tracker per video (no identity carry-over)
                for i in range(len(d["depth"])):
                    bodies = t.track(d["depth"][i], d["ir"][i], 100000 + i * 66667)
                    az.append(np.array([P[SDK_TO_OURS] for P, _ in bodies], np.float32).reshape(-1, 30, 3)
                              if bodies else np.zeros((0, 30, 3), np.float32))
            np.savez(cache, az=np.array(az + [None], dtype=object)[:-1])
        # matching point: mid-hips (for Azure its SDK hips 18/22, mapped to our slots 9/10)
        Ea, Eo = score(gt, az, lambda p: p[[9, 10]].mean(0)), score(gt, ours, lambda p: p[[9, 10]].mean(0))
        both = ~np.isnan(Ea[:, 0]) & ~np.isnan(Eo[:, 0])
        res[name] = dict(frames=len(gt), step=int(d["step"]), azure=summary(Ea), ours=summary(Eo),
                         both_found=dict(n=int(both.sum()), azure=summary(Ea[both]), ours=summary(Eo[both])))
        allE["azure"].append(Ea), allE["ours"].append(Eo)
        to_viewer(name, gt, ours, az)
        bf = res[name]["both_found"]
        print(f"{name}: all found - Azure {res[name]['azure']['mean_mm']} mm ({res[name]['azure']['found']}), "
              f"ours {res[name]['ours']['mean_mm']} mm ({res[name]['ours']['found']}) | found by both ({bf['n']}): "
              f"Azure {bf['azure']['mean_mm']}, ours {bf['ours']['mean_mm']}", flush=True)
    A, O = np.concatenate(allE["azure"]), np.concatenate(allE["ours"])
    both = ~np.isnan(A[:, 0]) & ~np.isnan(O[:, 0])
    res["ALL"] = dict(azure=summary(A), ours=summary(O))
    res["ALL_both_found"] = dict(n=int(both.sum()), azure=summary(A[both]), ours=summary(O[both]))
    res["joints"] = NAMES
    json.dump(res, open(os.path.join(VID, "azure_compare.json"), "w"), indent=1)
    a, o = res["ALL"]["azure"], res["ALL"]["ours"]
    print(f"ALL: Azure mean {a['mean_mm']} / median {a['median_mm']} / p90 {a['p90_mm']} mm, recall {a['recall']} | "
          f"ours mean {o['mean_mm']} / median {o['median_mm']} / p90 {o['p90_mm']} mm, recall {o['recall']}")
    ab, ob = res["ALL_both_found"]["azure"], res["ALL_both_found"]["ours"]
    print(f"found by both ({res['ALL_both_found']['n']}): Azure mean {ab['mean_mm']} / median {ab['median_mm']} / p90 "
          f"{ab['p90_mm']} | ours mean {ob['mean_mm']} / median {ob['median_mm']} / p90 {ob['p90_mm']}")
    print("per joint (found by both): Azure / ours")
    for j, nm in enumerate(NAMES):
        print(f"  {nm:11s} {ab['per_joint'][j]:6.1f} / {ob['per_joint'][j]:6.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "directml")
