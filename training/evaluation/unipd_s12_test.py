r"""Held-out multi-angle real test: subjects 1 and 2 (never trained on), EVERY accepted take-camera of every motion
(bend, point, squat, jog, throw, wave, walk, sit, ...), all 5 cameras around the person -> facing the camera, sideways
and facing AWAY are all scored. 5 fps (as downloaded), every frame with suit data.

check: the take-level suit check for subject 1-2 files not checked yet (point, sit, ... downloaded later)
       -> <KJT_DATA>\unipd\_check_s12_extra.json   (the original _check.json is not changed)
build: index (suit truth, truth check, Azure SDK skeleton, facing) -> <KJT_DATA>\unipd_s12_test.pt
       depth is read from the take files at scoring time (honest_eval.py set "subj12_angles")
usage: python unipd_s12_test.py check | build
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import re
import sys

import numpy as np
import torch

DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
EXTRA = os.path.join(DIR, "_check_s12_extra.json")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_s12_test.pt")


def checks():
    c = {k: v for k, v in json.load(open(os.path.join(DIR, "_check.json"))).items() if k.startswith(("sbj01", "sbj02"))}
    if os.path.exists(EXTRA):
        c.update(json.load(open(EXTRA)))
    return c


def check():
    from unipd_check import check as chk
    if torch.cuda.is_available():
        torch.set_default_device("cuda")
    done = checks()
    res = json.load(open(EXTRA)) if os.path.exists(EXTRA) else {}
    files = [f for f in sorted(glob.glob(os.path.join(DIR, "sbj0[12]_*__k0?.npz"))) if os.path.basename(f) not in done]
    for k, f in enumerate(files):
        try:
            with torch.enable_grad():
                r = chk(dict(np.load(f)))
        except Exception as e:
            r = dict(error=f"{type(e).__name__}: {e}")
        res[os.path.basename(f)] = r if r is not None else dict(error="too little data")
        if k % 10 == 0:
            json.dump(res, open(EXTRA, "w"), indent=0)
            print(f"{k}/{len(files)} checked, accepted {sum(bool(v.get('accept')) for v in res.values())}", flush=True)
    json.dump(res, open(EXTRA, "w"), indent=0)
    print(f"done: {sum(bool(v.get('accept')) for v in res.values())}/{len(res)} accepted", flush=True)


def facing(g12):
    """(n, 12, 3) camera frame -> (n,) 'toward' | 'side' | 'away' (torso forward vs the direction to the camera)"""
    left = g12[:, 0] - g12[:, 1]
    up = g12[:, [6, 7]].mean(1) - g12[:, [0, 1]].mean(1)
    fwd = np.cross(left, up)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    to_cam = -g12[:, [0, 1]].mean(1)
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    c = (fwd * to_cam).sum(1)
    return np.where(c > 0.5, "toward", np.where(c < -0.5, "away", "side"))


def build():
    from real_ha4m import SDK_TO_OURS
    from unipd_eval import XS
    from unipd_frames import good_frame, truth
    C = checks()
    takes = []
    for name in sorted(k for k, v in C.items() if v.get("accept")):
        z = dict(np.load(os.path.join(DIR, name)))
        c = C[name]
        idx, G12, AZ, good = [], [], [], []
        for i in range(len(z["t"])):
            if not np.isfinite(z["suit"][i, 0]).all():
                continue
            G = truth(z, c, i)
            g = G[XS].astype(np.float32)
            az = [J[SDK_TO_OURS] for J in z["azure"][i]
                  if np.isfinite(J).all() and np.linalg.norm(J[[18, 22]].mean(0) - g[:2].mean(0)) < 0.6]
            idx.append(i), G12.append(g), good.append(good_frame(z, c, i, XS))
            AZ.append(az[0].astype(np.float32) if az else np.full((30, 3), np.nan, np.float32))
        if not idx:
            continue
        G12 = np.stack(G12)
        takes.append(dict(name=name[:-4], file=name, idx=np.array(idx), g12=G12, az=np.stack(AZ), good=np.array(good),
                          facing=facing(G12), motion=re.search(r"sbj0\d_([a-z_]+?)\d*__", name).group(1)))
        print(f"{name}: {len(idx)} frames", flush=True)
    torch.save(takes, OUT)
    n = sum(len(t["idx"]) for t in takes)
    fac = np.concatenate([t["facing"] for t in takes])
    print(f"{len(takes)} take-cameras, {n} frames; facing toward {np.mean(fac == 'toward'):.0%}, side "
          f"{np.mean(fac == 'side'):.0%}, away {np.mean(fac == 'away'):.0%} -> {OUT}", flush=True)


DEPTH = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_s12_test_depth.u16")


def depth():
    """model-grid depth (mm, uint16) of every indexed frame, in index order -> DEPTH; adds tk["off"] to the index"""
    from model_depth import H, W
    from unipd_eval import to_model
    takes = torch.load(OUT, weights_only=False)
    off = 0
    with open(DEPTH + ".tmp", "wb") as fh:
        for k, tk in enumerate(takes):
            z = np.load(os.path.join(DIR, tk["file"]))
            dep, K = z["depth"], z["K"]
            for i in tk["idx"]:
                fh.write(np.round(to_model(dep[i], K) * 1000).astype(np.uint16).tobytes())
            tk["off"] = off
            off += len(tk["idx"])
            if k % 50 == 0:
                print(f"{k}/{len(takes)} take-cameras, {off} frames", flush=True)
    os.replace(DEPTH + ".tmp", DEPTH)
    torch.save(takes, OUT)
    print(f"{off} frames -> {DEPTH}", flush=True)


if __name__ == "__main__":
    dict(check=check, build=build, depth=depth)[sys.argv[1]]()
