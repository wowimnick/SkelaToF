"""Fixed real-world test set for training checks: UNIPD-BPE held-out people (subjects 1 and 2), only takes ACCEPTED by
the strict suit-alignment check (unipd_check.py), with the fitted shift / turn applied to the suit skeleton.
Per frame: model input (depth only on our pinhole grid; no IR / background released), the 12 test joints of the suit
(truth) and of the Azure Kinect SDK (live, with IR) in the camera frame. -> <KJT_DATA>\\unipd_test.pt

Each frame must also pass the per-frame checks (unipd_frames.good_frame).
usage: python prep_unipd_test.py [frames_per_take=6]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import sys

import numpy as np
import torch

from model_depth import H, W, ZMAX_IN
from real_ha4m import SDK_TO_OURS
from unipd_eval import AZ, OURS, XS, to_model
from unipd_frames import good_frame

DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_test.pt")


def main(per):
    chk = json.load(open(os.path.join(DIR, "_check.json")))
    X, G, A, names = [], [], [], []
    for name, c in sorted(chk.items()):
        if not c.get("accept") or not name.startswith(("sbj01_", "sbj02_")):
            continue
        z = np.load(os.path.join(DIR, name))
        Tcw = np.linalg.inv(z["T_world_cam"])
        t = np.array(c["shift_m"], np.float32)
        y = np.radians(c["yaw_deg"])
        Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]], np.float32)
        piv = np.array(c["pivot"], np.float32)
        ok = np.flatnonzero(np.isfinite(z["suit"][:, 0]).all((1, 2)))
        ok = [i for i in ok[np.linspace(0, len(ok) - 1, min(per * 2, len(ok))).astype(int)] if good_frame(z, c, i, XS)]
        ok = np.array(ok, int)
        for i in ok[np.linspace(0, len(ok) - 1, min(per, len(ok))).astype(int)] if len(ok) else []:
            S = (z["suit"][i, 0] - piv) @ Rz.T + piv + t  # corrected suit, world
            g = (S @ Tcw[:3, :3].T + Tcw[:3, 3])[XS]
            az = np.full((12, 3), np.nan, np.float32)
            for J in z["azure"][i]:
                if np.isfinite(J).all() and np.linalg.norm(J[[18, 22]].mean(0) - g[:2].mean(0)) < 0.6:
                    az = J[AZ]
                    break
            D = to_model(z["depth"][i], z["K"])
            X.append(torch.from_numpy(D / ZMAX_IN).half())
            G.append(g.astype(np.float32))
            A.append(az)
            names.append(f"{name[:-4]}#{i}")
        z.close()
    torch.save(dict(depth=torch.stack(X), truth=torch.tensor(np.stack(G)), azure=torch.tensor(np.stack(A)), names=names), OUT)
    print(f"{len(X)} frames from {len(set(n.split('#')[0] for n in names))} accepted takes -> {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
