"""Azure Kinect Body Tracking SDK with DEPTH ONLY (as our model gets on UNIPD), on the real UNIPD test frames, scored
against the Xsens suit exactly like our model (12 joints, per-frame rigid alignment). Compared with Azure's own live
skeletons on the same frames (computed on the sensor WITH real IR).

Azure's network needs an IR image, so two depth-only variants:
  zero IR   IR image all zeros
  fake IR   brightness made from the depth alone: gain * cos(incidence) / distance^2 (no real IR information)
Each frame is fed 3 times (the tracker settles on a body over consecutive frames). CPU mode (GPU left to training).
usage: python azure_depthonly.py [n_frames=200]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys

import numpy as np
import torch

from azure_bt import AzureTracker
from model_depth import ZMAX_IN
from unipd_eval import AZ, rigid

IR_GAIN = 2500.0 * 0.5  # same gain as the simulator, mid reflectance


def fake_ir(d):
    """d (H, W) metres -> IR counts from geometry only"""
    gy, gx = np.gradient(d)
    from model_depth import FX
    n = np.stack([-gx * FX / np.maximum(d, 0.1), -gy * FX / np.maximum(d, 0.1), np.ones_like(d)], -1)
    cos = 1 / np.linalg.norm(n, axis=-1)
    ir = IR_GAIN * cos / np.maximum(d, 0.3) ** 2
    ir[d <= 0] = 0
    return ir.clip(0, 65535).astype(np.uint16)


def main(n):
    U = torch.load((_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_test.pt"), weights_only=False)
    idx = np.linspace(0, len(U["depth"]) - 1, min(n, len(U["depth"]))).astype(int)
    res = {}
    for name, irf in (("zero IR", lambda d: np.zeros(d.shape, np.uint16)), ("fake IR", fake_ir)):
        errs, found, tus = [], 0, 0
        with AzureTracker(mode="cpu") as az:
            for k, i in enumerate(idx):
                d = U["depth"][i].float().numpy() * ZMAX_IN
                D = (d * 1000).astype(np.uint16)
                IR = irf(d)
                for _ in range(3):
                    tus += 33333
                    bodies = az.track(D, IR, tus)
                g = U["truth"][i].numpy()
                best = None
                for P, _c in bodies:
                    dd = np.linalg.norm(P[[18, 22]].mean(0) - g[:2].mean(0))
                    if dd < 0.6 and (best is None or dd < best[0]):
                        best = (dd, P)
                if best is not None:
                    found += 1
                    errs.append(np.linalg.norm(rigid(g, best[1][AZ]) - g, axis=1).mean() * 1000)
                if k % 50 == 0:
                    print(f"  {name}: {k}/{len(idx)}", flush=True)
        res[name] = (np.mean(errs) if errs else float("nan"), found / len(idx))
    A = U["azure"][idx].numpy()
    ok = np.isfinite(A).all((1, 2))
    live = np.mean([np.linalg.norm(rigid(U["truth"][i].numpy(), A[j]) - U["truth"][i].numpy(), axis=1).mean() * 1000
                    for j, i in enumerate(idx) if ok[j]])
    print(f"\n{len(idx)} real UNIPD test frames, 12 joints vs Xsens suit:")
    print(f"  Azure live, real IR (recorded):  {live:5.0f} mm, found {ok.mean():.0%}")
    for k, (e, f) in res.items():
        print(f"  Azure depth only, {k:8s}:      {e:5.0f} mm, found {f:.0%}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
