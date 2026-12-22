"""Video-style speed of our model vs the Azure Kinect Body Tracking SDK, on the same 640x576 depth + IR frames.

Frames: ../real_data/cmu_mocap/videos/<clip>_raw.npz (DUMP=1 mocap_render.py), played in order, one frame at a time
(batch 1, like a live camera). Run with the GPU otherwise idle (training paused).

Ours, end to end per frame: numpy depth/IR -> model input (CPU) -> GPU fp16 forward -> people above the score
threshold -> Kalman tracker. Also the forward pass alone.
Azure, end to end per frame: build k4a capture -> enqueue -> pop result -> read skeletons (DirectML GPU, then CPU).

usage: python bench_both.py [clip=pickup_duck_trio] [checkpoint=depth_last.pt]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys
import time

import numpy as np
import torch

from azure_bt import AzureTracker
from real_io import model_input
from temporal import Tracker
import viewer_export as ve

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fps(n, dt):
    return f"{n / dt:6.1f} fps ({dt / n * 1000:6.1f} ms/frame)"


def main(clip, ck):
    d = np.load(os.path.join(HERE, "..", "real_data", "cmu_mocap", "videos", clip + "_raw.npz"), allow_pickle=True)
    Dmm, IR = d["depth"], d["ir"]
    T = len(Dmm)
    D = Dmm.astype(np.float32) / 1000
    bg = np.median(np.where(D > 0, D, np.nan), 0)
    bg = np.nan_to_num(bg).astype(np.float32)
    print(f"{clip}: {T} frames, {torch.cuda.get_device_name(0)}")

    m, step = ve.load(ck)
    m = m.cuda().half().eval()
    N = 300
    with torch.no_grad():
        x = model_input(D[:1], IR[:1].astype(np.float32), bg).cuda().half()
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(N):
            m(x)
        torch.cuda.synchronize()
        print(f"ours (step {step}), forward pass only:      {fps(N, time.perf_counter() - t)}")
        tr = Tracker(30)
        t = time.perf_counter()
        for i in range(N):
            k = i % T
            x = model_input(D[k:k + 1], IR[k:k + 1].astype(np.float32), bg).cuda().half()
            o = m(x)
            sc = o["score"][0].float().sigmoid()
            keep = torch.nonzero(sc > 0.5).flatten().tolist()
            a3, ws = o["abs3d"][0].float().cpu().numpy(), o["w_sensor"][0].float().cpu().numpy()
            tr.step([(a3[q], ws[q]) for q in keep])
        torch.cuda.synchronize()
        print(f"ours, end to end (input + model + tracker): {fps(N, time.perf_counter() - t)}")
    del m
    torch.cuda.empty_cache()

    for mode, n in (("directml", 150), ("cpu", 20)):
        try:
            with AzureTracker(mode) as az:
                for i in range(5):
                    az.track(Dmm[i], IR[i], 100000 + i * 33333)
                t = time.perf_counter()
                for i in range(n):
                    k = (i + 5) % T
                    az.track(Dmm[k], IR[k], 100000 + (i + 5) * 33333)
                print(f"Azure SDK 1.1.2 ({mode}), end to end:      {fps(n, time.perf_counter() - t)}")
        except Exception as ex:
            print(f"Azure SDK ({mode}) failed: {ex}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main(sys.argv[1] if len(sys.argv) > 1 else "pickup_duck_trio",
         sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "depth_last.pt"))
