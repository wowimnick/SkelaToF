"""Latency of the depth model (random weights, batch 1). usage: python bench_depth.py
Times fp16 eager and, if available, fp16 TensorRT-free torch.compile is skipped (Windows). Run again on the 3050.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import time

import torch

from model_depth import OneStageDepth

CASES = [
    ("vit_small_patch16_224", (576, 640)),
    ("vit_small_patch16_224", (288, 320)),  # NFOV 2x2 binned
    ("vit_base_patch16_224", (576, 640)),
]
print(torch.cuda.get_device_name(0))
for name, size in CASES:
    m = OneStageDepth(backbone=name, pretrained=False, img_size=size).cuda().half().eval()
    x = torch.rand(1, 2, *size, device="cuda", dtype=torch.half)
    with torch.no_grad():
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(100):
            m(x)
        torch.cuda.synchronize()
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"{name} {size}: {(time.time() - t) / 100 * 1000:.1f} ms, {n:.0f}M params", flush=True)
