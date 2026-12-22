"""Real Azure Kinect / Femto Bolt frames -> model input, exactly as the simulator produces it.

1. Undistort + resample to the model's pinhole intrinsics (FX, FY, CX, CY), nearest-neighbour (depth is never
   blended across edges), using the factory calibration stored in the recording.
2. Depth in metres, pixels outside [ZMIN, ZMAX] set invalid (training never sees depth beyond 6 m).
3. IR normalised per frame (model_depth.ir_input), background-difference channel 0 unless a background is given.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os

import cv2
import numpy as np
import torch

from model_depth import CX, CY, FX, FY, H, W, ZMAX_IN, ir_input

ZMIN = 0.5


def undistort_maps(calibration_json):
    cal = json.load(open(calibration_json))["CalibrationInformation"]["Cameras"]
    dc = [c for c in cal if c["Location"] == "CALIBRATION_CameraLocationD0"][0]
    p = dc["Intrinsics"]["ModelParameters"]
    sw, sh = dc["SensorWidth"], dc["SensorHeight"]
    # normalised over the 1024x1024 sensor; NFOV unbinned is the 640x576 crop at (192, 180) (Azure Kinect SDK)
    cx, cy, fx, fy = p[0] * sw - 192, p[1] * sh - 180, p[2] * sw, p[3] * sh
    k1, k2, k3, k4, k5, k6, _, _, p2, p1 = p[4:14]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    dist = np.array([k1, k2, p1, p2, k3, k4, k5, k6])
    Kn = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
    mx, my = cv2.initUndistortRectifyMap(K, dist, None, Kn, (W, H), cv2.CV_32FC1)
    return mx, my, (fx, fy, cx, cy)


def load(extracted_dir):
    """-> depth (T, H, W) metres (0 = invalid, clipped to the model range), ir (T, H, W) counts, intrinsics."""
    mx, my, k = undistort_maps(os.path.join(extracted_dir, "calibration.json"))
    fr = np.load(os.path.join(extracted_dir, "frames.npz"))
    und = lambda a: cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    D = np.stack([und(d) for d in fr["depth"]]).astype(np.float32) / 1000
    IR = np.stack([und(i) for i in fr["ir"]]).astype(np.float32)
    D[(D < ZMIN) | (D > ZMAX_IN)] = 0
    return D, IR, k


def model_input(D, IR, bg=None):
    """(T, H, W) numpy depth (m) and IR -> (T, 3, H, W) float tensor, the simulator's input format."""
    d = torch.from_numpy(D)
    ir = torch.from_numpy(IR)
    fg = torch.zeros_like(d)
    if bg is not None:
        b = torch.from_numpy(bg)[None]
        fg = torch.where((d > 0) & (b > 0), (b - d).clamp(0, 2) / 2, fg)
    return torch.stack([d / ZMAX_IN, fg, ir_input(ir, d > 0)], 1).float()
