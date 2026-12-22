"""Azure Kinect Body Tracking SDK 1.1.2 (Microsoft's k4abt) driven from Python via ctypes, offline, no device.

Frames come from our own depth (mm) + active IR images; the tracker gets a hand-built calibration for the same pinhole
camera the simulator renders with (NFOV unbinned 640x576, FX/FY/CX/CY from model_depth, zero lens distortion), so
its 3D output is in the same camera frame as our ground truth (x right, y down, z forward).

DLLs/model: ../tools/azure_kinect/bin (unpacked from the official NuGet packages Microsoft.Azure.Kinect.Sensor 1.4.1,
Microsoft.Azure.Kinect.BodyTracking 1.1.2, Microsoft.Azure.Kinect.BodyTracking.ONNXRuntime 1.10.0).

usage:
    with AzureTracker(mode="directml") as t:
        bodies = t.track(depth_mm_uint16, ir_uint16, t_usec)   # list of (32, 3) metres + (32,) confidence
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import ctypes as C
import os

import numpy as np

from model_depth import CX, CY, FX, FY, H, W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.abspath(os.path.join(HERE, "..", "tools", "azure_kinect", "bin"))
MODES = dict(gpu=0, cpu=1, cuda=2, tensorrt=3, directml=4)


class Extr(C.Structure):
    _fields_ = [("rotation", C.c_float * 9), ("translation", C.c_float * 3)]


class Intr(C.Structure):
    _fields_ = [("type", C.c_int), ("parameter_count", C.c_uint), ("v", C.c_float * 15)]


class Cam(C.Structure):
    _fields_ = [("extrinsics", Extr), ("intrinsics", Intr), ("resolution_width", C.c_int),
                ("resolution_height", C.c_int), ("metric_radius", C.c_float)]


class Calib(C.Structure):
    _fields_ = [("depth", Cam), ("color", Cam), ("extrinsics", Extr * 4 * 4), ("depth_mode", C.c_int),
                ("color_resolution", C.c_int)]


class Config(C.Structure):
    _fields_ = [("sensor_orientation", C.c_int), ("processing_mode", C.c_int), ("gpu_device_id", C.c_int32),
                ("model_path", C.c_char_p)]


class Joint(C.Structure):
    _fields_ = [("pos", C.c_float * 3), ("quat", C.c_float * 4), ("conf", C.c_int)]


class Skeleton(C.Structure):
    _fields_ = [("joints", Joint * 32)]


def _identity(e):
    for i in range(9):
        e.rotation[i] = 1.0 if i in (0, 4, 8) else 0.0
    for i in range(3):
        e.translation[i] = 0.0


def calibration():
    c = Calib()
    for cam, (w, h) in ((c.depth, (W, H)), (c.color, (1280, 720))):
        _identity(cam.extrinsics)
        cam.intrinsics.type = 4  # Brown-Conrady
        cam.intrinsics.parameter_count = 14
        s = w / W
        p = [CX * s, CY * s, FX * s, FY * s] + [0.0] * 10 + [1.74]  # cx cy fx fy k1-k6 codx cody p2 p1 metric_radius
        for i, v in enumerate(p):
            cam.intrinsics.v[i] = v
        cam.resolution_width, cam.resolution_height, cam.metric_radius = w, h, 1.74
    for a in range(4):
        for b in range(4):
            _identity(c.extrinsics[a][b])
    c.depth_mode, c.color_resolution = 2, 1  # NFOV unbinned, 720p (colour unused)
    return c


class AzureTracker:
    def __init__(self, mode="directml", model="dnn_model_2_0_op11.onnx", smoothing=0.0):
        os.add_dll_directory(BIN)
        os.environ["PATH"] = BIN + os.pathsep + os.environ["PATH"]
        self.k4a = C.CDLL(os.path.join(BIN, "k4a.dll"))
        self.bt = C.CDLL(os.path.join(BIN, "k4abt.dll"))
        self.k4a.k4a_image_get_buffer.restype = C.POINTER(C.c_uint8)
        self.bt.k4abt_frame_get_num_bodies.restype = C.c_uint32
        self.calib = calibration()
        cfg = Config(0, MODES[mode], 0, os.path.join(BIN, model).encode())
        self.h = C.c_void_p()
        r = self.bt.k4abt_tracker_create(C.byref(self.calib), cfg, C.byref(self.h))
        if r != 0:
            raise RuntimeError(f"k4abt_tracker_create failed ({r}) in mode {mode}")
        self.bt.k4abt_tracker_set_temporal_smoothing(self.h, C.c_float(smoothing))

    def _image(self, fmt, arr, t_usec):
        img = C.c_void_p()
        if self.k4a.k4a_image_create(fmt, W, H, W * 2, C.byref(img)) != 0:
            raise RuntimeError("k4a_image_create failed")
        buf = self.k4a.k4a_image_get_buffer(img)
        C.memmove(buf, np.ascontiguousarray(arr, dtype=np.uint16).ctypes.data, W * H * 2)
        self.k4a.k4a_image_set_device_timestamp_usec(img, C.c_uint64(t_usec))
        return img

    def track(self, depth_mm, ir, t_usec):
        cap = C.c_void_p()
        self.k4a.k4a_capture_create(C.byref(cap))
        d, i = self._image(4, depth_mm, t_usec), self._image(5, ir, t_usec)  # DEPTH16, IR16
        self.k4a.k4a_capture_set_depth_image(cap, d)
        self.k4a.k4a_capture_set_ir_image(cap, i)
        r = self.bt.k4abt_tracker_enqueue_capture(self.h, cap, C.c_int32(-1))
        self.k4a.k4a_image_release(d)
        self.k4a.k4a_image_release(i)
        self.k4a.k4a_capture_release(cap)
        if r != 0:
            raise RuntimeError(f"enqueue failed ({r})")
        fr = C.c_void_p()
        if self.bt.k4abt_tracker_pop_result(self.h, C.byref(fr), C.c_int32(-1)) != 0:
            raise RuntimeError("pop failed")
        out = []
        for b in range(self.bt.k4abt_frame_get_num_bodies(fr)):
            sk = Skeleton()
            self.bt.k4abt_frame_get_body_skeleton(fr, C.c_uint32(b), C.byref(sk))
            P = np.array([list(j.pos) for j in sk.joints], np.float32) / 1000
            conf = np.array([j.conf for j in sk.joints])
            out.append((P, conf))
        self.bt.k4abt_frame_release(fr)
        return out

    def close(self):
        if self.h:
            self.bt.k4abt_tracker_shutdown(self.h)
            self.bt.k4abt_tracker_destroy(self.h)
            self.h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
