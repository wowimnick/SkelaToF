r"""Frame sources: recordings (.kjrec) and the live sensor (Azure Kinect, or Femto Bolt through Orbbec's K4A wrapper).

.kjrec: b"KJREC001" | u32 header length | header JSON | frames. The header holds name, fps, w, h, n, has_ir, K (3x3),
dist (8 rational Brown-Conrady coefficients or null), note. Each frame is depth uint16 mm (h*w), followed by IR uint16
(h*w) when has_ir. Read memory-mapped.
"""
import ctypes as C
import json
import os
import struct
import threading
import time

import numpy as np

MAGIC = b"KJREC001"


def write_kjrec(path, name, fps, depth, ir=None, K=None, dist=None, note="", extra=None):
    """depth (n, h, w) uint16 mm, ir (n, h, w) uint16 or None"""
    n, h, w = depth.shape
    hdr = dict(name=name, fps=float(fps), w=w, h=h, n=n, has_ir=ir is not None,
               K=np.asarray(K, float).tolist(), dist=None if dist is None else np.asarray(dist, float).tolist(),
               note=note, **(extra or {}))
    hb = json.dumps(hdr).encode()
    with open(path + ".tmp", "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(hb)) + hb)
        for i in range(n):
            f.write(np.ascontiguousarray(depth[i], np.uint16).tobytes())
            if ir is not None:
                f.write(np.ascontiguousarray(ir[i], np.uint16).tobytes())
    os.replace(path + ".tmp", path)


def read_header(path):
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError("not a .kjrec recording")
        hl = struct.unpack("<I", f.read(4))[0]
        return json.loads(f.read(hl)), 12 + hl


class RecordingSource:
    kind = "recording"

    def __init__(self, path):
        self.path = path = os.path.normpath(path)
        self.hdr, off = read_header(path)
        h, w, n = self.hdr["h"], self.hdr["w"], self.hdr["n"]
        per = 2 if self.hdr["has_ir"] else 1
        self.mm = np.memmap(path, np.uint16, "r", offset=off, shape=(n, per, h, w))
        self.n, self.fps = n, self.hdr["fps"]
        self.K = np.array(self.hdr["K"])
        self.dist = None if self.hdr.get("dist") is None else np.array(self.hdr["dist"])
        self.w, self.h, self.has_ir = w, h, self.hdr["has_ir"]
        self.name = self.hdr["name"]
        self.pos = 0

    def read(self, i):
        f = self.mm[i % self.n]
        return np.asarray(f[0]), (np.asarray(f[1]) if self.has_ir else None)

    def info(self):
        return dict(kind=self.kind, name=self.name, path=self.path, frames=self.n, fps=self.fps, has_ir=self.has_ir,
                    w=self.w, h=self.h, note=self.hdr.get("note", ""))

    def close(self):
        del self.mm


# --------------------------------------------------------------------------------------------------------------------
# live: k4a.dll (Azure Kinect SDK 1.4.x, or Orbbec's K4A wrapper for the Femto Bolt, same API)

class _Cfg(C.Structure):
    _fields_ = [("color_format", C.c_int), ("color_resolution", C.c_int), ("depth_mode", C.c_int),
                ("camera_fps", C.c_int), ("synchronized_images_only", C.c_bool),
                ("depth_delay_off_color_usec", C.c_int32), ("wired_sync_mode", C.c_int),
                ("subordinate_delay_off_master_usec", C.c_uint32), ("disable_streaming_indicator", C.c_bool)]


K4A_DEPTH_MODE_NFOV_UNBINNED, K4A_FPS_30, K4A_COLOR_RES_OFF, K4A_FORMAT_MJPG = 2, 2, 0, 0
# k4a_calibration_t: depth camera (128 bytes), colour camera (128), extrinsics[4][4] (48 bytes each: 9 floats rotation
# row-major + 3 floats translation mm; [source][target], DEPTH 0, COLOR 1, GYRO 2, ACCEL 3)
_EXTR_ACCEL_TO_DEPTH = 256 + (3 * 4 + 0) * 48


class _F3(C.Structure):
    _fields_ = [("x", C.c_float), ("y", C.c_float), ("z", C.c_float)]


class _Imu(C.Structure):
    _fields_ = [("temperature", C.c_float), ("acc", _F3), ("acc_ts", C.c_uint64), ("gyro", _F3), ("gyro_ts", C.c_uint64)]


def gravity_up(acc_mean, R_accel_to_depth, hint):
    """mean accelerometer reading (accelerometer frame; at rest it measures the reaction to gravity, i.e. up) -> unit up
    vector in the depth camera frame, or None when it disagrees with the mounting setting by more than 60 deg (wrong
    axis convention or the sensor is moving). The sign is taken from the mounting hint, so an unexpected sign
    convention of a K4A implementation cannot flip the floor."""
    a = np.asarray(acc_mean, float)
    if not np.isfinite(a).all() or not 7.0 < np.linalg.norm(a) < 12.5:
        return None
    u = np.asarray(R_accel_to_depth, float) @ (a / np.linalg.norm(a))
    u = u * np.sign(u @ hint) if u @ hint != 0 else u
    return u if u @ hint > 0.5 else None


class LiveSource:
    """depth + IR at 30 fps, NFOV unbinned 640 x 576. Runs a capture thread; read() returns the newest frame."""
    kind = "live"

    def __init__(self, dll_dir):
        self.dll_dir = dll_dir
        self.closed = False
        os.add_dll_directory(dll_dir)
        ob = os.path.join(dll_dir, "OrbbecSDK.dll")
        if os.path.exists(ob):
            # Orbbec's K4A wrapper (Femto Bolt): its SDK looks for the "extensions" folder (depth engine, filters)
            # relative to the working directory, which is the engine folder here, so point it there explicitly
            # before the first k4a call creates the SDK context
            sdk = C.CDLL(ob)
            sdk.ob_set_extensions_directory.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]
            err = C.c_void_p()
            sdk.ob_set_extensions_directory(os.path.join(dll_dir, "extensions").encode("utf-8"), C.byref(err))
            if err.value:
                raise RuntimeError("the Orbbec sensor library could not find its extensions folder")
        self.k = C.CDLL(os.path.join(dll_dir, "k4a.dll"))
        k = self.k
        k.k4a_device_get_installed_count.restype = C.c_uint32
        if k.k4a_device_get_installed_count() == 0:
            raise RuntimeError("no Azure Kinect / Femto Bolt sensor connected")
        self.dev = C.c_void_p()
        if k.k4a_device_open(0, C.byref(self.dev)) != 0:
            raise RuntimeError("could not open the sensor (in use by another program?)")
        # calibration: k4a_calibration_t starts with the depth camera: extrinsics (12 floats), intrinsics type (int),
        # parameter count (uint), 15 parameters, resolution w / h (int), metric radius (float)
        buf = (C.c_ubyte * 4096)()
        if k.k4a_device_get_calibration(self.dev, K4A_DEPTH_MODE_NFOV_UNBINNED, K4A_COLOR_RES_OFF, buf) != 0:
            raise RuntimeError("could not read the sensor calibration")
        raw = bytes(buf)
        self.R_acc = np.array(struct.unpack_from("<9f", raw, _EXTR_ACCEL_TO_DEPTH), float).reshape(3, 3)
        p = struct.unpack_from("<15f", raw, 48 + 8)
        self.w, self.h = struct.unpack_from("<2i", raw, 48 + 8 + 60)
        cx, cy, fx, fy, k1, k2, k3, k4, k5, k6, _, _, p2, p1, _ = p
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        self.dist = np.array([k1, k2, p1, p2, k3, k4, k5, k6])
        sn = C.create_string_buffer(64)
        size = C.c_size_t(64)
        k.k4a_device_get_serialnum(self.dev, sn, C.byref(size))
        self.serial = sn.value.decode(errors="ignore")
        cfg = _Cfg(K4A_FORMAT_MJPG, K4A_COLOR_RES_OFF, K4A_DEPTH_MODE_NFOV_UNBINNED, K4A_FPS_30, False, 0, 0, 0, False)
        if k.k4a_device_start_cameras(self.dev, C.byref(cfg)) != 0:
            raise RuntimeError("could not start the depth camera")
        for f in ("k4a_capture_get_depth_image", "k4a_capture_get_ir_image", "k4a_image_get_buffer"):
            getattr(k, f).restype = C.c_void_p
        k.k4a_image_get_width_pixels.restype = C.c_int
        k.k4a_image_get_height_pixels.restype = C.c_int
        k.k4a_image_get_stride_bytes.restype = C.c_int
        k.k4a_image_get_device_timestamp_usec.restype = C.c_uint64
        self.n, self.fps, self.has_ir, self.name = 0, 30.0, True, f"Live sensor {self.serial}"
        self.latest, self.count, self.drops = None, 0, 0
        self.last_frame_t = time.perf_counter()  # when the newest frame arrived (to notice an unplugged sensor)
        # accelerometer (gravity direction for the floor); optional: without it the floor comes from depth / people
        self.imu_ok, self.acc_mean, self.acc_n = False, np.zeros(3), 0
        try:
            if np.isfinite(self.R_acc).all() and abs(np.linalg.det(self.R_acc) - 1) < 0.05:
                self.imu_ok = k.k4a_device_start_imu(self.dev) == 0
        except Exception:
            self.imu_ok = False
        self.cv = threading.Condition()
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _image(self, img):
        k = self.k
        w, h, s = k.k4a_image_get_width_pixels(img), k.k4a_image_get_height_pixels(img), k.k4a_image_get_stride_bytes(img)
        a = np.ctypeslib.as_array(C.cast(k.k4a_image_get_buffer(img), C.POINTER(C.c_uint16)), shape=(h, s // 2))
        return a[:, :w].copy()

    def _loop(self):
        k = self.k
        while self.running:
            cap = C.c_void_p()
            r = k.k4a_device_get_capture(self.dev, C.byref(cap), 1000)
            if r == 1:  # failed (unplugged / USB error): do not spin
                time.sleep(0.1)
            if r != 0:
                continue
            d = k.k4a_capture_get_depth_image(cap)
            ir = k.k4a_capture_get_ir_image(cap)
            if d and ir:
                ts = k.k4a_image_get_device_timestamp_usec(C.c_void_p(d))
                frame = (self._image(C.c_void_p(d)), self._image(C.c_void_p(ir)), ts, time.perf_counter())
                with self.cv:
                    if self.latest is not None:
                        self.drops += 1
                    self.latest = frame
                    self.count += 1
                    self.last_frame_t = frame[3]
                    self.cv.notify()
            if d:
                k.k4a_image_release(C.c_void_p(d))
            if ir:
                k.k4a_image_release(C.c_void_p(ir))
            k.k4a_capture_release(cap)
            if self.imu_ok:  # drain the IMU queue (~1.6 kHz) without waiting; keep a running sum of recent readings
                s = _Imu()
                try:
                    while k.k4a_device_get_imu_sample(self.dev, C.byref(s), 0) == 0:
                        a = np.array([s.acc.x, s.acc.y, s.acc.z])
                        w = max(1.0 / (self.acc_n + 1), 1.0 / 2000)  # running mean, then ~1 s exponential average
                        self.acc_mean = a if self.acc_n == 0 else (1 - w) * self.acc_mean + w * a
                        self.acc_n += 1
                except Exception:
                    self.imu_ok = False

    def gravity_up(self, hint):
        """up direction in the depth camera frame from the accelerometer (needs ~0.2 s of readings), or None"""
        # (k4a_device_get_imu_sample is only called from the capture thread; acc_mean is replaced atomically)
        if not self.imu_ok or self.acc_n < 300:
            return None
        return gravity_up(self.acc_mean, self.R_acc, np.asarray(hint, float))

    def wait(self, timeout=1.0):
        """newest (depth, ir, device_ts_us, host_time) or None"""
        with self.cv:
            if self.latest is None:
                self.cv.wait(timeout)
            f, self.latest = self.latest, None
            if f is not None:
                self.drops = max(0, self.drops)
            return f

    def info(self):
        return dict(kind=self.kind, name=self.name, serial=self.serial, fps=self.fps, has_ir=True, w=self.w, h=self.h,
                    frames=0, captured=self.count)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.running = False
        self.t.join(timeout=2)
        if self.imu_ok:
            self.k.k4a_device_stop_imu(self.dev)
        self.k.k4a_device_stop_cameras(self.dev)
        self.k.k4a_device_close(self.dev)
