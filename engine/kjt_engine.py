r"""SkelaToF tracking engine: source -> GPU remap -> frame model (TensorRT) -> world -> ID tracker -> temporal net -> UDP.

Control: TCP 127.0.0.1:47800, one JSON object per line. Request {"id": n, "cmd": "...", "args": {...}} -> response
{"id": n, "ok": true, "result": ...} or {"id": n, "ok": false, "error": "..."}. Events pushed to every client:
{"event": "stats", ...} twice a second, {"event": "log", "msg": ...}, {"event": "state", ...} on changes.
Preview for the UI: shared memory "KJT_Preview_v1" (see shm.py).
Output: UDP JSON datagrams (DESIGN.md section 5) to config output.host:output.port.

usage: python kjt_engine.py [--port 47800] [--open <recording.kjrec>] [--play]
"""
import argparse
import glob
import hashlib
import json
import math
import os
import socket
import socketserver
import sys
import threading
import time
import traceback
from collections import deque

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geometry as G  # noqa: E402
import licensing as L  # noqa: E402
from infer import FrameModel, TemporalModel, build_engine, gpu_tag, ir_input, make_temporal_input  # noqa: E402
from shm import PreviewWriter  # noqa: E402
from skeleton import CX, CY, FLIP, FX, FY, H, JOINT_NAMES, W  # noqa: E402
from sources import LiveSource, RecordingSource, read_header  # noqa: E402
from tracker import Tracker  # noqa: E402

VERSION = "0.1.0"
CONFIG_PATH = os.path.join(L.DATA_DIR, "config.json")
MODEL_PATH = os.path.join(HERE, "models", "kjt_model.kjm")
# sensor library: Orbbec's K4A wrapper (Femto Bolt; same API as the Azure Kinect SDK). Installed: <app>\sensor
K4A_DIR = next((d for d in (os.path.join(HERE, "..", "sensor"), os.path.join(HERE, "..", "third_party", "orbbec_k4a_wrapper", "bin"))
                if os.path.exists(os.path.join(d, "k4a.dll"))), os.path.join(HERE, "..", "sensor"))  # installed, dev
K4A_DIR = os.path.abspath(K4A_DIR)

DEFAULT_CONFIG = {
    "sensor": {"rotate": 0, "flip_h": False, "flip_v": False, "min_depth_m": 0.5, "max_depth_m": 6.0, "use_ir": True},
    "calibration": {"floor": None, "floor_shift_m": 0.0, "yaw_deg": 0.0, "offset": [0.0, 0.0, 0.0], "auto_floor": True,
                    "play_area": {"enabled": False, "min_z": 0.8, "max_z": 5.5, "half_width": 3.0, "center_x": 0.0},
                    "background": False},
    "tracking": {"enabled": True, "det_thr": 0.35, "hi_thr": 0.6, "max_people": 6, "temporal": True,
                 "reid_seconds": 30.0, "crossing_distance": 0.7, "confirm_frames": 5},
    "background": {"enabled": True},  # use the empty-room capture (model input channel 1) when one exists
    "output": {"enabled": True, "host": "127.0.0.1", "port": 9100, "mirror": False, "send_names_every": 30},
    "playback": {"loop": True, "speed": 1.0},
    "last_source": None,  # "live": the sensor was in use, so the engine reconnects to it by itself when it starts
    "recordings_dirs": [os.path.abspath(os.path.join(HERE, "..", "recordings"))] +
                       ([os.path.join(os.environ["KJT_DATA"], "kjt_recordings")] if os.environ.get("KJT_DATA") else []),
}


def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


class Timings:
    STAGES = ["capture", "upload_remap", "model", "world", "tracker", "temporal", "output", "preview", "total"]

    def __init__(self, n=300):
        self.d = {s: deque(maxlen=n) for s in self.STAGES}
        self.frames = deque(maxlen=n)

    def add(self, **kw):
        for k, v in kw.items():
            self.d[k].append(v * 1000)

    def summary(self):
        out = {}
        for k, v in self.d.items():
            if v:
                a = np.array(v)
                out[k] = dict(mean=round(float(a.mean()), 3), p50=round(float(np.percentile(a, 50)), 3),
                              p99=round(float(np.percentile(a, 99)), 3), max=round(float(a.max()), 3))
        f = list(self.frames)
        fps = (len(f) - 1) / (f[-1] - f[0]) if len(f) > 2 and f[-1] > f[0] else 0.0
        return out, fps


class Engine:
    def __init__(self, port=47800):
        self.cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if os.path.exists(CONFIG_PATH):
            try:
                deep_update(self.cfg, json.load(open(CONFIG_PATH)))
            except Exception:
                pass
        self.lock = threading.RLock()
        self.clients = []
        self.log_lines = deque(maxlen=500)
        self.source = None
        self.playing = False
        self.pos = 0
        self.frame_no = 0
        self.seek_to = None
        self.step_once = False
        self.license, self.license_error = None, None
        self.frame_model = self.temporal_model = None
        self.model_info = None
        self.model_status = None
        self.pending_models = None
        self.tracker = None
        self.timings = Timings()
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.packets = 0
        self.people_now = 0
        self.preview = PreviewWriter(port)
        self.sensor_lost, self.reconnect_t = False, 0.0
        self.want_live = self.cfg.get("last_source") == "live"  # reopen the sensor at start (waits until it is there)
        self.waiting_logged = False
        self.remap = self.remap_ir = None
        self.floor_auto = None
        self.people_floor, self.people_tried = G.PeopleFloor(), 0  # where people stand, for the automatic floor
        self.bg = None  # empty-room depth on the model grid (H, W) float32 metres, CUDA; 0 = unknown
        self.bg_info = None
        self.bg_collect = None
        self.running = True
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
        self.load_license()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    # ---------------------------------------------------------------------------------------------------------------
    def log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg
        self.log_lines.append(line)
        try:  # the engine outlives the UI that started it: stdout may be a dead pipe
            print(line, flush=True)
        except (OSError, ValueError):
            pass
        try:
            with open(os.path.join(L.DATA_DIR, "engine.log"), "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d ") + line + os.linesep)
        except OSError:
            pass
        self.broadcast(dict(event="log", msg=line))

    def broadcast(self, obj):
        data = (json.dumps(obj) + "\n").encode()
        for c in list(self.clients):
            try:
                c.send(data)
            except Exception:
                pass

    def save_config(self):
        os.makedirs(L.DATA_DIR, exist_ok=True)
        json.dump(self.cfg, open(CONFIG_PATH + ".tmp", "w"), indent=1)
        os.replace(CONFIG_PATH + ".tmp", CONFIG_PATH)

    # ---------------------------------------------------------------------------------------------------------------
    def load_license(self):
        """verify the license, then decrypt + load the models (in memory). Without it: no model, no tracking.
        The package holds TensorRT engines built for the vendor's GPU plus the model graphs (ONNX); on another GPU (or
        TensorRT version) the engines are rebuilt once from the graphs and kept, encrypted with the model key, in
        %LOCALAPPDATA%\KJT\models. That build runs in the background (1-3 minutes); tracking starts when it is done."""
        self.frame_model = self.temporal_model = None
        self.model_status = None
        try:
            info, key = L.verify()
        except L.LicenseError as e:
            self.license, self.license_error = None, str(e)
            self.log(f"license: {e}; tracking disabled")
            return False
        try:
            header, files = L.open_model(MODEL_PATH, key)
        except FileNotFoundError:
            self.license, self.license_error = info, "model package kjt_model.kjm is missing"
            self.log(self.license_error)
            return False
        except L.LicenseError as e:
            self.license, self.license_error = info, str(e)
            self.log(self.license_error)
            return False
        self.license = info
        tag = gpu_tag()
        force = os.environ.get("KJT_FORCE_GPU_BUILD") == "1"  # testing: ignore the packaged engines and the cache
        t0 = time.perf_counter()
        models, todo, ctags = {}, [], {}
        for name, cls in (("frame", FrameModel), ("temporal", TemporalModel)):
            if name not in files and name + "_onnx" not in files:
                continue
            # the cache is per GPU and per model version: an update that ships a new model never runs an old build
            ctag = tag + "|" + hashlib.sha256(files.get(name + "_onnx") or files.get(name) or b"").hexdigest()[:16]
            for src, data in (("package", None if force else files.get(name)),
                              ("cache", None if force else L.cache_load(key, name, ctag))):
                if data is None:
                    continue
                try:
                    models[name] = cls(data)
                    break
                except Exception as e:
                    self.log(f"{name} model from {src} does not run on this GPU ({e}); trying the next option")
            if name not in models:
                if name + "_onnx" not in files:
                    self.license_error = f"the {name} model does not run on this GPU ({torch.cuda.get_device_name(0)})"
                    self.log(self.license_error)
                    return False
                todo.append((name, cls))
                ctags[name] = ctag
        if not todo:
            return self._models_ready(header, models, t0, built=False)
        self.model_status = "building"
        self.license_error = (f"Preparing the model for this GPU ({torch.cuda.get_device_name(0)}): first start only, "
                              f"takes 1-3 minutes. Tracking starts by itself when it is done.")
        self.log(self.license_error)

        def build():
            try:
                for name, cls in todo:
                    tb = time.perf_counter()
                    eng = build_engine(files[name + "_onnx"])
                    L.cache_save(key, name, ctags[name], eng)
                    built[name] = (cls, eng)
                    self.log(f"{name} model built for this GPU in {time.perf_counter() - tb:.0f} s")
                # loaded by the processing thread between frames (CUDA graph capture must not overlap other GPU work)
                self.pending_models = (header, models, built, t0)
            except Exception as e:
                self.model_status = "failed"
                self.license_error = f"the model could not be prepared for this GPU: {e}"
                self.log(self.license_error)
                self.broadcast(dict(event="state", **self.state()))

        built = {}

        threading.Thread(target=build, daemon=True).start()
        return False

    def finish_pending_models(self):
        header, models, built, t0 = self.pending_models
        self.pending_models = None
        try:
            for name, (cls, eng) in built.items():
                models[name] = cls(eng)
            with self.lock:
                self._models_ready(header, models, t0, built=True)
        except Exception as e:
            self.model_status = "failed"
            self.license_error = f"the model built for this GPU could not be loaded: {e}"
            self.log(self.license_error)
        self.broadcast(dict(event="state", **self.state()))

    def _models_ready(self, header, models, t0, built):
        self.temporal_model = models.get("temporal")
        self.frame_model = models["frame"]
        self.model_info = dict(model_id=header["model_id"], created=header["created"],
                               load_s=round(time.perf_counter() - t0, 2), built_for_this_gpu=built)
        self.model_status, self.license_error = "ready", None
        self.new_tracker()
        info = self.license
        self.log(f"license OK: {info['customer']} ({info['lic_id']}), expires {info.get('expires') or 'never'}; "
                 f"model {self.model_info['model_id']} loaded in {self.model_info['load_s']} s")
        return True

    def new_tracker(self):
        t = self.cfg["tracking"]
        mp = min(int(t["max_people"]), int(self.license.get("max_people", 6))) if self.license else int(t["max_people"])
        fps = self.source.fps if self.source else 30.0
        self.tracker = Tracker(fps=fps, max_people=mp, hi_thr=t["hi_thr"])
        self.apply_tracker_params()

    def apply_tracker_params(self):
        """tracking settings applied to the running tracker (IDs are kept)"""
        t, tr = self.cfg["tracking"], self.tracker
        if tr is None:
            return
        lic_max = int(self.license.get("max_people", 6)) if self.license else int(t["max_people"])
        tr.max_people = min(int(t["max_people"]), lic_max)
        tr.hi_thr = float(t["hi_thr"])
        tr.GALLERY_S = float(t["reid_seconds"])
        tr.ENT_D = float(t["crossing_distance"])
        tr.EXIT_D = float(t["crossing_distance"]) + 0.2
        tr.CONFIRM_HITS = int(t["confirm_frames"])

    # ---------------------------------------------------------------------------------------------------------------
    def orientation(self):
        s = self.cfg["sensor"]
        return G.orientation_matrix(s["rotate"], s["flip_h"], s["flip_v"])

    def build_remap(self, src=None):
        src = src or self.source
        if src is None:
            return
        A = self.orientation()
        self.remap = G.Remap(src.w, src.h, src.K, src.dist, A)
        self.A = A

    def open_source(self, src):
        with self.lock:
            if self.source is not None:
                self.source.close()
            # everything the processing thread needs (remap, tracker) is set up before it can see the new source
            self.pos, self.frame_no, self.seek_to = 0, 0, None
            self.floor_auto = None
            self.people_floor, self.people_tried = G.PeopleFloor(), 0
            self.build_remap(src)
            self.new_tracker()
            self.timings = Timings()
            self.sensor_lost = False
            self.people_now = 0
            self.source = src
            self.want_live = src.kind == "live"
            if self.cfg.get("last_source") != src.kind:
                self.cfg["last_source"] = src.kind
                self.save_config()
            self.load_background()
        self.log(f"source: {src.name} ({src.info().get('frames') or 'live'} frames, IR {'yes' if src.has_ir else 'no'})")
        self.broadcast(dict(event="state", **self.state()))

    def wait_for_sensor(self):
        """the sensor was in use last time: open it as soon as it is there (try every 3 s)"""
        now = time.perf_counter()
        if now - self.reconnect_t < 3.0:
            return
        self.reconnect_t = now
        try:
            new = LiveSource(K4A_DIR)
        except Exception as e:
            if not self.waiting_logged:
                self.waiting_logged = True
                self.log(f"waiting for the sensor ({e}); it is used as soon as it is connected")
                self.broadcast(dict(event="state", **self.state()))
            return
        self.waiting_logged = False
        self.open_source(new)
        self.playing = True

    def check_sensor(self, src):
        """live sensor sent nothing for a while: report it once, then try to reconnect every 3 s (USB unplugged and
        plugged back in, sensor power cycled). Runs on the processing thread."""
        now = time.perf_counter()
        if not self.sensor_lost:
            if now - src.last_frame_t < 2.0:
                return
            self.sensor_lost, self.people_now, self.reconnect_t = True, 0, now
            self.log("sensor stopped sending frames (unplugged, USB problem or power loss); reconnecting automatically")
            self.broadcast(dict(event="state", **self.state()))
            return
        if now - self.reconnect_t < 3.0:
            return
        self.reconnect_t = now
        src.close()  # the old handle is dead; the sensor can only be opened once
        try:
            new = LiveSource(src.dll_dir)
        except Exception:
            return
        floor, pf = self.floor_auto, self.people_floor
        self.open_source(new)
        if new.serial == src.serial:  # same sensor, same mounting: keep the floor found before
            with self.lock:
                self.floor_auto, self.people_floor = floor, pf
        self.playing = True
        self.log(f"sensor reconnected: {new.name}")

    # ---------------------------------------------------------------------------------------------------------------
    def world(self):
        """-> (Rb, tb) floor-based transform (no user offset), (Ru, tu) full transform to the output frame"""
        c = self.cfg["calibration"]
        fl = self.current_floor()
        if fl:
            n, d = np.array(fl["n"]), fl["d"]
        else:
            n, d = G.default_world()
        Rb, tb = G.world_from_floor(n, d)
        Ru, tu = G.world_from_floor(n, d, c["yaw_deg"], c["offset"])
        return Rb, tb, Ru, tu

    def current_floor(self):
        """floor in use (calibrated, else automatic) with the user's manual height correction applied: a positive
        floor_shift_m puts the floor that much lower (the camera is that much higher above it)"""
        fl = self.saved_floor() or self.floor_auto
        sh = float(self.cfg["calibration"].get("floor_shift_m", 0.0) or 0.0)
        if fl is None or sh == 0:
            return fl
        return dict(fl, d=float(fl["d"]) + sh)

    def check_floor_with_people(self, dets):
        """The automatic floor from where people stand (geometry.PeopleFloor): for rooms whose floor is out of view or
        returns no depth (dark carpet), or where the biggest level surface is a table. After 90 confident people (~1.5 s
        of two people) the feet are fitted (retried every 90 until it works), refitted at 300 and 600, then left alone.
        A measured floor is kept unless people stand clearly below it (geometry.choose_floor). Calibrated floors and
        floors stored in a recording are never touched."""
        fa = self.floor_auto
        pf = self.people_floor
        if fa is None or fa.get("from_recording") or self.saved_floor() is not None or len(pf) >= pf.max_det:
            return
        for d in dets:
            pf.add(d["P_p"], d["vis_p"], d["score"])
        n_ = len(pf)
        first = not fa.get("people_checked")
        due = n_ >= self.people_tried + pf.MIN_DET if first else any(self.people_tried < r <= n_ for r in pf.REFIT)
        if not due:
            return
        self.people_tried = n_
        g = self.gravity()
        meas = fa.get("measured")
        fit = pf.fit(gravity=g, level=None if meas is None else meas["n"])
        if fit is None:
            return
        src, fl, chk = G.choose_floor(None if meas is None else (np.array(meas["n"]), meas["d"]), fit)
        n, d = np.asarray(fl[0], float), float(fl[1])
        old = (np.array(fa["n"]), float(fa["d"]))
        same = G.floor_agrees(old, (n, d), max_deg=1.0, max_dh=0.03)[0]
        fa.update(n=n.tolist(), d=d, **G.camera_pose_report(n, d), people_checked=True,
                  from_people=src == "people", assumed=False if src == "people" else fa.get("assumed", False),
                  people=dict(fit[2], height_m=round(float(fit[1]), 3)))
        if first or not same:
            why = (("people confirm the measured floor" if chk and chk[0] else
                    "kept the measured floor (people's feet were not below it)") if src == "measured" else
                   "no floor visible in the depth" if meas is None else "people stand below the detected surface (a table?)")
            self.log(f"floor {'checked' if src == 'measured' else 'from people'}: {why}; camera {fa['height_m']} m high, "
                     f"pitch {fa['pitch_deg']} deg ({n_} people seen)")
        if not same:
            self.new_tracker()  # windows hold joints in the old floor frame
            self.broadcast(dict(event="state", **self.state()))

    def gravity(self):
        """up direction (physical camera frame) from the live sensor's accelerometer, or None"""
        src = self.source
        if src is None or src.kind != "live" or not hasattr(src, "gravity_up"):
            return None
        return src.gravity_up(G.mount_up(self.A))

    def source_key(self):
        return "live" if self.source is None or self.source.kind == "live" else self.source.path

    def saved_floor(self):
        """the calibrated floor, only for the source it was measured on (each recording has its own room)"""
        f = self.cfg["calibration"]["floor"]
        return f if f and f.get("source", "live") == self.source_key() else None

    # ---- empty-room background (model input channel 1, as in training: clip(background - depth, 0, 2 m) / 2)
    def bg_path(self):
        import hashlib
        h = hashlib.sha1(self.source_key().lower().encode()).hexdigest()[:16]
        return os.path.join(L.DATA_DIR, "backgrounds", f"{h}.npz")

    def bg_orient(self):
        s = self.cfg["sensor"]
        return [int(s["rotate"]), bool(s["flip_h"]), bool(s["flip_v"])]

    def load_background(self):
        """the saved capture for this source, if it was taken with the current mounting (flips change the model grid)"""
        self.bg, self.bg_info = None, None
        if self.source is None:
            return
        p = self.bg_path()
        if not os.path.exists(p):
            return
        z = np.load(p)
        info = json.loads(str(z["info"]))
        if info.get("orient") != self.bg_orient():
            self.bg_info = dict(info, stale=True)
            return
        self.bg = torch.from_numpy(z["bg"].astype(np.float32) / 1000).cuda()
        self.bg_info = info

    def capture_background(self, frames=60):
        """live: median of the next frames (the room must be empty). Recording: 90th percentile of depth over frames
        spread across the whole recording, so people who move are removed (people who never move stay in)."""
        src = self.source
        if src is None:
            raise RuntimeError("open a source first")
        if src.kind == "recording":
            stack = []
            for i in np.linspace(0, src.n - 1, frames).astype(int):
                d = src.read(int(i))[0]
                dm = self.remap(torch.from_numpy(d.reshape(-1).view(np.int16)).to("cuda").view(d.shape))
                stack.append(dm)
            method = "recording, 90th percentile"
        else:
            self.bg_collect = []
            t0 = time.time()
            while len(self.bg_collect) < frames and time.time() - t0 < 15:
                time.sleep(0.05)
            stack, self.bg_collect = self.bg_collect, None
            if len(stack) < 10:
                raise RuntimeError("not enough frames from the sensor")
            method = "empty room, median"
        S = torch.stack(stack).float() / 1000
        S[S <= 0] = float("nan")
        q = 0.9 if src.kind == "recording" else 0.5
        bg = torch.nanquantile(S, q, dim=0)
        valid = (~torch.isnan(S)).float().mean(0)
        bg = torch.where(torch.isnan(bg) | (valid < 0.3), torch.zeros_like(bg), bg)
        info = dict(source=self.source_key(), orient=self.bg_orient(), frames=len(stack), method=method,
                    created=time.strftime("%Y-%m-%d %H:%M:%S"), coverage=round(float((bg > 0).float().mean()), 3))
        p = self.bg_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez_compressed(p, bg=(bg.cpu().numpy() * 1000).astype(np.uint16), info=json.dumps(info))
        self.bg, self.bg_info = bg, info
        self.log(f"background captured: {method}, {len(stack)} frames, {info['coverage']:.0%} of the view")
        return info

    def clear_background(self):
        p = self.bg_path() if self.source is not None else None
        if p and os.path.exists(p):
            os.remove(p)
        self.bg, self.bg_info = None, None

    def recording_floor(self):
        """floor stored in the recording's header (measured offline, e.g. from where people stand when the floor itself
        returns no depth), in the physical camera frame"""
        src = self.source
        f = getattr(src, "hdr", {}).get("floor") if src is not None and src.kind == "recording" else None
        if not f:
            return None
        n, d = np.array(f["n"], float), float(f["d"])
        return dict(n=n.tolist(), d=d, inliers=None, from_recording=True, **G.camera_pose_report(n, d))

    def detect_floor(self, depth, mount_check=False):
        """raw source depth (mm) -> floor in the physical camera frame + camera pose report, or None. Sources with lens
        distortion are undistorted to the model's pinhole first.
        Only surfaces facing the mounting's up are floors (a dark floor returns no depth and the ceiling must not be
        taken for it); with the live sensor's accelerometer the floor's tilt is gravity's and only its height is
        searched. mount_check (the "detect mounting" button): without an accelerometer, both mountings are tried."""
        src = self.source
        D = depth.astype(np.float32) / 1000
        K = src.K
        if src.dist is not None:
            import cv2
            Kn = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]])
            mx, my = cv2.initUndistortRectifyMap(src.K, src.dist, None, Kn, (W, H), cv2.CV_32FC1)
            D = cv2.remap(D, mx, my, cv2.INTER_NEAREST)
            K = Kn
        P = G.unproject(D, K, stride=4)
        g = self.gravity()
        # people the model has seen are upright in the current view only if the mounting is right: their up direction
        # (physical frame) is evidence for the mounting check that does not depend on the floor being visible
        pu = self.people_floor.up() if len(self.people_floor) >= 30 else None
        if g is not None:
            r, method = G.floor_with_gravity(P, g), "gravity"
        elif mount_check and pu is None:
            r, method = G.fit_floor_level(P), "depth"
        else:
            r, method = G.fit_floor_level(P, up_hint=pu if mount_check else G.mount_up(self.A)), "depth"
        if r is None or r[2] < 0.08:  # too few floor points: a table top or a strip of wall, not the floor
            return None
        n, d, frac = r
        rot = G.suggest_rotation(g if g is not None else pu if (mount_check and pu is not None) else n)  # 180 = upside down
        return dict(n=n.tolist(), d=d, inliers=round(frac, 3), method=method, **G.camera_pose_report(n, d),
                    suggested_flip_h=rot == 180, suggested_flip_v=rot == 180, sideways=rot in (90, 270))

    # ---------------------------------------------------------------------------------------------------------------
    def loop(self):
        pinned = torch.empty((1024 * 1024,), dtype=torch.int16).pin_memory()
        next_t = time.perf_counter()
        while self.running:
            if self.pending_models is not None:
                self.finish_pending_models()
            src = self.source
            if src is None:
                if self.want_live:
                    self.wait_for_sensor()
                time.sleep(0.05)
                continue
            try:
                t0 = time.perf_counter()
                if src.kind == "recording":
                    with self.lock:
                        if self.seek_to is not None:
                            self.pos, self.seek_to = self.seek_to % src.n, None
                            if self.tracker:
                                self.new_tracker()
                            self.step_once = True
                        go = self.playing or self.step_once
                        self.step_once = False
                    if not go:
                        time.sleep(0.01)
                        continue
                    if self.pos >= src.n:
                        if self.cfg["playback"]["loop"]:
                            self.pos = 0
                            self.new_tracker()
                        else:
                            self.playing = False
                            continue
                    depth, ir = src.read(self.pos)
                    idx = self.pos
                    self.pos += 1
                    host_t = time.perf_counter()
                else:
                    f = src.wait(1.0)
                    if f is None:
                        self.check_sensor(src)
                        continue
                    depth, ir, _, host_t = f
                    idx = self.frame_no
                t_cap = time.perf_counter()
                self.process(depth, ir, idx, pinned, t0, t_cap, host_t)
                self.frame_no += 1
                if src.kind == "recording" and self.playing and not getattr(self, "max_speed", False):
                    next_t = max(next_t + 1.0 / (src.fps * self.cfg["playback"]["speed"]), time.perf_counter() - 0.2)
                    dt = next_t - time.perf_counter()
                    if dt > 0:
                        time.sleep(dt)
            except Exception as e:
                self.log(f"pipeline error: {e} | {traceback.format_exc()}")
                time.sleep(0.5)

    @torch.no_grad()
    def process(self, depth, ir, idx, pinned, t0, t_cap, host_t):
        src = self.source
        s = self.cfg["sensor"]
        n_px = depth.size
        # 1 upload + remap to the model grid (undistort + mounting orientation) on the GPU
        pinned[:n_px].copy_(torch.from_numpy(depth.reshape(-1).view(np.int16)))
        dg = pinned[:n_px].to("cuda", non_blocking=True).view(depth.shape)
        dm = self.remap(dg)
        lo, hi = int(s["min_depth_m"] * 1000), int(s["max_depth_m"] * 1000)
        dm = torch.where((dm >= lo) & (dm <= hi), dm, torch.zeros_like(dm))
        irm = None
        if ir is not None:
            irm = self.remap(torch.from_numpy(ir.reshape(-1).view(np.int16)).to("cuda").view(ir.shape))
        torch.cuda.synchronize()
        t_up = time.perf_counter()
        # auto floor on the first frame (and whenever none is set)
        cal = self.cfg["calibration"]
        if self.saved_floor() is None and cal["auto_floor"] and self.floor_auto is None:
            fl = self.recording_floor()
            if fl is None:
                fl = self.detect_floor(depth)
                if fl is not None:
                    fl["measured"] = dict(n=fl["n"], d=fl["d"])  # kept for the check against where people stand
            if fl is None:  # nothing measured: a guess until people are seen (the accelerometer's tilt if live)
                g = self.gravity()
                n0, d0 = (g, 1.2) if g is not None else G.default_world()
                fl = dict(n=np.asarray(n0, float).tolist(), d=d0, assumed=True, **G.camera_pose_report(np.asarray(n0), d0))
            self.floor_auto = fl
            if fl.get("assumed"):
                self.log("no floor visible in the depth: using a guess until people are seen (their feet give the floor)")
            elif not fl.get("from_recording"):
                self.log(f"floor found automatically ({fl.get('method', 'depth')}): camera {fl['height_m']} m high, "
                         f"pitch {fl['pitch_deg']} deg")
        # 2 frame model
        people, dets = [], []
        tracks = []
        licensed = self.frame_model is not None and self.cfg["tracking"]["enabled"]
        t_model = t_world = t_track = t_temp = t_up
        if licensed:
            fg = None
            if self.bg is not None and self.cfg["background"]["enabled"]:
                d = dm.float() / 1000
                fg = torch.where((d > 0) & (self.bg > 0), (self.bg - d).clamp(0, 2) / 2, torch.zeros_like(d))
            irn = None
            if irm is not None and s.get("use_ir", True):
                irn = ir_input((irm.int() & 0xFFFF).float(), dm)  # uint16 counts were carried as int16
            raw = self.frame_model(dm, self.cfg["tracking"]["det_thr"], fg, irn)
            torch.cuda.synchronize()
            t_model = time.perf_counter()
            # 3 to the physical camera, then the world
            A = self.A
            mir = G.is_mirrored(A)
            Rb, tb, Ru, tu = self.world()
            pa = cal["play_area"]
            for P_v, vis, sc in raw:
                P_p = P_v @ A  # A^T P_v
                if mir:
                    P_p, vis = P_p[FLIP], vis[FLIP]
                Pb = P_p @ Rb.T + tb
                if pa["enabled"]:
                    pel = (Pb[9] + Pb[10]) / 2
                    if not (pa["min_z"] <= pel[2] <= pa["max_z"] and abs(pel[0] - pa.get("center_x", 0.0)) <= pa["half_width"]):
                        continue
                dets.append(dict(P=Pb, P_grav=Pb * np.array([-1, 1, 1], np.float32), vis=vis, score=sc, P_v=P_v,
                                 P_p=P_p, vis_p=vis))
            self.check_floor_with_people(dets)
            t_world = time.perf_counter()
            # 4 tracker
            tracks = self.tracker.step(dets)
            t_track = time.perf_counter()
            # 5 temporal net per track (gravity frame = floor frame without the user's offset, x flipped: right-handed)
            out_joints = {}
            if self.temporal_model is not None and self.cfg["tracking"]["temporal"] and tracks:
                cam_g = tb * np.array([-1, 1, 1])
                xs, fs, ans, who = [], [], [], []
                for tr in tracks:
                    w = list(tr.win)
                    if not any(p for _, _, p in w):
                        continue
                    T = 48
                    pres = np.zeros(T, bool)
                    Pw = np.full((T, 30, 3), np.nan, np.float32)
                    Vw = np.zeros((T, 30), np.float32)
                    for k, (pg, vv, p) in enumerate(w[-T:]):
                        j = T - len(w[-T:]) + k
                        if p:
                            pres[j], Pw[j], Vw[j] = True, pg, vv
                    x, f, a = make_temporal_input(Pw, Vw, pres, cam_g)
                    xs.append(x), fs.append(f), ans.append(a), who.append(tr)
                if xs:
                    o = self.temporal_model(np.stack(xs), np.stack(fs))
                    for k, tr in enumerate(who):
                        out_joints[tr] = (o[k] + ans[k]) * np.array([-1, 1, 1], np.float32)  # gravity -> floor frame
            t_temp = time.perf_counter()
            # final joints in the output frame (user yaw / offset on top of the floor frame)
            Rd = Ru @ Rb.T
            td = tu - Rd @ tb
            for tr in tracks:
                Pb = out_joints.get(tr, tr.det["P"])
                Pu = Pb @ Rd.T + td
                vis = tr.det["vis"]
                hgt = None
                ss = tr.sig_stats()
                if ss is not None:
                    hgt = float(ss[0][1] + ss[0][0] + 1.25 * ss[0][6] + 0.08)
                people.append(dict(id=tr.id, slot=tr.slot, state="tracked" if tr.state == "confirmed" else "occluded",
                                   uncertain=bool(tr.uncertain), conf=round(float(tr.det["score"]), 3),
                                   height=None if hgt is None else round(hgt, 2), P=Pu, vis=vis,
                                   temporal=tr in out_joints, P_v=tr.det["P_v"]))
        self.people_now = len(people)
        # 6 UDP output
        if licensed and self.cfg["output"]["enabled"]:
            self.send_udp(people, idx)
        t_out = time.perf_counter()
        # 7 preview (shared memory) for the UI
        self.write_preview(dm, irm, people, dets, idx)
        t_end = time.perf_counter()
        self.timings.add(capture=t_cap - t0, upload_remap=t_up - t_cap, model=t_model - t_up, world=t_world - t_model,
                         tracker=t_track - t_world, temporal=t_temp - t_track, output=t_out - t_temp,
                         preview=t_end - t_out, total=t_out - t_cap)
        self.timings.frames.append(t_end)
        if self.bg_collect is not None:
            self.bg_collect.append(dm.clone())

    def send_udp(self, people, idx):
        o = self.cfg["output"]
        mirror = o["mirror"]
        ps = []
        for p in people:
            P, vis = p["P"], p["vis"]
            if mirror:
                P, vis = P[FLIP] * np.array([-1, 1, 1]), vis[FLIP]
            ps.append(dict(id=p["id"], slot=p["slot"], state=p["state"], uncertain=p["uncertain"], conf=p["conf"],
                           height=p["height"],
                           joints=[[round(float(P[j, 0]), 4), round(float(P[j, 1]), 4), round(float(P[j, 2]), 4),
                                    round(float(vis[j]), 2)] for j in range(len(P))]))
        msg = dict(v=1, seq=self.packets, frame=int(idx), t_us=int(time.perf_counter() * 1e6), coord="unity_lh_yup_m",
                   people=ps)
        if self.packets % max(1, int(o["send_names_every"])) == 0:
            msg["joint_names"] = JOINT_NAMES
        try:
            self.udp.sendto(json.dumps(msg, separators=(",", ":")).encode(), (o["host"], int(o["port"])))
            self.packets += 1
        except OSError as e:
            if self.packets % 300 == 0:
                self.log(f"UDP send failed: {e}")

    def write_preview(self, dm, irm, people, dets, idx):
        Rb, tb, Ru, tu = self.world()
        M = Ru @ self.A.T  # virtual camera -> output frame
        ps = []
        for p in people:
            P_v = p["P_v"]
            z = np.clip(P_v[:, 2], 0.1, None)
            uv = np.stack([P_v[:, 0] / z * FX + CX, P_v[:, 1] / z * FY + CY], -1)
            ps.append(dict(id=p["id"], slot=p["slot"], state=p["state"], uncertain=p["uncertain"], conf=p["conf"],
                           height=p["height"], temporal=p["temporal"],
                           j3=np.round(p["P"], 4).tolist(), j2=np.round(uv, 1).tolist(),
                           vis=np.round(p["vis"], 2).tolist()))
        fl = self.current_floor()
        meta_overlay = self.overlay(Rb, tb, Ru, tu, fl)
        meta = dict(frame=int(idx), total=int(self.source.n) if self.source.kind == "recording" else 0,
                    source_kind=self.source.kind, source_name=getattr(self.source, "serial", None) or self.source.name,
                    people=ps, intr=[FX, FY, CX, CY], virt_to_world=np.hstack([M, tu[:, None]]).round(5).tolist(),
                    cam_pos=tu.round(4).tolist(), floor=bool(fl), licensed=self.frame_model is not None,
                    raw_dets=len(dets), **meta_overlay)
        self.preview.write(dm, irm, meta, idx)

    def overlay(self, Rb, tb, Ru, tu, fl):
        """calibration guides for the UI: floor plane (virtual camera), world axes and play area, both as 3D points in
        the output frame and projected into the model's image"""
        A = self.A
        Rd = Ru @ Rb.T
        td = tu - Rd @ tb
        to_v = lambda Pw: (Pw - tu) @ Ru @ A.T  # output frame -> virtual camera  (A Ru^T (p - t))

        def project(Pw, n=24):
            """polyline through Pw (k, 3), densified, -> image points (clipped behind the camera)"""
            pts = []
            for a, b in zip(Pw[:-1], Pw[1:]):
                for t in np.linspace(0, 1, n, endpoint=False):
                    pts.append(a + (b - a) * t)
            pts.append(Pw[-1])
            V = to_v(np.array(pts))
            out = []
            for v in V:
                out.append(None if v[2] < 0.25 else [round(float(v[0] / v[2] * FX + CX), 1), round(float(v[1] / v[2] * FY + CY), 1)])
            return out
        o = {}
        if fl:
            n = np.array(fl["n"])
            o["floor_v"] = [*(A @ n).round(5).tolist(), round(float(fl["d"]), 4)]
        o["floor_y"] = float(self.cfg["calibration"]["offset"][1])
        org = np.array([0.0, o["floor_y"], 0.0])
        o["axes_w"] = [org.tolist(), (org + [1, 0, 0]).tolist(), (org + [0, 0, 1]).tolist()]
        # the origin (usually the floor right below the sensor) is often outside the image: then draw the arrows from
        # the first point straight ahead along 'forward' that the camera can see
        inside = lambda q: q is not None and 0 <= q[0] < W and 0 <= q[1] < H
        anchor = org
        for z in np.arange(0.0, 8.01, 0.1):
            if inside(project(np.array([org + [0, 0, z]]), 1)[0]):
                anchor = org + [0, 0, round(float(z), 2)]
                break
        o["axes_anchor_z"] = float(anchor[2])
        o["axis_x_uv"] = project(np.array([anchor, anchor + [1, 0, 0]]), 12)
        o["axis_z_uv"] = project(np.array([anchor, anchor + [0, 0, 1]]), 12)
        pa = self.cfg["calibration"]["play_area"]
        hw, z0, z1, cx = pa["half_width"], pa["min_z"], pa["max_z"], pa.get("center_x", 0.0)
        C = np.array([[cx - hw, 0, z0], [cx + hw, 0, z0], [cx + hw, 0, z1], [cx - hw, 0, z1], [cx - hw, 0, z0]]) @ Rd.T + td
        o["area"] = dict(enabled=bool(pa["enabled"]), w=C[:4].round(4).tolist(), uv=project(C))
        M = Ru @ A.T
        o["cam_fwd"] = (M @ np.array([0, 0, 1.0])).round(4).tolist()
        # for dragging the play area in the UI: virtual camera -> base floor frame (the play area's frame), output frame
        # -> base frame, and the model grid's pinhole
        Vb = Rb @ A.T
        o["v2b"] = [*Vb.round(6).tolist(), np.round(tb, 5).tolist()]
        o["o2b"] = [*Rd.T.round(6).tolist(), np.round(-Rd.T @ td, 5).tolist()]
        o["area"]["base"] = dict(center_x=cx, half_width=hw, min_z=z0, max_z=z1)
        o["hfov_deg"] = round(2 * math.degrees(math.atan(CX / FX)), 1)
        return o

    # ---------------------------------------------------------------------------------------------------------------
    def state(self):
        src = self.source
        return dict(version=VERSION, gpu=self.gpu, playing=self.playing, pos=self.pos,
                    source=src.info() if src else None, sensor_lost=self.sensor_lost,
                    waiting_for_sensor=bool(self.want_live and src is None), licensed=self.frame_model is not None,
                    license=self.license, license_error=self.license_error, model=self.model_info,
                    model_status=self.model_status,
                    machine_id=L.machine_id(), config=self.cfg, floor_auto=self.floor_auto,
                    floor_saved=self.saved_floor(), floor_shift=float(self.cfg["calibration"].get("floor_shift_m", 0.0) or 0.0),
                    background=dict(self.bg_info or {}, available=self.bg is not None,
                                    active=self.bg is not None and self.cfg["background"]["enabled"]))

    def stats(self):
        t, fps = self.timings.summary()
        cap = 1000.0 / t["total"]["mean"] if t.get("total", {}).get("mean") else 0.0
        src = self.source
        fr = self.timings.frames
        if not fr or time.perf_counter() - fr[-1] > 1.0:  # no frames lately (paused, sensor lost): not "30 fps"
            fps = 0.0
        nominal = (src.fps * (self.cfg["playback"]["speed"] if src.kind == "recording" else 1)) if src else 0
        return dict(event="stats", fps=round(fps, 2), capacity_fps=round(cap, 1), source_fps=round(nominal, 1),
                    source_kind=src.kind if src else None, sensor_lost=self.sensor_lost, timings=t, people=self.people_now, packets=self.packets,
                    frame=self.pos if self.source and self.source.kind == "recording" else self.frame_no,
                    total=self.source.n if self.source and self.source.kind == "recording" else 0,
                    playing=self.playing, tracker=self.tracker.stats if self.tracker else {},
                    **self.gpu_mem())

    @staticmethod
    def gpu_mem():
        if not torch.cuda.is_available():
            return dict(gpu_used_mb=0, gpu_total_mb=0)
        free, total = torch.cuda.mem_get_info()
        return dict(gpu_used_mb=round((total - free) / 2 ** 20), gpu_total_mb=round(total / 2 ** 20))

    def list_recordings(self):
        out = []
        for d in self.cfg["recordings_dirs"]:
            for p in sorted(glob.glob(os.path.join(d, "*.kjrec"))):
                try:
                    h, _ = read_header(p)
                    out.append(dict(path=os.path.normpath(p), name=h["name"], frames=h["n"], fps=h["fps"], has_ir=h["has_ir"],
                                    note=h.get("note", ""), size_mb=round(os.path.getsize(p) / 1e6, 1)))
                except Exception:
                    pass
        return out

    def command(self, cmd, a):
        c = self.cfg
        if cmd == "status":
            return self.state()
        if cmd == "stats":
            return self.stats()
        if cmd == "logs":
            return list(self.log_lines)
        if cmd == "set_config":
            with self.lock:
                old_sensor = json.dumps(c["sensor"])
                deep_update(c, a)
                self.save_config()
                if json.dumps(c["sensor"]) != old_sensor:
                    self.build_remap()
                    self.load_background()
                if "tracking" in a:
                    self.apply_tracker_params()
            self.broadcast(dict(event="state", **self.state()))
            return c
        if cmd == "list_recordings":
            return self.list_recordings()
        if cmd == "open_recording":
            self.open_source(RecordingSource(a["path"]))
            self.playing = bool(a.get("play", True))
            return self.state()
        if cmd == "open_live":
            self.open_source(LiveSource(a.get("dll_dir", K4A_DIR)))
            self.playing = True
            return self.state()
        if cmd == "close_source":
            with self.lock:
                if self.source:
                    self.source.close()
                self.source = None
                self.sensor_lost = False
                self.want_live = False
                self.cfg["last_source"] = None
                self.save_config()
            return True
        if cmd == "play":
            self.playing = True
            return True
        if cmd == "pause":
            self.playing = False
            return True
        if cmd == "seek":
            self.seek_to = int(a["frame"])
            return True
        if cmd == "step":
            self.step_once = True
            return True
        if cmd == "set_speed":
            c["playback"]["speed"] = float(a["speed"])
            return True
        if cmd == "calibrate_floor":
            src = self.source
            if src is None:
                raise RuntimeError("open a source first")
            if src.kind == "recording":
                depth, _ = src.read(max(0, self.pos - 1))
            else:
                depth = src.wait(2.0)[0]
            check = not a.get("apply", True)
            r = self.detect_floor(depth, mount_check=check)
            if r is None and check and len(self.people_floor) >= 30:  # no floor in view, but people show the mounting
                rot = G.suggest_rotation(self.people_floor.up())
                self.log(f"mounting check from people: {'upside down' if rot == 180 else 'sideways' if rot in (90, 270) else 'upright'}")
                return dict(method="people", suggested_flip_h=rot == 180, suggested_flip_v=rot == 180, sideways=rot in (90, 270))
            if r is None:
                raise RuntimeError("no floor found: make sure the floor is visible in the lower part of the view "
                                   "(a dark carpet can return no depth: then the floor is fitted to where people stand)")
            if not check:
                c["calibration"]["floor"] = dict(n=r["n"], d=r["d"], source=self.source_key())
                self.save_config()
            self.log(f"{'mounting check' if check else 'floor calibrated'}: height {r['height_m']} m, pitch {r['pitch_deg']} deg, "
                     f"roll {r['roll_deg']} deg")
            return r
        if cmd == "capture_background":
            r = self.capture_background(int(a.get("frames", 60)))
            self.broadcast(dict(event="state", **self.state()))
            return r
        if cmd == "clear_background":
            self.clear_background()
            self.broadcast(dict(event="state", **self.state()))
            return True
        if cmd == "reset_floor":
            c["calibration"]["floor"] = None
            self.floor_auto = None
            self.people_floor, self.people_tried = G.PeopleFloor(), 0
            self.save_config()
            return True
        if cmd == "license_info":
            return dict(license=self.license, error=self.license_error, machine_id=L.machine_id(),
                        licensed=self.frame_model is not None)
        if cmd == "import_license":
            try:
                info = L.install(a["path"])
            except L.LicenseError as e:
                raise RuntimeError(str(e))
            ok = self.load_license()
            self.broadcast(dict(event="state", **self.state()))
            return dict(license=info, licensed=ok, error=self.license_error)
        if cmd == "benchmark":
            return self.benchmark(int(a.get("frames", 600)))
        if cmd == "shutdown":
            self.running = False
            threading.Timer(0.3, lambda: os._exit(0)).start()
            return True
        raise RuntimeError(f"unknown command {cmd}")

    def benchmark(self, frames):
        """run the open recording flat out (no pacing) and report throughput + per-stage latency"""
        if self.source is None or self.source.kind != "recording":
            raise RuntimeError("open a recording first")
        was = self.playing
        self.playing = False
        time.sleep(0.1)
        self.timings = Timings(n=frames)
        self.max_speed = True
        self.seek_to = 0
        self.playing = True
        t0 = time.perf_counter()
        while len(self.timings.frames) < frames and time.perf_counter() - t0 < 120:
            time.sleep(0.05)
        self.playing = was
        self.max_speed = False
        t, fps = self.timings.summary()
        return dict(frames=len(self.timings.frames), fps=round(fps, 1), timings=t, gpu=self.gpu,
                    source=self.source.name)


# --------------------------------------------------------------------------------------------------------------------
class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        eng = self.server.engine
        sock = self.request
        eng.clients.append(sock)
        try:
            sock.send((json.dumps(dict(event="state", **eng.state())) + "\n").encode())
            for line in self.rfile:
                try:
                    req = json.loads(line)
                except ValueError:
                    continue
                rid = req.get("id")
                try:
                    res = eng.command(req.get("cmd"), req.get("args") or {})
                    out = dict(id=rid, ok=True, result=res)
                except Exception as e:
                    out = dict(id=rid, ok=False, error=str(e))
                sock.send((json.dumps(out, default=_json_default) + "\n").encode())
        finally:
            if sock in eng.clients:
                eng.clients.remove(sock)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--open")
    ap.add_argument("--play", action="store_true")
    a = ap.parse_args()
    eng = Engine(a.port)
    if a.open:
        eng.open_source(RecordingSource(a.open))
        eng.playing = a.play
    srv = Server(("127.0.0.1", a.port), Handler)
    srv.engine = eng
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    eng.log(f"SkelaToF engine {VERSION} on {eng.gpu}; control 127.0.0.1:{a.port}; machine ID {L.machine_id()}")

    def stats_loop():
        while eng.running:
            time.sleep(0.5)
            eng.broadcast(eng.stats())
    threading.Thread(target=stats_loop, daemon=True).start()
    try:
        while eng.running:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
