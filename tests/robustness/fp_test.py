"""False-detection test: the real engine pipeline (frame model -> floor -> tracker -> temporal net -> output) on real and
simulated scenes, with the correct camera settings and with settings that could plausibly be wrong in a deployment.

Counts, per (setting, environment), on EVERY frame:
  raw   = frame-model detections above the detection threshold (before the tracker)
  out   = people the engine would send to the game (confirmed tracks)
  false = detections / output people beyond the true number of people in view (empty scenes: every one is false)
Nothing is sent over the network (the UDP send is captured instead); the engine runs with its own temporary data folder.
usage: python fp_test.py [setting ...]       results -> <KJT_TEST_OUT>/fp_test/results.jsonl (one line per run)
"""
import os as _os
import copy, glob, json, os, shutil, sys, time
import numpy as np

W = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\fp_test")
REC = (_os.environ.get("KJT_DATA", "kjt_data") + r"\kjt_recordings")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OFFICE = os.path.join(ROOT, "real_data", "azure_office_nfov", "extracted")
ad = os.path.join(W, "appdata")
os.makedirs(os.path.join(ad, "KJT"), exist_ok=True)
shutil.copy(os.path.join(os.environ["LOCALAPPDATA"], "KJT", "license.kjtlic"), os.path.join(ad, "KJT"))
for f in glob.glob(os.path.join(ad, "KJT", "config.json")):
    os.remove(f)
os.environ["LOCALAPPDATA"] = ad
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "engine"))
import torch  # noqa: E402
import kjt_engine as KE  # noqa: E402
from sources import read_header  # noqa: E402


# ------------------------------------------------------------------------------------------------------------------
# environments: list of clips; each clip = dict(name, depth (n,h,w) u16 [array or memmap], ir or None, K, dist, fps,
#               truth (people in view), bg (h,w) u16 empty-room capture or None)
def kjrec(path, truth):
    h, off = read_header(path)
    a = np.memmap(path, np.uint16, "r", offset=off, shape=(h["n"], 2 if h["has_ir"] else 1, h["h"], h["w"]))
    return dict(name=os.path.basename(path)[:-6], depth=a[:, 0], ir=a[:, 1] if h["has_ir"] else None,
                K=np.array(h["K"]), dist=None if h.get("dist") is None else np.array(h["dist"]), fps=h["fps"],
                truth=truth, bg=None)


def office():
    sys.path.insert(0, os.path.join(ROOT, "training")); import _bootstrap  # noqa: E401,E402,F401
    cal = json.load(open(os.path.join(OFFICE, "calibration.json")))["CalibrationInformation"]["Cameras"]
    dc = [c for c in cal if c["Location"] == "CALIBRATION_CameraLocationD0"][0]
    p, sw, sh = dc["Intrinsics"]["ModelParameters"], dc["SensorWidth"], dc["SensorHeight"]
    K = np.array([[p[2] * sw, 0, p[0] * sw - 192], [0, p[3] * sh, p[1] * sh - 180], [0, 0, 1]])
    k1, k2, k3, k4, k5, k6, _, _, p2, p1 = p[4:14]
    z = np.load(os.path.join(OFFICE, "frames.npz"))
    D = z["depth"].astype(np.float32)
    D[D == 0] = np.nan
    bg = np.nan_to_num(np.nanmedian(D, 0)).astype(np.uint16)
    return [dict(name="azure_office", depth=z["depth"], ir=z["ir"], K=K, dist=np.array([k1, k2, p1, p2, k3, k4, k5, k6]),
                 fps=30.0, truth=0, bg=bg)]


def npy(name, key, mm=True):  # prepared arrays, memory-mapped (frames are read from disk as needed)
    return np.load(os.path.join(W, f"{name}__{key}.npy"), mmap_mode="r" if mm else None, allow_pickle=not mm)


def unipd_empty():
    dist = npy("unipd_empty_0", "dist", False)
    dist = None if dist.dtype == object else np.asarray(dist, float)
    return [dict(name="unipd_hall_empty", depth=npy("unipd_empty_0", "depth"), ir=None, K=npy("unipd_empty_0", "K", False),
                 dist=dist, fps=float(npy("unipd_empty_0", "fps", False)), truth=0, bg=np.array(npy("unipd_empty_0", "bg")))]


def sim(kind):
    D, I = npy(f"sim_{kind}", "depth"), npy(f"sim_{kind}", "ir")
    B, K = np.array(npy(f"sim_{kind}", "bg")), npy(f"sim_{kind}", "K", False)
    return [dict(name=f"sim_{kind}_{i}", depth=D[i], ir=I[i], K=K, dist=None, fps=30.0, truth=0, bg=B[i]) for i in range(len(D))]


def unipd_people():
    bg = np.array(npy("unipd_empty_0", "bg"))
    out = []
    for f in sorted(glob.glob(os.path.join(REC, "unipd_*.kjrec"))):
        c = kjrec(f, 1)
        c["bg"] = bg
        out.append(c)
    return out


def ha4m():
    return [kjrec(f, 1) for f in sorted(glob.glob(os.path.join(REC, "ha4m_*.kjrec")))]


def egobody():
    out = []
    for f in sorted(glob.glob(os.path.join(REC, "egobody_*.kjrec"))):
        c = kjrec(f, 2)
        out.append(c)
    return out


def simmount(k):
    D, I = npy(f"simmount_{k}", "depth"), npy(f"simmount_{k}", "ir")
    B, K = np.array(npy(f"simmount_{k}", "bg")), npy(f"simmount_{k}", "K", False)
    return [dict(name=f"mount_{k}_{i}", depth=D[i], ir=I[i], K=K, dist=None, fps=30.0, truth=0, bg=B[i]) for i in range(len(D))]


MOUNTS = ["h0.5_up10", "h0.5_level", "h1.5_down15", "h2.5_down30", "h3.0_down45", "h3.5_down60", "h3.5_down75"]

ENVS = {  # name: (loader, empty?, independent-of-training note)
    "office_empty": (office, "real Azure Kinect, empty office with chairs/desks (its frames were used as training backgrounds)"),
    "hall_empty": (unipd_empty, "real Azure Kinect, empty open hall (UNIPD room, person removed; room seen in training with people)"),
    "sim_rooms": (lambda: sim("room"), "simulated furnished rooms, normal mounts"),
    "sim_high": (lambda: sim("high"), "simulated rooms, high wall/ceiling mounts 2.5-2.8 m looking down steeply"),
    "sim_tramp": (lambda: sim("tramp"), "simulated trampoline parks (dark mesh beds, pads, safety nets, foam pit), no jumpers"),
    "hall_1person": (unipd_people, "real, held-out people (UNIPD subjects 1-2), 1 person, depth only"),
    "workshop_1person": (ha4m, "real, held-out people (HA4M), 1 person at a workbench, depth + IR"),
    "room_2people": (egobody, "real EgoBody rooms, 2 people (these people were in fine-tuning), depth only"),
}
for _k in MOUNTS:
    ENVS[f"mount_{_k}"] = ((lambda k=_k: simmount(k)), f"simulated empty rooms, camera {_k}")


# ------------------------------------------------------------------------------------------------------------------
# settings: (description, function clip -> modified clip or None if not applicable, engine config overrides)
def rot180(c):
    h, w = c["depth"].shape[1:]
    K = c["K"].copy()
    K[0, 2], K[1, 2] = w - 1 - K[0, 2], h - 1 - K[1, 2]
    d = None if c["dist"] is None else c["dist"].copy()
    if d is not None:
        d[2:4] *= -1  # tangential terms change sign under a 180 degree turn
    return dict(c, xform=lambda a: a[::-1, ::-1], K=K, dist=d, bg_x=True)


def rot90(c):  # mounted on its side (unsupported mounting)
    h, w = c["depth"].shape[1:]
    K0 = c["K"]
    K = np.array([[K0[1, 1], 0, h - 1 - K0[1, 2]], [0, K0[0, 0], K0[0, 2]], [0, 0, 1]])
    d = None if c["dist"] is None else np.r_[c["dist"][:2], 0, 0, c["dist"][4:]]
    return dict(c, xform=lambda a: np.rot90(a, -1), K=K, dist=d, bg_x=True)


def roll(c, deg):  # camera rolled about its optical axis: the image turns about the principal point
    import cv2
    h, w = c["depth"].shape[1:]
    M = cv2.getRotationMatrix2D((float(c["K"][0, 2]), float(c["K"][1, 2])), deg, 1.0)
    x0 = c.get("xform", lambda a: a)
    return dict(c, xform=lambda a: cv2.warpAffine(np.ascontiguousarray(x0(a)), M, (w, h), flags=cv2.INTER_NEAREST,
                                                    borderValue=0), bg_x=True)


def scale_intr(c, f=1.08):
    K = c["K"].copy()
    K[0, 0] *= f
    K[1, 1] *= f
    return dict(c, K=K)


def ir_fn(fn):
    return lambda c: None if c["ir"] is None else dict(c, irx=fn)


RNG = np.random.default_rng(5)


def harsh(d):  # strong ambient light / multipath: depth noise grows with distance, 10% dropouts, scattered flying pixels
    d = d.astype(np.float32)
    m = d > 0
    sig = 15.0 * (d / 1000.0) ** 1.5
    d = d + RNG.normal(0, 1, d.shape).astype(np.float32) * sig
    d[RNG.random(d.shape) < 0.10] = 0
    fly = RNG.random(d.shape) < 0.005
    d[fly & m] = RNG.uniform(500, 6000, int((fly & m).sum()))
    d[~m] = 0
    return np.clip(d, 0, 65535).astype(np.uint16)


def shifted_bg(c):
    if c["bg"] is None:
        return None
    return dict(c, bg=np.roll(c["bg"], (4, 6), (0, 1)))


_OTHER_BG = {}


def wrong_bg(c):
    if c["bg"] is None:
        return None
    o = _OTHER_BG.get(c["depth"].shape[1:])
    if o is None or o is c["bg"]:
        return None
    return dict(c, bg=o)


def recording_bg(c):  # background captured while people were in the room (engine's "recording" capture: 90th pct)
    if c["truth"] == 0:
        return None
    D = np.asarray(c["depth"][:: max(1, len(c["depth"]) // 60)]).astype(np.float32)
    D[D == 0] = np.nan
    return dict(c, bg=np.nan_to_num(np.nanpercentile(D, 90, axis=0)).astype(np.uint16))


SETTINGS = {
    "base": ("correct settings, no background capture", lambda c: dict(c, bg=None), {}),
    "base_bg": ("correct settings + correct empty-room background", lambda c: c if c["bg"] is not None else None, {}),
    "upside_down_not_flipped": ("sensor mounted upside down, flips left off", lambda c: dict(rot180(c), bg=None), {}),
    "upside_down_flipped": ("sensor upside down, both flips on (correct)", lambda c: dict(rot180(c), bg=None),
                            {"sensor": {"flip_h": True, "flip_v": True}}),
    "mirror_wrong": ("horizontal flip switched on by mistake", lambda c: dict(c, bg=None), {"sensor": {"flip_h": True}}),
    "sideways": ("sensor mounted on its side (90 deg)", lambda c: dict(rot90(c), bg=None), {}),
    "range_wide": ("distance range widened to 0.3-8 m", lambda c: dict(c, bg=None), {"sensor": {"min_depth_m": 0.3, "max_depth_m": 8.0}}),
    "range_short": ("farthest distance cut to 3.5 m", lambda c: dict(c, bg=None), {"sensor": {"max_depth_m": 3.5}}),
    "thr_low": ("detection threshold lowered to 0.25", lambda c: dict(c, bg=None), {"tracking": {"det_thr": 0.25}}),
    "thr_high": ("detection threshold raised to 0.5", lambda c: dict(c, bg=None), {"tracking": {"det_thr": 0.5}}),
    "no_undistort": ("lens calibration missing (no undistortion)", lambda c: None if c["dist"] is None else dict(c, dist=None, bg=None), {}),
    "wrong_intrinsics": ("focal length off by 8% (wrong calibration)", lambda c: dict(scale_intr(c), bg=None), {}),
    "ir_off": ("'Use IR' switched off", lambda c: None if c["ir"] is None else dict(c, bg=None), {"sensor": {"use_ir": False}}),
    "ir_dark": ("IR 5x darker (other gain / exposure)", lambda c: (lambda r: r and dict(r, bg=None))(ir_fn(lambda a: (a.astype(np.float32) * 0.2).astype(np.uint16))(c)), {}),
    "ir_bright": ("IR 5x brighter, saturating", lambda c: (lambda r: r and dict(r, bg=None))(ir_fn(lambda a: np.clip(a.astype(np.float32) * 5, 0, 65535).astype(np.uint16))(c)), {}),
    "ir_passive": ("passive IR mode (no illumination: ambient noise only)", lambda c: (lambda r: r and dict(r, bg=None))(ir_fn(lambda a: RNG.poisson(3, a.shape).astype(np.uint16))(c)), {}),
    "half_fps": ("sensor at half the frame rate the engine expects", lambda c: dict(c, step=2, bg=None), {}),
    "harsh_noise": ("strong ambient light / multipath noise", lambda c: dict(c, dx=harsh, bg=None), {}),
    "bg_shifted": ("background captured, then the camera was nudged (~0.7 deg)", shifted_bg, {}),
    "bg_wrong_room": ("background from a different room / old camera position", wrong_bg, {}),
    "bg_with_people": ("background captured while people were in view", recording_bg, {}),
    "roll5": ("sensor rolled 5 deg sideways (not level)", lambda c: dict(roll(c, 5), bg=None), {}),
    "roll10": ("sensor rolled 10 deg sideways", lambda c: dict(roll(c, 10), bg=None), {}),
    "roll20": ("sensor rolled 20 deg sideways", lambda c: dict(roll(c, 20), bg=None), {}),
    "roll30": ("sensor rolled 30 deg sideways", lambda c: dict(roll(c, 30), bg=None), {}),
}


# ------------------------------------------------------------------------------------------------------------------
class ArrSource:
    kind = "recording"

    def __init__(self, c):
        self.c = c
        self.idx = list(range(0, len(c["depth"]), c.get("step", 1)))
        self.n = len(self.idx)
        d0 = self.frame(0)[0]
        self.h, self.w = d0.shape
        self.K, self.dist, self.fps = c["K"], c["dist"], c["fps"]
        self.has_ir = c["ir"] is not None
        self.name = self.path = c["name"]
        self.hdr = {}

    def frame(self, i):
        c, j = self.c, self.idx[i]
        x = c.get("xform", lambda a: a)
        d = np.ascontiguousarray(x(np.asarray(c["depth"][j])))
        if "dx" in c:
            d = c["dx"](d)
        ir = None
        if c["ir"] is not None:
            ir = np.ascontiguousarray(x(np.asarray(c["ir"][j])))
            if "irx" in c:
                ir = np.ascontiguousarray(c["irx"](ir))
        return d, ir

    read = frame

    def info(self):
        return dict(kind=self.kind, name=self.name, frames=self.n, fps=self.fps, has_ir=self.has_ir, w=self.w, h=self.h)

    def close(self):
        pass


class FMWrap:
    def __init__(self, fm):
        self.fm, self.last = fm, []

    def __call__(self, *a, **k):
        r = self.fm(*a, **k)
        self.last = [float(s) for _, _, s in r]
        return r


def run_clip(eng, c, over):
    eng.cfg = copy.deepcopy(KE.DEFAULT_CONFIG)
    eng.cfg["recordings_dirs"] = []
    KE.deep_update(eng.cfg, copy.deepcopy(over))
    src = ArrSource(c)
    eng.open_source(src)
    eng.bg, eng.bg_info = None, None
    if c.get("bg") is not None:
        b = c["bg"]
        if c.get("bg_x"):
            b = np.ascontiguousarray(c["xform"](b))
        eng.bg = eng.remap(torch.from_numpy(b.astype(np.uint16).reshape(-1).view(np.int16)).cuda().view(b.shape)).float() / 1000
    sent = []
    eng.send_udp = lambda people, idx: sent.append([p["id"] for p in people])
    eng.cfg["output"]["enabled"] = True
    pinned = torch.empty((1024 * 1024,), dtype=torch.int16).pin_memory()
    raw, outn, ids = [], [], []
    for i in range(src.n):
        d, ir = src.frame(i)
        sent.clear()
        t = time.perf_counter()
        eng.process(d, ir, i, pinned, t, t, t)
        raw.append(eng.frame_model.last)
        ids.append(sent[0] if sent else [])
    return raw, ids


def summarize(raw, ids, truth, fps, frames):
    n = len(ids)
    nraw = np.array([len(r) for r in raw])
    nout = np.array([len(x) for x in ids])
    over_raw = np.maximum(nraw - truth, 0)
    over_out = np.maximum(nout - truth, 0)
    # false output tracks in empty scenes: every id; with people: ids beyond the people count (lower bound)
    uniq = sorted({i for x in ids for i in x})
    life = {i: sum(i in x for x in ids) for i in uniq}
    return dict(frames=n, truth=truth, fps=fps,
                raw_false_per100=round(float(over_raw.sum() / n * 100), 2),
                raw_false_frames_pct=round(float((over_raw > 0).mean() * 100), 2),
                out_false_frames_pct=round(float((over_out > 0).mean() * 100), 2),
                out_false_person_s=round(float(over_out.sum() / fps), 2),
                minutes=round(n / fps / 60, 3),
                under_frames_pct=round(float((nout < truth).mean() * 100), 2) if truth else None,
                ids=len(uniq), longest_false_s=round(max(life.values()) / fps, 2) if (uniq and truth == 0) else None,
                max_raw_score=round(max([max(r) for r in raw if r], default=0.0), 3))


def main():
    sel = sys.argv[1:] or list(SETTINGS)
    out_path = os.path.join(W, "results.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["setting"], r["clip"]))
    eng = KE.Engine(port=47990)
    assert eng.frame_model is not None, eng.license_error
    eng.frame_model = FMWrap(eng.frame_model)
    envs = {k: (v[0](), v[1]) for k, v in ENVS.items()}
    # a background from another room, per frame size (for bg_wrong_room)
    for k in ("office_empty", "hall_empty"):
        for c in envs[k][0]:
            _OTHER_BG.setdefault(c["depth"].shape[1:], [])
    o_bg, h_bg = envs["office_empty"][0][0]["bg"], envs["hall_empty"][0][0]["bg"]
    print({k: len(v[0]) for k, v in envs.items()}, flush=True)
    t_all = time.time()
    for s in sel:
        desc, fn, over = SETTINGS[s]
        t0 = time.time()
        nfr = 0
        for ek, (clips, edesc) in envs.items():
            for c in clips:
                if (s, c["name"]) in done:
                    continue
                if s == "bg_wrong_room":  # office clip gets the hall's background and vice versa; sim gets another sim room
                    if ek.startswith("sim"):
                        others = [o for o in clips if o is not c]
                        _OTHER_BG[c["depth"].shape[1:]] = others[0]["bg"]
                    else:
                        _OTHER_BG[c["depth"].shape[1:]] = h_bg if c["bg"] is not h_bg else o_bg
                cc = fn(c)
                if cc is None:
                    continue
                raw, ids = run_clip(eng, cc, over)
                r = dict(setting=s, env=ek, clip=c["name"], **summarize(raw, ids, c["truth"], c["fps"], None))
                nfr += r["frames"]
                with open(out_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
        print(f"{s}: {nfr} frames in {time.time() - t0:.0f} s  (total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
