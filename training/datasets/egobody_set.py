r"""Real multi-person training frames from EgoBody: real Azure Kinect depth (several fixed Kinects per room), two people
interacting, both bodies fitted with SMPL-X from all Kinects together (EgoBody's released fits).

Labels: the SMPL-X joints mapped to our 30-joint layout (sx_people.SX_TO_OURS), moved from the master Kinect's colour
camera (where EgoBody stores the fits) into each Kinect's depth camera, then onto the model's pinhole grid (the depth
is undistorted and resampled exactly like live frames). Every frame of every camera is used (no frame subsampling).

Per frame and person the fitted body is drawn into the depth view (vertex z-buffer) and compared with the sensor:
  fit_mm  median |sensor - body| over the body pixels the sensor sees (bad fit / bad sync -> frame dropped)
  vis     per joint: the sensor sees the body surface there (not covered by furniture / the other person)
A person counts as present if enough of the body is seen; frames where a person is only a sliver are dropped (the
model would otherwise be punished for finding them or for missing them).

Split by person (never by frame): TEST_SUBJ / VAL_SUBJ recordings are never trained on.

  python egobody_set.py preview          -> previews/egobody_*.png
  python egobody_set.py build [shard n]  -> <KJT_DATA>\egobody_train\{depth_<s>.bin, meta_<s>.npz}
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import csv
import glob
import io
import json
import os
import pickle
import re
import sys
import zipfile
import zlib
from collections import defaultdict

import cv2
import numpy as np
import torch

from model_depth import CX, CY, FX, FY, H, W, ZMAX_IN

ZIP = os.environ.get("EGO_ZIP", _os.path.join(_os.environ.get("KJT_DATA", "kjt_data"), "downloads", "kinect_depth.zip"))  # kinect_depth.zip
DL = _os.path.join(_os.environ.get("KJT_DATA", "kjt_data"), "downloads")
PARAMS = (_os.environ.get("KJT_DATA", "kjt_data") + r"\egobody_meta\kinect_cam_params")
MODELS = (_os.environ.get("KJT_DATA", "kjt_data") + r"\models\models")
OUT = os.environ.get("EGO_DIR", (_os.environ.get("KJT_DATA", "kjt_data") + r"\egobody_train"))
IDX = os.path.join(OUT, "zip_index.pkl")
KID = {"master": 12, "sub_1": 11, "sub_2": 13, "sub_3": 14, "sub_4": 15}
TEST_SUBJ = {"S24", "S25", "S31", "S32", "S33", "S34"}  # held-out people (test)
VAL_SUBJ = {"S12", "S20"}  # held-out people (validation)
FIT_MM = 60.0  # frame dropped if a present person's body is further than this from the sensor (median)
SEEN_PX = 600  # body pixels the sensor must see for a person to count as present
GONE_PX = 80  # below this the person is absent (not a target); in between the frame is dropped
VIS_MM = 80.0  # a joint is seen if the sensor surface around it is within this of the fitted body surface


def split_of(rec):
    s = set(re.findall(r"S\d+", rec.split("_", 2)[2]))
    return "test" if s & TEST_SUBJ else "val" if s & VAL_SUBJ else "train"


# ---------------------------------------------------------------- inputs
def zip_index(refresh=False):
    """{(rec, view): sorted [(frame, offset, size, method)]} of the complete PNGs in the (possibly still downloading)
    depth zip, cached (refresh=True rescans for newly finished parts)."""
    import importlib.util
    sp = importlib.util.spec_from_file_location("ego_exp", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools", "export_egobody.py"))
    E = importlib.util.module_from_spec(sp)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "engine"))
    sp.loader.exec_module(E)
    if os.path.exists(IDX) and not refresh:
        return pickle.load(open(IDX, "rb"))
    idx = {k: sorted(v) for k, v in E.scan(ZIP).items()}
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(idx, open(IDX, "wb"))
    return idx


def read_depth(f, off, cs, meth):
    """raw sensor depth (576, 640) in mm; EgoBody PNGs store mm * 8, 65535 = invalid"""
    f.seek(off)
    raw = f.read(cs)
    if meth == 8:
        raw = zlib.decompress(raw, -15)
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    return np.where(im == 65535, 0, im // 8).astype(np.uint16)


class Fits:
    """SMPL-X fits of both people per recording: {body_idx: {frame: member}} over the interactee and camera-wearer
    zips of all splits (EgoBody's own split is ignored: ours is by person)."""

    def __init__(self):
        self.z, self.where = {}, defaultdict(lambda: defaultdict(dict))
        for zf in sorted(glob.glob(os.path.join(DL, "smplx_*_*.zip"))):
            z = zipfile.ZipFile(zf)
            self.z[zf] = z
            for n in z.namelist():
                m = re.match(r"[^/]+/(recording_[^/]+)/body_idx_(\d)/results/frame_(\d+)/000\.pkl$", n)
                if m:
                    self.where[m[1]][int(m[2])][int(m[3])] = (zf, n)

    def load(self, rec, body, frame):
        w = self.where[rec][body].get(frame)
        return None if w is None else pickle.load(io.BytesIO(self.z[w[0]].read(w[1])))


class Body:
    """gendered SMPL-X (as EgoBody fitted: 10 betas, 12 PCA hand components) -> our 30 joints + vertices"""

    def __init__(self, dev):
        import smplx
        from sx_people import SX_TO_OURS
        self.map = SX_TO_OURS
        self.m = {g: smplx.create(MODELS, model_type="smplx", gender=g, num_betas=10, num_expression_coeffs=10,
                                  use_pca=True, num_pca_comps=12, flat_hand_mean=True, batch_size=1).to(dev)
                  for g in ("male", "female")}
        self.dev = dev

    @torch.no_grad()
    def __call__(self, p):
        t = lambda k: torch.as_tensor(np.asarray(p[k], np.float32), device=self.dev)
        o = self.m[p["gender"]](**{k: t(k) for k in ("betas", "global_orient", "transl", "body_pose", "left_hand_pose",
                                                      "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose", "expression")})
        return o.joints[0, self.map].cpu().numpy(), o.vertices[0].cpu().numpy()


class Cams:
    """per recording and view: 4x4 master-colour -> this Kinect's depth camera, plus the remap onto the model grid"""

    def __init__(self):
        self.cal = zipfile.ZipFile(os.path.join(DL, "calibrations.zip"))
        self.names = set(self.cal.namelist())
        self.remaps = {}

    def to_depth(self, rec, view):
        if view == "master":
            T = np.eye(4)
        else:
            n = f"calibrations/{rec}/cal_trans/kinect_{KID[view]}to12_color.json"
            if n not in self.names:
                return None
            T = np.linalg.inv(np.array(json.loads(self.cal.read(n))["trans"]))  # master colour -> this colour camera
        c2d = np.array(json.load(open(os.path.join(PARAMS, f"kinect_{view}", "Color.json")))["ext_color2depth"])
        return c2d @ T

    def remap(self, view):
        if view not in self.remaps:
            cam = json.load(open(os.path.join(PARAMS, f"kinect_{view}", "IR.json")))
            K, dist = np.array(cam["camera_mtx"], float), np.array(cam["k"], float)
            u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            rays = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u)], -1).reshape(-1, 1, 3)
            pts, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, dist)
            mx = pts[:, 0, 0].reshape(H, W).astype(np.float32)
            my = pts[:, 0, 1].reshape(H, W).astype(np.float32)
            self.remaps[view] = (mx, my)
        return self.remaps[view]

    def model_depth(self, raw_mm, view):
        mx, my = self.remap(view)
        d = cv2.remap(raw_mm, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d[(d < 500) | (d > ZMAX_IN * 1000)] = 0
        return d


# ---------------------------------------------------------------- per-frame labels
def project(P):
    z = np.clip(P[:, 2], 0.05, None)
    return np.stack([P[:, 0] / z * FX + CX, P[:, 1] / z * FY + CY], -1)


def zbuffer(V):
    """vertices (n, 3) in the camera -> (H, W) nearest body depth in m (inf = no body), splatted 3x3"""
    uv = np.round(project(V)).astype(np.int64)
    zb = np.full((H, W), np.inf, np.float32)
    ok = (V[:, 2] > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    np.minimum.at(zb, (uv[ok, 1], uv[ok, 0]), V[ok, 2].astype(np.float32))
    return cv2.erode(np.where(np.isinf(zb), 1e9, zb).astype(np.float32), np.ones((3, 3), np.uint8))  # 3x3 min


def label_frame(D, people):
    """D (H, W) model-grid depth in mm; people: list of (joints (30, 3), vertices) in this depth camera.
    -> list of dicts (present people) or None (frame dropped)"""
    d = D.astype(np.float32) / 1000
    zbs = [zbuffer(V) for _, V in people]
    zb_all = np.minimum.reduce(zbs) if zbs else None
    out = []
    for k, (J, V) in enumerate(people):
        zb = zbs[k]
        mine = (zb < 1e8) & (zb <= zb_all + 1e-6)  # pixels where this body is the front-most body
        seen = mine & (d > 0) & (np.abs(d - zb) < 0.15)
        n_seen = int(seen.sum())
        if n_seen < GONE_PX:
            continue
        if n_seen < SEEN_PX:
            return None
        fit = float(np.median(np.abs(d[seen] - zb[seen]))) * 1000
        if fit > FIT_MM:
            return None
        uv = project(J)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (J[:, 2] > 0.1)
        if inside.sum() < 6:
            return None
        # visibility as the simulator labels it (depth_sim.labels): in a 5x5 window at the joint, at least half the
        # valid sensor pixels are this person's and their surface is no more than 20 cm in front of the joint
        vis = np.zeros(len(J), bool)
        for j in np.flatnonzero(inside):
            u, v = int(round(uv[j, 0])), int(round(uv[j, 1]))
            sl = (slice(max(v - 2, 0), v + 3), slice(max(u - 2, 0), u + 3))
            own, valid = seen[sl], d[sl] > 0
            if own.sum() > 0 and own.sum() >= 0.5 * max(valid.sum(), 1):
                vis[j] = d[sl][own].mean() > J[j, 2] - 0.2
        uvi = uv[inside] / [W, H]
        lo, hi = uvi.min(0), uvi.max(0)  # box as the simulator's: joints in frame + 5% margin
        pad = 0.05 * (hi - lo)
        lo, hi = np.clip(lo - pad, 0, 1), np.clip(hi + pad, 0, 1)
        out.append(dict(J=J.astype(np.float32), vis=vis, inside=inside, box=np.concatenate([(lo + hi) / 2, hi - lo]).astype(np.float32),
                        fit=fit, seen=n_seen))
    return out


class Source:
    def __init__(self, dev="cuda"):
        self.idx = zip_index()
        self.fits = Fits()
        self.body = Body(dev)
        self.cams = Cams()
        info = list(csv.DictReader(open(os.path.join(DL, "data_info_release.csv"))))
        self.info = {r["recording_name"]: r for r in info}
        self.f = open(ZIP, "rb")

    def recordings(self):
        return sorted({r for r, _ in self.idx if r in self.fits.where})

    def people_master(self, rec, frame):
        out = []
        for b in (0, 1):
            p = self.fits.load(rec, b, frame)
            if p is not None:
                out.append(self.body(p))
        return out

    def frame(self, rec, view, i, people_m=None):
        fr, off, cs, meth = self.idx[(rec, view)][i]
        T = self.cams.to_depth(rec, view)
        D = self.cams.model_depth(read_depth(self.f, off, cs, meth), view)
        pm = self.people_master(rec, fr) if people_m is None else people_m
        tf = lambda X: X @ T[:3, :3].T + T[:3, 3]
        people = [(tf(J), tf(V)) for J, V in pm]
        return fr, D, people


# ---------------------------------------------------------------- preview
BONES = [(29, 5), (29, 6), (5, 7), (7, 22), (6, 8), (8, 21), (29, 0), (9, 10), (5, 9), (6, 10), (9, 11), (11, 13),
         (13, 17), (13, 15), (10, 12), (12, 14), (14, 20), (14, 18)]


def draw(D, labels, title):
    d = D.astype(np.float32) / 1000
    img = cv2.applyColorMap((np.clip((d - 0.5) / 5.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    img[d == 0] = (40, 0, 40)
    cols = [(60, 220, 255), (255, 160, 40)]
    for k, p in enumerate(labels):
        uv = project(p["J"]).astype(int)
        c = cols[k % 2]
        for a, b in BONES:
            cv2.line(img, tuple(uv[a]), tuple(uv[b]), c, 2, cv2.LINE_AA)
        for j in range(30):
            if p["inside"][j]:
                if p["vis"][j]:
                    cv2.circle(img, tuple(uv[j]), 4, c, -1, cv2.LINE_AA)
                else:
                    cv2.circle(img, tuple(uv[j]), 5, (0, 0, 255), 1, cv2.LINE_AA)  # hidden joint: red ring
        x0, y0 = int((p["box"][0] - p["box"][2] / 2) * W), int((p["box"][1] - p["box"][3] / 2) * H)
        cv2.putText(img, f"{p['J'][[9, 10]].mean(0)[2]:.1f} m, fit {p['fit']:.0f} mm", (x0, max(y0 - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    cv2.putText(img, title, (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def preview(n=12, seed=3):
    S = Source()
    recs = [r for r in S.recordings() if split_of(r) == "train"]
    rng = np.random.default_rng(seed)
    os.makedirs("previews", exist_ok=True)
    tiles, stats = [], defaultdict(int)
    picks = [(recs[k], v) for k in rng.choice(len(recs), n, replace=False)
             for v in [rng.choice([vv for (r, vv) in S.idx if r == recs[k]])]]
    for rec, view in picks:
        L = S.idx[(rec, view)]
        for _ in range(20):
            i = int(rng.integers(len(L)))
            fr, D, people = S.frame(rec, view, i)
            if not people:
                stats["no fit for this frame"] += 1
                continue
            lab = label_frame(D, people)
            stats["kept" if lab is not None else "dropped"] += 1
            if lab is not None:
                break
        if lab is None:
            continue
        tiles.append(draw(D, lab, f"{rec[10:]}  {view}  frame {fr}"))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - 2, 3)]
    for k in range(0, len(rows), 2):
        cv2.imwrite(f"previews/egobody_{k // 2 + 1}.png", np.vstack(rows[k:k + 2]))
    print(dict(stats), len(tiles), "tiles")




# ---------------------------------------------------------------- build
def build(shard=0, nshard=1):
    """every frame of every camera of the recordings in this shard -> one depth_<rec>.bin (PNG, model grid, mm) +
    meta_<rec>.npz per recording (resumable: finished recordings are skipped)"""
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    S = Source("cpu")  # many single-core workers; SMPL-X for 2 people per frame is cheap on the CPU
    os.makedirs(OUT, exist_ok=True)
    done = set()
    for mf in glob.glob(os.path.join(OUT, "meta_*.npz")):
        done |= set(np.load(mf)["rec"].tolist())
    recs = [r for r in S.recordings() if r not in done][shard::nshard]
    t0 = __import__("time").time()
    for k, rec in enumerate(recs):
        M, pos, drops = defaultdict(list), 0, defaultdict(int)
        fb = open(os.path.join(OUT, f"depth_{rec}.bin.tmp"), "wb")
        views = sorted(v for (r, v) in S.idx if r == rec)
        T = {v: S.cams.to_depth(rec, v) for v in views}
        views = [v for v in views if T[v] is not None]
        byf = {v: {fr: (off, cs, meth) for fr, off, cs, meth in S.idx[(rec, v)]} for v in views}
        frames = sorted(set().union(*[set(b) for b in byf.values()]))
        for fr in frames:
            pm = S.people_master(rec, fr)
            if not pm:
                drops["no fit"] += len([v for v in views if fr in byf[v]])
                continue
            for v in views:
                if fr not in byf[v]:
                    continue
                D = S.cams.model_depth(read_depth(S.f, *byf[v][fr]), v)
                tf = lambda X: X @ T[v][:3, :3].T + T[v][:3, 3]
                lab = label_frame(D, [(tf(J), tf(V)) for J, V in pm])
                if lab is None:
                    drops["label check"] += 1
                    continue
                if not lab:
                    drops["nobody in view"] += 1
                    continue
                png = cv2.imencode(".png", D)[1].tobytes()
                fb.write(png)
                J = np.full((2, 30, 3), np.nan, np.float32)
                vis, ins = np.zeros((2, 30), bool), np.zeros((2, 30), bool)
                box, fit = np.zeros((2, 4), np.float32), np.full(2, np.nan, np.float32)
                for i, p in enumerate(lab[:2]):
                    J[i], vis[i], ins[i], box[i], fit[i] = p["J"], p["vis"], p["inside"], p["box"], p["fit"]
                for key, val in dict(off=pos, size=len(png), rec=rec, view=v, frame=fr, split=split_of(rec), n=len(lab),
                                     J=J, vis=vis, inside=ins, box=box, fit=fit).items():
                    M[key].append(val)
                pos += len(png)
        fb.close()
        os.replace(os.path.join(OUT, f"depth_{rec}.bin.tmp"), os.path.join(OUT, f"depth_{rec}.bin"))
        np.savez(os.path.join(OUT, f"meta_{rec}.npz"), **{kk: np.array(vv) for kk, vv in M.items()}, drops=json.dumps(drops))
        el = __import__("time").time() - t0
        print(f"{k + 1}/{len(recs)} {rec}: {len(M['off'])} frames, {el / 60:.1f} min, dropped {dict(drops)}", flush=True)
    print("done", flush=True)


# ---------------------------------------------------------------- data access
class EgoData:
    """all built frames of the given splits"""

    def __init__(self, splits=("train",)):
        M = defaultdict(list)
        self.files = []
        for mf in sorted(glob.glob(os.path.join(OUT, "meta_*.npz"))):
            z = np.load(mf)
            sh = len(self.files)
            self.files.append(np.memmap(mf.replace("meta_", "depth_").replace(".npz", ".bin"), np.uint8, "r"))
            keep = np.isin(z["split"], list(splits))
            for k in ("off", "size", "rec", "view", "frame", "split", "n", "J", "vis", "inside", "box", "fit"):
                M[k].append(z[k][keep])
            M["file"].append(np.full(keep.sum(), sh))
        self.m = {k: np.concatenate(v) for k, v in M.items()}
        self.N = len(self.m["off"])

    def depth_mm(self, i):
        f, o, s = self.files[self.m["file"][i]], int(self.m["off"][i]), int(self.m["size"][i])
        return cv2.imdecode(np.asarray(f[o:o + s]), cv2.IMREAD_UNCHANGED)


class EgoSet(EgoData):
    """training batches in the RealSet format (target["real"] = True), both people per frame, src = 1 (SMPL-X joint
    definition, moved onto ours by train_depth.correct_targets). EGO_POSE_W: rare poses drawn more often."""

    def __init__(self, dev):
        super().__init__(("train",))
        self.dev = dev
        self.seqs = sorted(set(self.m["rec"]))
        self.cdf = np.cumsum(self.weights())

    def weights(self):
        from pose_conditions import conditions
        pw = os.environ.get("EGO_POSE_W", "hand above shoulder:4,pointing:3,across body:4,arm toward/away camera:2,"
                                          "crossed arms:6,foot up:3,facing away:2")
        J = self.m["J"].reshape(-1, 30, 3)
        ok = np.isfinite(J).all((1, 2))
        mult = np.ones(len(J))
        Jo = J[ok]
        c = conditions(Jo, Jo[:, 29] - Jo[:, [9, 10]].mean(1), cam=True)
        mo = np.ones(len(Jo))
        for kv in pw.split(","):
            k, v = kv.rsplit(":", 1)
            mo *= np.where(c[k.strip()], float(v), 1.0)
        mult[ok] = np.minimum(mo, 16)
        w = mult.reshape(-1, 2).max(1)  # a frame is as interesting as its most interesting person
        for kv in pw.split(","):
            k = kv.rsplit(":", 1)[0].strip()
            hit = np.zeros(len(J), bool)
            hit[ok] = c[k]
            hit = hit.reshape(-1, 2).any(1)
            print(f"  EgoBody {k}: {hit.mean():.1%} of frames -> {w[hit].sum() / w.sum():.1%} of draws", flush=True)
        return w / w.sum()

    def __len__(self):
        return self.N

    def target(self, J, vis, ins, box):
        from model_depth import FLIP  # noqa: F401
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
        z = np.clip(J[..., 2], 0.1, None)
        u, v = (J[..., 0] / z * FX + CX) / W, (J[..., 1] / z * FY + CY) / H
        m = ins.astype(np.float32)
        root = (J[:, 9] + J[:, 10]) / 2
        n = len(J)
        return dict(box=t(box), kp2d=t(np.stack([u, v, m], -1)), abs3d=t(J), root=t(root), rel3d=t(J - root[:, None]),
                    vis=t(vis & ins), m3d=t(m), child=t(np.zeros(n)), src=torch.ones(n, dtype=torch.long, device=self.dev),
                    real=True)

    def batch(self, n, rng):
        from model_depth import FLIP
        xs, ts = [], []
        for _ in range(n):
            i = min(int(np.searchsorted(self.cdf, rng.random())), self.N - 1)
            D = self.depth_mm(i).astype(np.float32) / 1000
            k = int(self.m["n"][i])
            J, vis, ins, box = (self.m[a][i][:k].copy() for a in ("J", "vis", "inside", "box"))
            if rng.random() < 0.5:  # mirror (principal point = image centre)
                D = D[:, ::-1].copy()
                J[..., 0] *= -1
                J, vis, ins = J[:, FLIP], vis[:, FLIP], ins[:, FLIP]
                box[:, 0] = 1 - box[:, 0]
            x = torch.zeros(3, H, W)
            x[0] = torch.from_numpy(D) / ZMAX_IN
            xs.append(x)
            ts.append(self.target(J, vis, ins, box))
        return torch.stack(xs).to(self.dev), ts


class MixSet:
    """real batches: EgoBody with probability EGO_SHARE, otherwise UNIPD"""

    def __init__(self, ego, unipd, share):
        self.ego, self.unipd, self.share = ego, unipd, share
        self.seqs = list(ego.seqs) + list(unipd.seqs)

    def __len__(self):
        return len(self.ego) + len(self.unipd)

    def batch(self, n, rng):
        return (self.ego if rng.random() < self.share else self.unipd).batch(n, rng)


# ---------------------------------------------------------------- held-out scoring
CORE = list(range(23)) + [29]  # joints with the same meaning in SMPL-X and ours (no olecranon / cubitus / acromion)
U12 = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]  # hips, knees, ankles, shoulders, elbows, wrists (as UNIPD)


def _rigid_np(A, B):
    """B rotated + moved onto A (best fit)"""
    ma, mb = A.mean(0), B.mean(0)
    u, _, vt = np.linalg.svd((B - mb).T @ (A - ma))
    d = np.ones(3)
    d[2] = np.sign(np.linalg.det(u @ vt))
    return (B - mb) @ (u @ np.diag(d) @ vt) + ma


def correct(G, off):
    """SMPL-X joints -> our joint definition with the checkpoint's learned offsets (train_depth.correct_targets)"""
    if off is None:
        return G
    x = G[10] - G[9]
    x = x / np.linalg.norm(x)
    y = (G[5] + G[6]) / 2 - (G[9] + G[10]) / 2
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    R = np.stack([x, y, np.cross(x, y)], -1)
    return G - off @ R.T


@torch.no_grad()
def evaluate(m, splits=("test",), dev="cuda", bs=16, log=print, src_off=None, dump=None):
    """every frame of the held-out people. Per person present: found (a detection within 0.5 m of the pelvis),
    err12 (12 joints, rigid-aligned per person, as the UNIPD test), per-joint error after aligning the pelvis only
    (CORE joints; visible / hidden by the sensor), pelvis position error; per frame: false people (detections that
    match nobody). Labels are EgoBody's SMPL-X joints (small definition offsets vs ours are the same for every model)."""
    E = EgoData(splits)
    N = E.N
    R = dict(found=[], err12=[], j12=[], pel=[], jerr=[], jvis=[], false=[], vis_n=[])
    who = []  # per person: frame index, person index, err12 (nan if missed)
    for i0 in range(0, N, bs):
        ii = range(i0, min(i0 + bs, N))
        x = torch.zeros(len(ii), 3, H, W)
        for b, i in enumerate(ii):
            x[b, 0] = torch.from_numpy(E.depth_mm(i).astype(np.float32) / 1000 / ZMAX_IN)
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(x.to(dev))
        sc = o["score"].float().sigmoid().cpu().numpy()
        P = o["abs3d"].float().cpu().numpy()
        for b, i in enumerate(ii):
            det = [q for q in range(sc.shape[1]) if sc[b, q] > 0.5]
            used = set()
            for k in range(int(E.m["n"][i])):
                G, vis, ins = correct(E.m["J"][i][k], src_off), E.m["vis"][i][k], E.m["inside"][i][k]
                gp = G[[9, 10]].mean(0)
                best, bd = None, 0.5
                for q in det:
                    dd = np.linalg.norm(P[b, q, [9, 10]].mean(0) - gp)
                    if q not in used and dd < bd:
                        best, bd = q, dd
                R["found"].append(best is not None)
                if best is None:
                    who.append((i, k, np.nan))
                    continue
                used.add(best)
                Q = P[b, best]
                A = _rigid_np(G[U12], Q[U12])
                e12 = np.linalg.norm(A - G[U12], axis=1)
                R["err12"].append(e12.mean())
                who.append((i, k, e12.mean()))
                R["j12"].append(e12)
                R["pel"].append(bd)
                Qa = Q - Q[[9, 10]].mean(0) + gp
                R["jerr"].append(np.linalg.norm(Qa - G, axis=1))
                R["jvis"].append(np.where(ins, vis, -1))
            R["false"].append(len(det) - len(used))
        if (i0 // bs) % 200 == 0:
            log(f"  egobody {i0}/{N} frames", flush=True)
    if dump:
        np.save(dump, np.array(who, np.float64))
    je, jv = np.array(R["jerr"]), np.array(R["jvis"])
    from model_depth import _names
    per_joint = {}
    for j in CORE:
        v, h = je[jv[:, j] == 1, j], je[jv[:, j] == 0, j]
        per_joint[_names[j]] = dict(all=float(np.mean(je[jv[:, j] >= 0, j])) * 1000,
                                    visible=float(v.mean()) * 1000 if len(v) else None,
                                    hidden=float(h.mean()) * 1000 if len(h) else None, hidden_share=float(len(h) / max(len(h) + len(v), 1)))
    j12 = np.array(R["j12"]).mean(0) * 1000
    return dict(frames=N, people=len(R["found"]), found=float(np.mean(R["found"])),
                false_per_frame=float(np.mean(R["false"])), err12=float(np.mean(R["err12"])) * 1000,
                pelvis_pos=float(np.mean(R["pel"])) * 1000,
                core_pelvis_aligned=float(np.mean(je[:, CORE][jv[:, CORE] >= 0])) * 1000,
                j12={_names[j]: float(e) for j, e in zip(U12, j12)}, per_joint=per_joint)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        preview()
    elif sys.argv[1] == "build":
        build(*(int(a) for a in sys.argv[2:4]))
    elif sys.argv[1] == "eval":  # python egobody_set.py eval <checkpoint> [split]
        from model_depth import OneStageDepth
        ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
        m = OneStageDepth().cuda().eval()
        m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
        so = ck["src_off"][1].numpy() if isinstance(ck, dict) and "src_off" in ck else None
        r = evaluate(m, (sys.argv[3] if len(sys.argv) > 3 else "test",), src_off=so,
                     dump=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_archive", "egobody_people_" + os.path.basename(sys.argv[2]).replace(".pt", ".npy")))
        print(json.dumps(r, indent=1))
