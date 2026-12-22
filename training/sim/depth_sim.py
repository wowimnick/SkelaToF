"""Synthetic ToF depth frames on the GPU: random room + furniture + 0-5 MHR people + Femto Bolt-like noise.

People come from the pose bank (pose/shape labels already in data/full/v2), re-posed upright with random yaw,
standing on the floor at 1.5-6.5 m. Labels are exact (same mesh that is rendered).

    sim = DepthSim("train")          # or "val" (held-out poses)
    x, targets, raw = sim.batch(16)  # x (B, 2, 576, 640) model input; targets: list of dicts, camera frame, metres

Camera frame: x right, y down, z forward (OpenCV). World: y up, floor at y = 0.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import math
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

from mhr_body import MHRBody
from furniture import decorate_walls, furnish, office_chair, side_chair, place, subdivide, table, foot, Mesh, MOVABLE
from model_depth import BODY, CX, CY, FX, FY, H, W, L_HIP, R_HIP, IR_LOG, ir_input

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BANK_ROOT = os.path.join(HERE, "data", "full", "v2")
ZMIN, ZMAX = 0.5, 6.0  # input clip range (metres)
CHILD_P = 0.3  # share of people rendered as children (2-12 years)
IR_DROP = 0.15  # share of frames with the IR channel blanked, so the model never depends on it alone
FURN_P = 0.9  # share of rooms furnished with procedural furniture (chairs, tables, sofas, plants, coat racks ...)
CLOSE_P = float(os.environ.get("CLOSE_P", 0.25))  # close-range scenes: 1-3 people at 0.9-2.5 m, camera tilted
# down 8-28 deg, people often behind a table/workbench or cut off by the frame (real HA4M-style setups)
# barely visible people (IGNORE=1): fewer than IGN_PX valid depth pixels or < 3 visible joints are 'ignore' targets,
# neither required nor penalised (a prediction on them is fine, missing them is fine). Off: such people under 150 px are
# dropped and the rest are full targets, as before.
IGNORE = int(os.environ.get("IGNORE", 0))
IGN_PX = int(os.environ.get("IGN_PX", 600))
SPRITE_OCC = float(os.environ.get("SPRITE_OCC", 0.3))  # BEDLAM person ignored above this share of in-frame joints that vanished (background seen where the body should be)
SCAN_P = float(os.environ.get("SCAN_P", 0.0))  # scenes set in a real scanned room (ARKitScenes, see prep_scans.py)
SCAN_DIR = os.environ.get("SCAN_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "real_data",
                                                    "arkitscenes", "rooms"))
_SCAN_PATHS, _SCAN_CACHE = None, {}
# CMU motion capture fitted to MHR (cmu_mocap.py, prep_mocap_bank.py): training only, appended after the pose bank.
# Rows carry a gravity tilt (axis-angle in pose[3:6], heading removed) so lying/crawling bodies are not stood upright.
MOCAP_P = float(os.environ.get("MOCAP_P", 0.0))
MOCAP_BANK = os.path.join(HERE, "..", "real_data", "cmu_mocap", "bank.npz")
_MOCAP_N = None
_MOCAP_CDF = None  # rare-pose weighting of the mocap bank (prep_mocap_bank.py "weight"), as a cumulative sum
# Generated leg / jump poses (build_gen_bank.py, leg_poses.py): training only, appended after the mocap bank.
GEN_P = float(os.environ.get("GEN_P", 0.0))
# Share of mocap people given a body shape from the main bank instead of the recorded subject's (CMU has ~110 people;
# the main bank ~72k). Joint angles are kept; donors come from the central 90% of builds to limit arm/torso clipping.
SHAPE_MIX = float(os.environ.get("SHAPE_MIX", 0.0))
GEN_BANK = os.path.join(HERE, "..", "real_data", "gen_bank.npz")
_GEN_N = None


def _banks():
    """(mocap rows, generated rows) appended to the training pose bank, in that order: [main | mocap | generated]."""
    global _MOCAP_N, _MOCAP_CDF, _GEN_N
    if _MOCAP_N is None:
        _MOCAP_N, _GEN_N = 0, 0
        if MOCAP_P > 0 and os.path.exists(MOCAP_BANK):
            mb = np.load(MOCAP_BANK)
            _MOCAP_N = len(mb["pose"])
            w = mb["weight"].astype(np.float64) if "weight" in mb.files else np.ones(_MOCAP_N)
            lw = MOCAP_BANK.replace("bank.npz", "bank_legw.npy")
            if int(os.environ.get("LEG_FOCUS", 0)) and os.path.exists(lw):  # leg-layout coverage (prep_leg_weights.py)
                w = np.load(lw).astype(np.float64)
            pw = MOCAP_BANK.replace("bank.npz", "bank_posew.npy")
            if int(os.environ.get("POSE_FOCUS", 0)) and os.path.exists(pw):  # target poses (prep_pose_focus.py)
                w = np.load(pw).astype(np.float64)
            _MOCAP_CDF = np.cumsum(w / w.sum())
        if GEN_P > 0 and os.path.exists(GEN_BANK):
            _GEN_N = len(np.load(GEN_BANK)["pose"])
    return _MOCAP_N, _GEN_N
HARD_P = float(os.environ.get("HARD_P", 0.0))  # training only: share of people drawn from the hard-pose list
_HARD = None


def pick_pose(obj, g):
    """Pose-bank index. In training scene workers (obj.hard_ok), HARD_P of people come from hard_idx_train.npy:
    crouching, kneeling, bending, chair-height sitting, hands above head (prep_hard_poses.py)."""
    global _HARD
    if (MOCAP_P > 0 or GEN_P > 0) and getattr(obj, "hard_ok", False):
        nm, ng = _banks()
        base = len(obj.pose) - nm - ng  # [main | mocap | generated]
        r = g.random()
        if ng and base > 0 and r < GEN_P:
            return int(base + nm + g.integers(ng))
        if nm and base > 0 and r < GEN_P + MOCAP_P:  # rare limb layouts drawn more often
            return int(base + min(int(np.searchsorted(_MOCAP_CDF, g.random())), nm - 1))
    if HARD_P > 0 and getattr(obj, "hard_ok", False):
        if _HARD is None:
            f = os.path.join(BANK_ROOT, "hard_idx_train.npy")
            _HARD = np.load(f) if os.path.exists(f) else np.zeros(0, np.int64)
        if len(_HARD) and len(obj.pose) > _HARD.max() and g.random() < HARD_P:  # (list indexes the training bank)
            return int(_HARD[int(g.integers(len(_HARD)))])
    if getattr(obj, "hard_ok", False) and (MOCAP_P > 0 or GEN_P > 0):  # main bank only (the appended banks have their own share)
        nm, ng = _banks()
        return int(g.integers(max(len(obj.pose) - nm - ng, 1)))
    return int(g.integers(len(obj.pose)))


def bounce(g):
    """Height of a trampoline jumper's lowest point above the mat: 30% on / in the mat (0 -> sinks in), 70% in the air,
    caught at a random moment of a bounce with peak height 0.25-1.4 m (h = H (1 - t^2), t uniform: mostly near the top,
    as a camera sees real bouncing)."""
    if g.random() < 0.3:
        return 0.0
    t = g.uniform(-1, 1)
    return float(g.uniform(0.25, 1.4) * (1 - t * t))


def pick_jump_pose(obj, g):
    """Jumpers: rows of the generated leg / jump bank (trampoline bounces, tuck / star jumps, hops) or mocap."""
    nm, ng = _banks()
    base = len(obj.pose) - nm - ng
    if ng and base > 0 and g.random() < 0.65:
        return int(base + nm + g.integers(ng))
    return pick_pose(obj, g)


def _load_scan(path):
    """(v, f, lum, free-cell xz centres, floor-edge xz centres) of one prepared room, cached per process."""
    if path not in _SCAN_CACHE:
        from scipy import ndimage
        d = np.load(path)
        cell, lo = float(d["cell"]), d["lo"]
        xz = lambda mask: lo + (np.argwhere(mask) + 0.5) * cell
        # camera spots: free floor within 0.9 m of the floor's edge (against a wall, as a mounted sensor would be)
        edge = d["free"] & ~ndimage.binary_erosion(d["floor"], iterations=9)
        if len(_SCAN_CACHE) >= 12:
            _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)))
        # people stand where the nearest wall/furniture (0.15-1.9 m high) is at least 0.35 m away, so outstretched
        # arms and strides do not sink into it; fall back to the plain free floor in cramped rooms
        clear = ndimage.distance_transform_edt(~d["occ"]) * cell
        roomy = d["free"] & (clear >= 0.35)
        spots = roomy if roomy.sum() >= 10 else d["free"]
        _SCAN_CACHE[path] = (d["v"], d["f"].astype(np.int64), d["lum"].astype(np.float32), xz(spots), xz(edge),
                             d["occ"], lo, cell)
    return _SCAN_CACHE[path]


def scan_paths():
    global _SCAN_PATHS
    if _SCAN_PATHS is None:
        _SCAN_PATHS = sorted(glob.glob(os.path.join(SCAN_DIR, "*.npz"))) if SCAN_P > 0 else []
    return _SCAN_PATHS


WALL_P = 0.85  # share of rooms whose walls carry items (pictures, doors, windows, curtains, coats ...)
# Sensor model v3 (sim_vs_real.py against real Azure Kinect footage, 2026-12-03): the v2 sensor was ~2x too noisy per pixel
# (independent noise per pixel; the real depth engine smooths, so real noise is lower and spatially correlated) and
# dropped 2-5x too many pixels, scattered as speckle (per-pixel decisions on a noisy IR reading). Real dropout comes in
# coherent patches: weak returns (dark / far surfaces), grazing angles, depth edges. Off by default (SIM_V3=0) so the
# run in progress keeps the v2 sensor if it restarts; module global so tests can switch it.
SIM_V3 = int(os.environ.get("SIM_V3", 0))
V3_NOISE = float(os.environ.get("V3_NOISE", 0.5))
# Next-run scene / people options (all off by default, so the current training is unchanged):
SX_P = float(os.environ.get("SX_P", 0.0))          # share of people that are SMPL-X people (AMASS motion, BEDLAM outfit, hair)
CAM_WIDE = int(os.environ.get("CAM_WIDE", 0))      # camera heights up to 3.2 m and pitches up to ~45 deg (high mounts)
CROWD_P = float(os.environ.get("CROWD_P", 0.0))
SPRITE_P = float(os.environ.get("SPRITE_P", 0.0))
TRAMP_P = float(os.environ.get("TRAMP_P", 0.0))
REALBG_P = float(os.environ.get("REALBG_P", 0.0))  # share of scenes set in a REAL empty room (build_realbg.py; not UNIPD)
REALBG = os.environ.get("REALBG", os.path.join("G:" + os.sep, "depth_data", "realbg.npz"))
_RBG = None


def realbg():
    global _RBG
    if _RBG is None:
        _RBG = {}
        if os.path.exists(REALBG):
            z = np.load(REALBG)
            _RBG = {k: z[k] for k in z.files}
    return _RBG  # share of scenes in a trampoline park (beds, mats, nets, foam pit)  # share of scenes whose people are BEDLAM 2.0 people (bedlam_sprites.py)
SPRITE_DIR = os.environ.get("SPRITE_DIR", (_os.environ.get("KJT_DATA", "kjt_data") + r"\bedlam2\sprites"))
_SPRITES = None


def sprites():
    """BEDLAM people layers, loaded once per process: list of (job, dict of arrays)."""
    global _SPRITES
    if _SPRITES is None:
        _SPRITES = []
        for f in sorted(glob.glob(os.path.join(SPRITE_DIR, "*.npz"))):
            z = np.load(f)
            _SPRITES.append((os.path.basename(f)[:-4], {k: z[k] for k in z.files}))
    return _SPRITES


def sprite_layer(job_i, k):
    """-> depth (H, W) metres of the BEDLAM people (0 elsewhere), pid (H, W) uint8, lum (H, W) uint8, joints (P, 30, 3)"""
    _, z = sprites()[job_i]
    y0, x0, h, w = z["box"][k]
    o = int(z["off"][k])
    d = np.zeros((H, W), np.float32)
    pd = np.zeros((H, W), np.uint8)
    lu = np.zeros((H, W), np.uint8)
    d[y0:y0 + h, x0:x0 + w] = z["depth"][o:o + h * w].reshape(h, w) / 1000.0
    pd[y0:y0 + h, x0:x0 + w] = z["pid"][o:o + h * w].reshape(h, w)
    lu[y0:y0 + h, x0:x0 + w] = z["lum"][o:o + h * w].reshape(h, w)
    J = z["joints"][k]
    return d, pd, lu, J[~np.isnan(J).any((1, 2))]    # share of scenes whose people stand in a tight group (contact allowed)  # per-pixel noise relative to v2
V3_THR = float(os.environ.get("V3_THR", 2.0))
V3_GRAZE = float(os.environ.get("V3_GRAZE", 3.85))  # tan(incidence) where edge-on dropout starts  # weak-return threshold (IR counts, + up to the same again per frame)


def _blur(x, k):
    """Box blur of (B, H, W) with an odd kernel k, edges replicated."""
    return F.avg_pool2d(F.pad(x[:, None], (k // 2,) * 4, mode="replicate"), k, 1)[:, 0]


def _coherent_uniform(B, dev, gen, cell, pix=0.5):
    """(B, H, W) values that are ~uniform(0, 1) per pixel but vary smoothly over ~`cell` pixels, plus a little
    per-pixel jitter (weight `pix`): thresholding it drops patches, not speckle."""
    g = F.interpolate(torch.randn(B, 1, H // cell + 2, W // cell + 2, device=dev, generator=gen), size=(H, W),
                      mode="bicubic", align_corners=False)[:, 0]
    g = (g - g.mean((1, 2), keepdim=True)) / g.std((1, 2), keepdim=True).clamp(min=1e-6)
    g = (g * math.sqrt(1 - pix ** 2) + pix * torch.randn(g.shape, device=dev, generator=gen))
    return 0.5 * (1 + torch.erf(g / math.sqrt(2)))


IR_GAIN = 2500.0  # active-IR counts = gain * reflectance * cos / r^2; fitted to walls at 2.5-6 m in a real Azure Kinect recording


# ---------------------------------------------------------------- geometry helpers
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)


def vertex_normals(v, faces):
    """v (P, V, 3), faces (F, 3) -> unit normals (P, V, 3)."""
    a, b, c = v[:, faces[:, 0]], v[:, faces[:, 1]], v[:, faces[:, 2]]
    fn = torch.cross(b - a, c - a, dim=-1)
    n = torch.zeros_like(v)
    for k in range(3):
        n.index_add_(1, faces[:, k], fn)
    return F.normalize(n, dim=-1)


def rasterize(tri, key_id, frame, B, intr, out, mult=16):
    """Z-buffer triangles into out (B*H*W,) int64 keys = depth_mm * mult + id (min wins).

    tri (T, 3, 3) camera-frame vertices, key_id (T,) person id 1..15 (or any id < mult), frame (T,) frame index.
    intr (B, 4). Pixel centres are at integer coordinates.
    """
    z = tri[..., 2]
    ok = (z > 0.2).all(1)
    tri, key_id, frame, z = tri[ok], key_id[ok], frame[ok], z[ok]
    fx, fy, cx, cy = intr[frame].unbind(-1)
    u = tri[..., 0] / z * fx[:, None] + cx[:, None]
    v = tri[..., 1] / z * fy[:, None] + cy[:, None]
    u0 = u.min(1).values.ceil().clamp(0, W - 1)
    u1 = u.max(1).values.floor().clamp(0, W - 1)
    v0 = v.min(1).values.ceil().clamp(0, H - 1)
    v1 = v.max(1).values.floor().clamp(0, H - 1)
    sx, sy = (u1 - u0 + 1).long(), (v1 - v0 + 1).long()
    area = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])
    good = (sx > 0) & (sy > 0) & (area.abs() > 1e-9) & (u.max(1).values >= 0) & (u.min(1).values <= W - 1) & (
        v.max(1).values >= 0) & (v.min(1).values <= H - 1)
    size = torch.maximum(sx, sy)
    prev = 0
    for K in (1, 2, 4, 8, 16, 32, 64, 128):
        sel = good & (size > prev) & (size <= K)
        prev = K
        if not sel.any():
            continue
        oy, ox = torch.meshgrid(torch.arange(K, device=tri.device), torch.arange(K, device=tri.device), indexing="ij")
        ox, oy = ox.flatten()[None], oy.flatten()[None]
        uu, vv, zz, ar = u[sel], v[sel], z[sel], area[sel]
        px = u0[sel, None] + ox
        py = v0[sel, None] + oy
        m = (ox < sx[sel, None]) & (oy < sy[sel, None])

        def edge(i, j):  # signed area of (vertex i, vertex j, pixel)
            return (uu[:, j, None] - uu[:, i, None]) * (py - vv[:, i, None]) - (px - uu[:, i, None]) * (
                vv[:, j, None] - vv[:, i, None])

        w0 = edge(1, 2) / ar[:, None]
        w1 = edge(2, 0) / ar[:, None]
        w2 = edge(0, 1) / ar[:, None]
        e = -1e-5
        m &= (w0 >= e) & (w1 >= e) & (w2 >= e)
        invz = w0 / zz[:, 0, None] + w1 / zz[:, 1, None] + w2 / zz[:, 2, None]
        depth = 1 / invz.clamp(min=1e-6)
        key = (depth * 1000).long() * mult + key_id[sel, None]
        idx = frame[sel, None] * (H * W) + py.long() * W + px.long()
        out.scatter_reduce_(0, idx[m], key[m], "amin")


def render_room(rooms, Rwc, cams, intr, dev):
    """Analytic ray casting of planes and yawed boxes. Returns depth keys (B*H*W,) int64 with id 0."""
    B = len(rooms)
    vs, us = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
    out = []
    for b in range(B):
        fx, fy, cx, cy = intr[b].tolist()
        dc = torch.stack([(us - cx) / fx, (vs - cy) / fy, torch.ones_like(us)], -1).reshape(-1, 3)
        d = dc @ torch.as_tensor(Rwc[b], device=dev)  # world dirs (Rwc^T applied to row vectors)
        o = torch.as_tensor(cams[b], device=dev)
        r = rooms[b]
        t = torch.full((H * W,), 1e9, device=dev)

        def plane(axis, val, t):
            with torch.no_grad():
                tt = (val - o[axis]) / d[:, axis]
                return torch.where((tt > 0) & torch.isfinite(tt), torch.minimum(t, tt), t)

        t = plane(1, 0.0, t)  # floor
        if r["ceiling"] is not None:
            t = plane(1, r["ceiling"], t)
        for axis, val in r["walls"]:
            t = plane(axis, val, t)
        for bx in r["boxes"]:  # (cx, cz, yaw, sx, sy, sz): centre on floor, half sizes
            R = torch.as_tensor(rot_y(-bx[2]), device=dev)
            c = torch.tensor([bx[0], bx[4], bx[1]], device=dev)
            oo = (o - c) @ R.T
            dd = d @ R.T
            half = torch.tensor([bx[3], bx[4], bx[5]], device=dev)
            inv = 1 / torch.where(dd.abs() < 1e-9, torch.full_like(dd, 1e-9), dd)
            t1, t2 = (-half - oo) * inv, (half - oo) * inv
            tn = torch.minimum(t1, t2).max(-1).values
            tf = torch.maximum(t1, t2).min(-1).values
            hit = (tn <= tf) & (tn > 0)
            t = torch.where(hit, torch.minimum(t, tn), t)
        key = torch.where(t < 50, (t * 1000).long() * 16, torch.full_like(t, 2**40, dtype=torch.long))
        out.append(key)
    return torch.cat(out)


# ---------------------------------------------------------------- children
def stature(v, k):
    """Standing height of a (possibly posed) body from its bone lengths: sole->ankle + legs + pelvis->neck + head.

    v (V, 3) verts, k (30, 3) BODY keypoints. Returns (height, parts) with parts used to re-proportion the body."""
    pel = (k[L_HIP] + k[R_HIP]) / 2
    leg = ((k[9] - k[11]).norm() + (k[11] - k[13]).norm() + (k[10] - k[12]).norm() + (k[12] - k[14]).norm()) / 2
    foot = 0.045 * leg / 0.80 + 0.03  # ankle joint above the sole (~7.5 cm adult)
    torso = (k[29] - pel).norm()
    hc = (k[3] + k[4]) / 2
    up = F.normalize(hc - k[29], dim=0)
    near = (v - hc).norm(dim=-1) < 0.25
    head = ((v[near] - k[29]) @ up).max()
    return leg + foot + torso + head, dict(leg=leg + foot, torso=torso, head=head)


def childify(v, k, age, g, rest=None):
    """Re-proportion an adult MHR body into a child of `age` years (2-12): stature, head size, leg/arm length, girth.

    Bones are scaled along the kinematic chain from the pelvis, so the pose (joint angles) is kept. Each vertex follows
    a soft blend of its nearest bone segments: it keeps its position along the bone and its offset from it scaled by
    girth. Keypoints go through the same mapping, so labels stay exact for the rendered mesh.
    Proportions (fraction of stature): head 1/5 at 2 y -> 1/7 at 12 y, legs (hip to sole) 0.40 -> 0.48;
    stature 0.87 m at 2 y -> 1.50 m at 12 y (+-6 %), close to WHO/CDC median growth curves.
    rest = (verts, keypoints) of the same body in the rest pose, used to decide which bone each vertex follows.
    """
    U = lambda a, b: float(g.uniform(a, b))
    Hs, parts = stature(v, k)
    Ht = (0.87 + 0.063 * (age - 2)) * U(0.94, 1.06)
    # Change each part's share of stature by the child/adult ratio (adult: head 1/7.5, legs 0.485), so the result
    # does not depend on exactly where the neck keypoint sits.
    fh = (parts["head"] / Hs) * (1 / (5 + 0.2 * (age - 2))) * 7.5
    fl = (parts["leg"] / Hs) * (0.40 + 0.008 * (age - 2)) / 0.485
    s = Ht / Hs
    k_head = fh * Ht / parts["head"]
    k_leg = fl * Ht / parts["leg"]
    k_torso = (1 - fh - fl) * Ht / parts["torso"]
    k_arm = s * (0.93 + 0.007 * (age - 2)) * U(0.97, 1.03)
    k_shw, k_hipw = s * U(0.93, 1.05), s * U(0.95, 1.08)
    k_g = s * (1.12 - 0.012 * (age - 2)) * U(0.92, 1.1)  # toddlers are relatively stockier

    pel = (k[L_HIP] + k[R_HIP]) / 2
    n = k.clone()
    n[L_HIP], n[R_HIP] = pel + k_hipw * (k[L_HIP] - pel), pel + k_hipw * (k[R_HIP] - pel)
    for hip, knee, ank, feet in ((9, 11, 13, (15, 16, 17)), (10, 12, 14, (18, 19, 20))):
        n[knee] = n[hip] + k_leg * (k[knee] - k[hip])
        n[ank] = n[knee] + k_leg * (k[ank] - k[knee])
        for f in feet:
            n[f] = n[ank] + k_leg * (k[f] - k[ank])
    n[29] = pel + k_torso * (k[29] - pel)
    for sho, acr, elb, extra, wri in ((5, 27, 7, (23, 25), 22), (6, 28, 8, (24, 26), 21)):
        n[sho] = n[29] + k_shw * (k[sho] - k[29])
        n[acr] = n[29] + k_shw * (k[acr] - k[29])
        n[elb] = n[sho] + k_arm * (k[elb] - k[sho])
        for e in extra:
            n[e] = n[elb] + k_arm * (k[e] - k[elb])
        n[wri] = n[elb] + k_arm * (k[wri] - k[elb])
    for j in range(5):  # face points scale with the head about the neck
        n[j] = n[29] + k_head * (k[j] - k[29])

    A, Bp = _segs(k)
    A2, B2 = _segs(n)  # same construction on the new skeleton (hand/toe ends scale with their bones)
    ab = Bp - A
    t = (((v[:, None] - A[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-8)[None]).clamp(0, 1)
    q = A[None] + t[..., None] * ab[None]
    cand = A2[None] + t[..., None] * (B2 - A2)[None] + k_g * (v[:, None] - q)
    cand = torch.cat([cand, (n[29] + k_head * (v - k[29]))[:, None]], 1)
    # Which bone a vertex belongs to is decided on the rest-pose mesh (same vertex order), where limbs are apart.
    # Deciding it on the posed mesh lets a hand resting on the face or an arm across the chest grab the wrong vertices.
    vr, kr = rest if rest is not None else (v, k)
    w = _bone_weights(vr, kr)
    return (w[..., None] * cand).sum(1), n, Ht


def _segs(k):
    """Bone segments (start, end) from BODY keypoints: spine, pelvis, shoulder girdle, arms, legs, hands, feet."""
    pel = (k[L_HIP] + k[R_HIP]) / 2
    a = [k[29], k[L_HIP], k[5]]
    b = [pel, k[R_HIP], k[6]]
    for i, j in ((5, 7), (6, 8), (7, 22), (8, 21), (9, 11), (10, 12), (11, 13), (12, 14)):
        a.append(k[i])
        b.append(k[j])
    for e, w in ((7, 22), (8, 21)):
        a.append(k[w])
        b.append(k[w] + 0.45 * (k[w] - k[e]))
    for ank, (i, j) in ((13, (15, 16)), (14, (18, 19))):
        a.append(k[ank])
        b.append((k[i] + k[j]) / 2)
    return torch.stack(a), torch.stack(b)


def _bone_weights(v, k):
    """Soft assignment of vertices to the segments of _segs plus the head (last column)."""
    A, Bp = _segs(k)
    ab = Bp - A
    t = (((v[:, None] - A[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-8)[None]).clamp(0, 1)
    dist = (v[:, None] - (A[None] + t[..., None] * ab[None])).norm(dim=-1)
    hc = (k[3] + k[4]) / 2
    dist = torch.cat([dist, ((v - hc).norm(dim=-1) - 0.07)[:, None]], 1)
    return torch.softmax(-(dist - dist.min(1, keepdim=True).values) / 0.015, 1)


# ---------------------------------------------------------------- the simulator
def _scene_worker(args):
    """Worker process: sample k scenes (room, people placement, furniture) and pre-split the furniture meshes."""
    import types
    seed, n_pose, k = args
    dummy = types.SimpleNamespace(rng=np.random.default_rng(seed), pose=range(n_pose), hard_ok=True)
    out = []
    for _ in range(k):
        s = DepthSim.sample_scene(dummy)
        for it in s["room"]["furn"]:
            if getattr(it["mesh"], "_sub", None) is None:  # scanned rooms arrive already split
                it["mesh"]._sub = subdivide(*it["mesh"].arrays())
        out.append(s)
    return out


class DepthSim:
    def __init__(self, split="train", device="cuda", seed=None):
        self.dev = device
        recs = []
        for f in sorted(glob.glob(os.path.join(BANK_ROOT, "*.pkl"))):
            recs += pickle.load(open(f, "rb"))
        want_val = split == "val"
        P = [r["pose"] for r in recs if bool(r["val"]) == want_val]
        S = [r["shape"] for r in recs if bool(r["val"]) == want_val]
        self.pose = np.concatenate(P).astype(np.float32)
        self.shape = np.concatenate(S).astype(np.float32)
        self.pose[:, :6] = 0  # canonical: no global translation / rotation
        self.air = np.zeros(len(self.pose), np.float32)  # lowest point above the floor (m): jumps / mid-air
        self.gen_lo = None  # first generated row (no automatic seat under those people)
        if split == "train" and MOCAP_P > 0 and os.path.exists(MOCAP_BANK):
            mb = np.load(MOCAP_BANK)
            self.pose = np.concatenate([self.pose, mb["pose"].astype(np.float32)])
            self.shape = np.concatenate([self.shape, mb["shape"].astype(np.float32)])
            ma = mb["air"].astype(np.float32) if "air" in mb.files else np.zeros(len(mb["pose"]), np.float32)
            self.air = np.concatenate([self.air, ma])
            print(f"DepthSim[{split}]: + {len(mb['pose'])} mocap poses (MOCAP_P {MOCAP_P}, "
                  f"{(ma > 0.05).sum()} in the air)", flush=True)
        if split == "train" and GEN_P > 0 and os.path.exists(GEN_BANK):
            gb = np.load(GEN_BANK)
            self.gen_lo = len(self.pose)
            self.pose = np.concatenate([self.pose, gb["pose"].astype(np.float32)])
            self.shape = np.concatenate([self.shape, gb["shape"].astype(np.float32)])
            self.air = np.concatenate([self.air, gb["air"].astype(np.float32)])
            print(f"DepthSim[{split}]: + {len(gb['pose'])} generated leg/jump poses (GEN_P {GEN_P})", flush=True)
        self.body = MHRBody(device)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(self.rng.integers(1 << 31)))
        self.ir_rng = np.random.default_rng(None if seed is None else seed + 7919)
        self.ir_gen = torch.Generator(device=device)
        self.ir_gen.manual_seed(int(self.ir_rng.integers(1 << 31)))
        print(f"DepthSim[{split}]: {len(self.pose)} people in pose bank", flush=True)

    def start_workers(self, n=3, chunk=16, ahead=6):
        """Generate scenes in n worker processes (training only; evaluation stays in-process and reproducible)."""
        import collections
        import multiprocessing as mp
        if n <= 0:
            return
        self._pool = mp.get_context("spawn").Pool(n)
        self._pending = collections.deque()
        self._ready = collections.deque()
        self._chunk, self._ahead = chunk, ahead
        for _ in range(ahead):
            self._submit()

    def _submit(self):
        seed = int(self.rng.integers(1 << 62))
        self._pending.append(self._pool.apply_async(_scene_worker, ((seed, len(self.pose), self._chunk),)))

    def _next_scenes(self, B):
        while len(self._ready) < B:
            self._ready.extend(self._pending.popleft().get())
            self._submit()
        return [self._ready.popleft() for _ in range(B)]

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)
        self.gen.manual_seed(seed)
        self.ir_rng = np.random.default_rng(seed + 7919)
        self.ir_gen.manual_seed(seed + 7919)

    # ---- scene sampling (CPU)
    def scan_scene(self, g):
        """People inside a real scanned room: camera near the room's edge at 1.0-2.6 m, aimed into the room;
        people on free floor in view. Returns None if this room/camera gives no usable spot (caller falls back)."""
        v, f, lum, free, edge, occ, lo, cell = _load_scan(scan_paths()[int(g.integers(len(scan_paths())))])
        if len(free) < 10 or len(edge) == 0:
            return None
        c = edge[int(g.integers(len(edge)))]
        d = np.linalg.norm(free - c, axis=1)
        cand = free[(d > 1.2) & (d < 6.0)]
        if len(cand) < 5:
            return None

        def clear(p):  # line of sight over the floor plan: furniture/walls (0.15-1.9 m) block at most 10% of it
            t = np.linspace(0.3 / max(np.linalg.norm(p - c), 0.3), 1, 24)
            ij = np.clip(((c + t[:, None] * (p - c) - lo) / cell).astype(int), 0, np.array(occ.shape) - 1)
            return occ[ij[:, 0], ij[:, 1]].mean() <= 0.1

        for _ in range(8):
            tgt = cand[int(g.integers(len(cand)))]
            if clear(tgt):
                break
        else:
            return None
        aim = tgt - c
        psi = math.atan2(aim[0], aim[1]) + math.radians(g.normal(0, 10))
        cs, sn = math.cos(psi), math.sin(psi)
        loc = lambda p: np.stack([(p[:, 0] - c[0]) * cs - (p[:, 1] - c[1]) * sn,
                                  (p[:, 0] - c[0]) * sn + (p[:, 1] - c[1]) * cs], 1)  # (x right, z forward)
        lc = loc(cand)
        inview = (lc[:, 1] > 0.9) & (np.abs(lc[:, 0]) < 0.95 * lc[:, 1] * (W / 2) / FX)
        spots = lc[inview]
        n = int(g.choice(5, p=[0.08, 0.27, 0.27, 0.25, 0.13]))
        people = []
        for k in g.permutation(len(spots))[:200]:
            if len(people) == n:
                break
            x, z = map(float, spots[k])
            if any((x - p["x"]) ** 2 + (z - p["z"]) ** 2 < 0.75 ** 2 for p in people):
                continue
            people.append(dict(x=x, z=z, yaw=g.uniform(-math.pi, math.pi),
                               tilt=(math.radians(g.normal(0, 4)), math.radians(g.normal(0, 4))),
                               scale=g.uniform(0.92, 1.08), idx=pick_pose(self, g),
                               inflate=g.uniform(0, 0.025), hair=g.random() < 0.35,
                               child=float(g.uniform(2, 12)) if g.random() < CHILD_P else None))
            if people[-1]["child"] is not None:
                people[-1]["scale"] = 1.0
        if n and not people:
            return None
        h = g.uniform(1.0, 2.6)
        zt = float(np.median([p["z"] for p in people])) if people else 3.0
        pitch = math.atan2(h - 0.9, zt) + math.radians(g.uniform(-6, 6))
        roll = math.radians(g.uniform(-3, 3))
        Rwc = rot_z(roll) @ rot_x(pitch) @ np.diag([1, -1, 1]).astype(np.float32)
        # room into the camera-centred frame; 850 nm reflectance from the scan's colour, randomised per scene
        vl = v.copy()
        vl[:, [0, 2]] = loc(v[:, [0, 2]])
        alb = np.clip(g.uniform(0.5, 1.1) * lum ** g.uniform(0.6, 1.4) + g.normal(0, 0.015, len(lum)), 0.02, 0.95)
        # keep only triangles the camera can see (most of a room is behind or beside it): cuts the GPU raster load
        cam = np.array([0, h, 0], np.float32)
        vc = (vl - cam) @ Rwc.T
        zc = vc[:, 2]
        zs = np.maximum(zc, 0.05)
        un, vn = vc[:, 0] / zs * FX + CX, vc[:, 1] / zs * FY + CY
        fz, fu, fv = zc[f], un[f], vn[f]
        front = fz.max(1) > 0.05
        crossing = fz.min(1) <= 0.05  # straddles the image plane: keep (cannot project it reliably)
        inimg = (fu.max(1) > -64) & (fu.min(1) < W + 64) & (fv.max(1) > -64) & (fv.min(1) < H + 64)
        keep = front & (crossing | inimg)
        if os.environ.get("NO_CULL"):  # testing: render the full room
            keep[:] = True
        m = Mesh()
        m._sub = (vl.astype(np.float32), f[keep], alb[keep].astype(np.float32))
        return dict(Rwc=Rwc, cam=cam, intr=np.array([FX, FY, CX, CY], np.float32),
                    people=people, room=dict(walls=[], ceiling=None, boxes=[],
                                             furn=[dict(kind="scan", mesh=m, x=0.0, z=0.0, yaw=0.0, foot=0.0)]))

    def realbg_scene(self, g):
        """People on the floor of a real empty room: camera height / pitch / roll from the room's floor; a person is
        placed only where the real room shows free floor up to above head height (nothing solid in front of them)."""
        R = realbg()
        bi = int(g.integers(len(R["cam"])))
        h, pitch, roll = [float(v) for v in R["cam"][bi]]
        Rwc = rot_z(roll) @ rot_x(pitch) @ np.diag([1, -1, 1]).astype(np.float32)
        cam = np.array([0, h, 0], np.float32)
        D = R["depth"][bi].astype(np.float32) / 1000
        n = int(g.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.2, 0.1]))
        people = []
        for _ in range(n * 30):
            if len(people) >= n:
                break
            z = g.uniform(2.0, 5.0)
            x = g.uniform(-0.8, 0.8) * z * (W / 2) / FX
            ok = True
            for y in (0.05, 0.9, 1.6):  # feet, pelvis, head height: the real room must be farther than the person
                c = (np.array([x, y, z], np.float32) - cam) @ Rwc.T
                if c[2] < 0.5:
                    ok = False
                    break
                u, v = int(c[0] / c[2] * FX + CX), int(c[1] / c[2] * FY + CY)
                if not (0 <= u < W and 0 <= v < H):
                    ok = y > 1.0  # head may leave the top of the frame
                    continue
                d = D[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
                d = d[d > 0]
                if (not len(d) and y < 1.0) or (len(d) and np.median(d) < c[2] - 0.15):
                    ok = False  # feet / pelvis must be over known floor, and nothing solid in front of them
                    break
            if not ok or any((x - q["x"]) ** 2 + (z - q["z"]) ** 2 < 0.45 ** 2 for q in people):
                continue
            people.append(dict(x=x, z=z, yaw=g.uniform(-math.pi, math.pi), tilt=(math.radians(g.normal(0, 3)), math.radians(g.normal(0, 3))),
                               scale=g.uniform(0.92, 1.08), idx=pick_pose(self, g), inflate=g.uniform(0, 0.025),
                               hair=g.random() < 0.35, child=float(g.uniform(2, 12)) if g.random() < CHILD_P else None))
            if people[-1]["child"] is not None:
                people[-1]["scale"] = 1.0
        if not people:
            return None
        return dict(Rwc=Rwc, cam=cam, intr=np.array([FX, FY, CX, CY], np.float32), people=people, sprite=None, realbg=bi,
                    room=dict(walls=[], ceiling=None, boxes=[], furn=[]))

    def trampoline_scene(self, g):
        """Trampoline park: 1-3 beds (in-ground or raised with padded frame), dark mesh mats (little 850 nm return),
        safety nets around raised beds (thin cords between camera and jumpers), sometimes a foam pit. Jumpers stand,
        bounce or land on the mats (feet sink into the mat when on it)."""
        h = g.uniform(1.6, 3.2)
        dist = g.uniform(3.0, 4.5)
        pitch = math.atan2(h - 0.6, dist) + math.radians(g.uniform(-4, 4))
        roll = math.radians(g.uniform(-2, 2))
        Rwc = rot_z(roll) @ rot_x(pitch) @ np.diag([1, -1, 1]).astype(np.float32)
        cam = np.array([0, h, 0], np.float32)
        back = g.uniform(8, 14)
        walls = [(2, back), (0, -g.uniform(5, 9)), (0, g.uniform(5, 9)), (2, -0.3)]
        ceiling = g.uniform(4.5, 8.0) if g.random() < 0.7 else None
        boxes, people, nets, mats = [], [], [], []
        nb = int(g.choice([1, 2, 3], p=[0.45, 0.35, 0.2]))
        for k in range(nb * 10):
            if len(mats) >= nb:
                break
            hx, hz = g.uniform(0.9, 1.8), g.uniform(0.9, 1.8)
            cz = g.uniform(2.4, 5.5)
            cx = g.uniform(-0.7, 0.7) * cz * (W / 2) / FX
            if any(abs(cx - m["x"]) < hx + m["hx"] + 0.3 and abs(cz - m["z"]) < hz + m["hz"] + 0.3 for m in mats):
                continue
            raised = g.random() < 0.55
            mh = g.uniform(0.45, 0.9) if raised else 0.03
            alb_mat = float(g.uniform(0.01, 0.07))  # black polypropylene mesh: very weak 850 nm return
            boxes.append((cx, cz, 0.0, hx, mh / 2, hz, alb_mat))  # bed (raised: the padded frame below the mat)
            pad = float(g.uniform(0.2, 0.8))
            for sx_, sz_, ox, oz in ((hx + 0.25, 0.12, 0, hz + 0.12), (hx + 0.25, 0.12, 0, -hz - 0.12),
                                     (0.12, hz, hx + 0.12, 0), (0.12, hz, -hx - 0.12, 0)):
                boxes.append((cx + ox, cz + oz, 0.0, sx_, (mh + 0.06) / 2, sz_, pad))  # pads on the frame edge
            m = dict(x=cx, z=cz, hx=hx, hz=hz, h=mh)
            mats.append(m)
            if raised and g.random() < 0.75:  # enclosure net, 1.8-2.2 m above the mat
                top = mh + g.uniform(1.8, 2.2)
                nets.append(dict(x=cx, z=cz, hx=hx + 0.05, hz=hz + 0.05, y0=mh, y1=top,
                                 sp=float(g.uniform(0.035, 0.06)), cw=float(g.uniform(0.003, 0.008))))
        n = int(g.choice([1, 2, 3, 4], p=[0.3, 0.35, 0.2, 0.15]))
        for _ in range(n * 15):
            if len(people) >= n:
                break
            m = mats[int(g.integers(len(mats)))]
            x = m["x"] + g.uniform(-0.75, 0.75) * m["hx"]
            z = m["z"] + g.uniform(-0.75, 0.75) * m["hz"]
            if any((x - q["x"]) ** 2 + (z - q["z"]) ** 2 < 0.5 ** 2 for q in people):
                continue
            people.append(dict(x=x, z=z, yaw=g.uniform(-math.pi, math.pi), tilt=(0.0, 0.0), scale=g.uniform(0.95, 1.05),
                               idx=pick_jump_pose(self, g), inflate=g.uniform(0, 0.02), hair=g.random() < 0.35,
                               child=float(g.uniform(4, 12)) if g.random() < CHILD_P * 1.5 else None,
                               mat=m["h"], sag=float(g.uniform(0.03, 0.18)), no_seat=True, air=bounce(g)))
            if people[-1]["child"] is not None:
                people[-1]["scale"] = 1.0
        if g.random() < 0.25:  # foam pit: someone sunk to the waist among loose foam blocks
            pz, px = g.uniform(3.0, 5.0), g.uniform(-1.2, 1.2)
            for _ in range(int(g.integers(25, 60))):
                s_ = g.uniform(0.08, 0.14)
                boxes.append((px + g.uniform(-1.0, 1.0), pz + g.uniform(-0.8, 0.8), g.uniform(-math.pi, math.pi),
                              s_, g.uniform(0.05, 0.25), s_, float(g.uniform(0.3, 0.9))))
            if len(people) < 4:
                people.append(dict(x=px + g.uniform(-0.5, 0.5), z=pz + g.uniform(-0.4, 0.4), yaw=g.uniform(-math.pi, math.pi),
                                   tilt=(0.0, 0.0), scale=1.0, idx=pick_pose(self, g), inflate=0.01, hair=g.random() < 0.35,
                                   child=None, air=-float(g.uniform(0.35, 0.8)), no_seat=True))
        return dict(Rwc=Rwc, cam=cam, intr=np.array([FX, FY, CX, CY], np.float32), people=people, sprite=None,
                    nets=nets, room=dict(walls=walls, ceiling=ceiling, boxes=boxes, furn=[]))

    def sample_scene(self):
        g = self.rng
        train = getattr(self, "hard_ok", False)  # training scene workers only: evaluation keeps the original scenes
        if train and SCAN_P > 0 and g.random() < SCAN_P and scan_paths():
            for _ in range(5):
                sc = DepthSim.scan_scene(self, g)  # (self may be the workers' stand-in object)
                if sc is not None:
                    return sc
        force = getattr(self, "force", None)  # fixed preview frames: "tramp" / "sprite" / "realbg"
        if (train and TRAMP_P > 0 and g.random() < TRAMP_P) or force == "tramp":
            return DepthSim.trampoline_scene(self, g)
        if ((train and REALBG_P > 0 and g.random() < REALBG_P) or force == "realbg") and len(realbg()):
            sc = DepthSim.realbg_scene(self, g)
            if sc is not None:
                return sc
        sprite = None
        if ((train and SPRITE_P > 0 and g.random() < SPRITE_P) or force == "sprite") and sprites():
            ji = int(g.integers(len(sprites())))
            sprite = (ji, int(g.integers(len(sprites()[ji][1]["cam"]))))
        close = train and g.random() < CLOSE_P and sprite is None
        h = g.uniform(0.9, 2.6) if not close else g.uniform(1.2, 2.2)
        pitch = math.atan2(h - 0.9, 3.5) + math.radians(g.uniform(-6, 6)) if not close else math.radians(g.uniform(8, 28))
        if CAM_WIDE and not close and g.random() < 0.35:  # high wall / ceiling-corner mounts, looking down steeply
            h = g.uniform(2.2, 3.2)
            pitch = math.atan2(h - 0.9, g.uniform(2.2, 4.0)) + math.radians(g.uniform(-4, 6))
        roll = math.radians(g.uniform(-3, 3))
        sp_xz = []
        if sprite is not None:  # BEDLAM: our pitch = -their pitch, roll likewise (checked: feet land on our floor)
            hh, pp, rr = sprites()[sprite[0]][1]["cam"][sprite[1]]
            h, pitch, roll = float(hh), math.radians(-float(pp)), math.radians(-float(rr))
        Rwc = rot_z(roll) @ rot_x(pitch) @ np.diag([1, -1, 1]).astype(np.float32)
        cam = np.array([0, h, 0], np.float32)
        if sprite is not None:
            for j in sprites()[sprite[0]][1]["joints"][sprite[1]]:
                if not np.isnan(j).any():
                    w_ = j[[9, 10]].mean(0) @ Rwc + cam
                    sp_xz.append(dict(x=float(w_[0]), z=float(w_[2])))
        # Fixed pinhole intrinsics, the same ones the model's head uses to turn (u, v, depth) into metres. Jittering
        # them here put up to ~5 cm of error into every pelvis label. Real frames must be undistorted and resampled
        # to these intrinsics before inference (the Femto Bolt lens has strong radial distortion).
        intr = np.array([FX, FY, CX, CY], np.float32)
        back = g.uniform(4.5, 9.0)
        xl_, xr_ = -g.uniform(1.8, 5.0), g.uniform(1.8, 5.0)
        if sp_xz:  # BEDLAM people: the room must contain them (walls beyond the farthest / outermost person)
            back = max(back, max(q["z"] for q in sp_xz) + g.uniform(0.8, 2.5))
            xl_ = min(xl_, min(q["x"] for q in sp_xz) - g.uniform(0.8, 2.0))
            xr_ = max(xr_, max(q["x"] for q in sp_xz) + g.uniform(0.8, 2.0))
        walls = [] if g.random() < 0.12 else [(2, back)]
        walls += [(0, xl_), (0, xr_)]
        walls.append((2, -0.3))  # wall behind the camera: keeps steep rays bounded
        ceiling = g.uniform(2.4, 3.5)
        ceiling = ceiling if ceiling > h + 0.15 and g.random() < 0.9 else None

        n = g.choice(6, p=[0.10, 0.15, 0.2, 0.22, 0.23, 0.1])  # 10% empty rooms: 'no person here' examples
        n = getattr(self, "n_people", None) if getattr(self, "n_people", None) is not None else n  # comparison renders
        if close:
            n = int(g.choice([1, 2, 3], p=[0.65, 0.3, 0.05]))
        if sprite is not None:
            n = 0  # the people come from the BEDLAM frame
        people = []
        crowd = CROWD_P > 0 and n >= 2 and not close and g.random() < CROWD_P
        cz0 = g.uniform(2.6, 4.8)
        cx0 = g.uniform(-0.5, 0.5) * cz0 * (W / 2) / FX
        min_d = 0.3 if crowd else 0.45  # in a group people stand shoulder to shoulder (and overlap in view)
        for _ in range(n * 20):
            if len(people) == n:
                break
            z = g.uniform(2.3, 5.2) if g.random() < 0.8 else g.uniform(1.5, 6.5)
            half = z * (W / 2) / FX
            x = g.uniform(-1.05, 1.05) * half
            if crowd:
                z = cz0 + g.normal(0, 0.45)
                x = cx0 + g.normal(0, 0.5)
            if close:  # near the camera, sometimes partly outside the frame
                z = g.uniform(0.9, 2.5)
                x = g.uniform(-1.3, 1.3) * z * (W / 2) / FX
            if any((x - p["x"]) ** 2 + (z - p["z"]) ** 2 < min_d ** 2 for p in people):
                continue
            people.append(dict(x=x, z=z, yaw=g.uniform(-math.pi, math.pi),
                               tilt=(math.radians(g.normal(0, 4)), math.radians(g.normal(0, 4))),
                               scale=g.uniform(0.92, 1.08), idx=pick_pose(self, g),
                               inflate=g.uniform(0, 0.025), hair=g.random() < 0.35,
                               child=float(g.uniform(2, 12)) if g.random() < CHILD_P else None))
            if people[-1]["child"] is not None:
                people[-1]["scale"] = 1.0  # childify sets the size
        boxes = []
        nbox = int(g.integers(0, 4))  # plain boxes (crates, cabinets); real furniture comes from furniture.py
        for _ in range(nbox * 10):
            if len(boxes) >= nbox:
                break
            sx, sz, sy = g.uniform(0.15, 1.0), g.uniform(0.15, 0.8), g.uniform(0.2, 1.1)
            bx = (g.uniform(-4, 4), g.uniform(1.0, back - 0.2), g.uniform(-math.pi, math.pi), sx, sy, sz)
            r = math.hypot(sx, sz)
            if any((bx[0] - p["x"]) ** 2 + (bx[1] - p["z"]) ** 2 < (r + 0.35) ** 2 for p in people):
                continue
            boxes.append(bx)
        xw = [v for a, v in walls if a == 0]
        xlim = (max([v for v in xw if v < 0], default=-5.0), min([v for v in xw if v > 0], default=5.0))
        zlim = (0.8, back if any(a == 2 and v > 0 for a, v in walls) else 9.0)
        view = lambda x, z: abs(x) < z * (W / 2) / FX * 1.1
        style = getattr(self, "style", None)  # force a room style (comparison renders only)
        benches, keep_out = [], []
        if close:  # a table / workbench right in front of some of the people, hiding their legs (as in HA4M)
            for p in people:
                if p["z"] < 1.4 or g.random() < 0.5:
                    continue
                L, Wd = g.uniform(1.0, 1.8), g.uniform(0.6, 0.9)
                m = table(g, L=L, Wd=Wd, h=g.uniform(0.72, 0.95))
                bz = p["z"] - Wd / 2 - g.uniform(0.12, 0.3)
                bx, yaw = p["x"] + g.uniform(-0.3, 0.3), g.uniform(-0.25, 0.25)
                benches.append(dict(kind="bench", mesh=m, x=bx, z=bz, yaw=yaw, foot=foot(m)))
                keep_out += [dict(x=bx + dx, z=bz) for dx in (-L / 3, 0.0, L / 3)]
        furn = furnish(g, people + keep_out + sp_xz, xlim, zlim, view, style) if (style or g.random() < FURN_P) else []
        furn += benches
        furn += decorate_walls(g, walls, xlim, zlim) if g.random() < WALL_P else []
        boxes = [bx for bx in boxes if all((bx[0] - q["x"]) ** 2 + (bx[1] - q["z"]) ** 2 > (math.hypot(bx[3], bx[5]) + 0.35) ** 2
                                           for q in sp_xz)]
        return dict(Rwc=Rwc, cam=cam, intr=intr, people=people, sprite=sprite,
                    room=dict(walls=walls, ceiling=ceiling, boxes=boxes, furn=furn))

    # ---- full batch (GPU)
    @torch.no_grad()
    def batch(self, B, bg_p=0.7, ir=True):
        """x (B, 3, H, W): depth / ZMAX, background difference, log active IR. raw["ir"] holds IR counts.

        The active-IR image is rendered first and drives the depth noise and dropout (weak return -> noisy or invalid
        depth), as on a real ToF sensor. `ir` is kept for old callers and ignored."""
        dev, g = self.dev, self.rng
        vcs = []
        hs = []
        if getattr(self, "_pool", None) is not None:
            scenes = self._next_scenes(B)
        else:
            scenes = [self.sample_scene() for _ in range(B)]
        intr = torch.tensor(np.stack([s["intr"] for s in scenes]), device=dev)
        allp = [(b, j, p) for b, s in enumerate(scenes) for j, p in enumerate(s["people"])]
        keys = torch.full((B * H * W,), 2**40, dtype=torch.long, device=dev)
        targets = [dict() for _ in range(B)]
        per = [[] for _ in range(B)]
        sxp = None
        if allp and SX_P > 0:
            sxp = getattr(self, "_sxp", None)
            if sxp is None:
                from sx_people import SXPeople
                sxp = self._sxp = SXPeople(dev)
            for _, _, p in allp:
                if "sx" not in p:
                    p["sx"] = bool(g.random() < SX_P) and p["child"] is None
        sx_made = {}
        for i, (_, _, p) in enumerate(allp):
            if p.get("sx"):
                tramp = p.get("mat") is not None
                jumpy = sxp.bank.jumpy if tramp and len(sxp.bank.jumpy) and g.random() < 0.5 else None
                d = sxp.make(g, row=int(jumpy[g.integers(len(jumpy))]) if jumpy is not None else None)
                p["no_seat"] = True
                if "air" in p:  # set by the scene (foam pit: sunk in) -> keep
                    pass
                elif tramp:  # trampoline bounce: the jump height the scene drew (jump bank), or the clip's own if higher
                    bank_ok = len(getattr(self, "air", ())) == len(self.pose)
                    p["air"] = max(float(d["air"]), float(self.air[p["idx"]]) if bank_ok else 0.0)
                else:
                    p["air"] = d["air"]
                sx_made[i] = d
        allp_all = allp
        mh_idx = [i for i in range(len(allp)) if i not in sx_made]
        allp = [allp_all[i] for i in mh_idx]
        if allp:
            idx = np.array([p["idx"] for _, _, p in allp])
            if SHAPE_MIX > 0 and len(getattr(self, "air", ())) == len(self.pose):
                nm, ng = _banks()
                base = len(self.pose) - nm - ng
                if base <= 0 or getattr(self, "gen_lo", None) is None:  # no mocap/generated banks here (validation sim)
                    nm = 0
                elif getattr(self, "_donors", None) is None:
                    nrm = np.linalg.norm(self.shape[:base], axis=1)
                    self._donors = np.flatnonzero(nrm <= np.percentile(nrm, 90))
                for _, _, p in allp:
                    if base <= p["idx"] < base + nm and "shape_idx" not in p and g.random() < SHAPE_MIX:
                        p["shape_idx"] = int(self._donors[g.integers(len(self._donors))])
            sidx = np.array([p.get("shape_idx", p["idx"]) for _, _, p in allp])
            pz = self.pose[idx].copy()
            tilt = pz[:, 3:6].copy()  # nonzero only for mocap rows (gravity tilt, not MHR's own global params)
            pz[:, :6] = 0
            verts, kp, _ = self.body(pz, self.shape[sidx])
            if np.abs(tilt).sum() > 0:
                from scipy.spatial.transform import Rotation as _Rot
                Rt = torch.as_tensor(_Rot.from_rotvec(tilt).as_matrix(), device=dev, dtype=verts.dtype)
                verts, kp = torch.einsum("bij,bnj->bni", Rt, verts), torch.einsum("bij,bnj->bni", Rt, kp)
            verts = verts + vertex_normals(verts, self.body.faces) * torch.tensor(
                [p["inflate"] for _, _, p in allp], device=dev)[:, None, None]
            kp = kp[:, BODY]
            # MHR is right-handed (y up, person faces +z) but the world->camera map below (diag(1,-1,1)) is a
            # reflection. Mirror x here too so the two cancel; without this every rendered person was a mirror
            # image and "l_*" joints sat on the anatomical right as seen by a real camera.
            mir = torch.tensor([-1.0, 1.0, 1.0], device=dev)
            verts, kp = verts * mir, kp * mir
            verts, kp = verts.clone(), kp.clone()
            kid = [i for i, (_, _, p) in enumerate(allp) if p["child"] is not None]
            if kid:  # rest-pose meshes of the children: decide which bone each vertex follows
                rv, rk, _ = self.body(np.zeros((len(kid), 204), np.float32), self.shape[sidx[kid]])
                rest = {i: (rv[m], rk[m, BODY]) for m, i in enumerate(kid)}
            for i, (b, j, p) in enumerate(allp):
                hs.append(1.0)
                if p["child"] is not None:
                    verts[i], kp[i], ht = childify(verts[i], kp[i], p["child"], g, rest=rest[i])
                    hs[i] = ht / 1.7
                    p["height"] = round(ht, 3)
        canon = {}
        if allp:
            for m_, i in enumerate(mh_idx):
                canon[i] = (verts[m_], kp[m_], self.body.faces, hs[m_])
        mir_ = torch.tensor([-1.0, 1.0, 1.0], device=dev)
        for i, d in sx_made.items():  # SMPL-X: same handedness convention as MHR -> same mirror (see above)
            canon[i] = (d["verts"] * mir_, d["kp"] * mir_, d["faces"], d["height"] / 1.7)
            allp_all[i][2]["_sx"] = d
        allp = allp_all
        if allp:
            tris, tid, tfr = [], [], []
            for i, (b, j, p) in enumerate(allp):
                s = scenes[b]
                v_i, k_i, f_i, h_i = canon[i]
                R = rot_y(p["yaw"]) @ rot_x(p["tilt"][0]) @ rot_z(p["tilt"][1]) * p["scale"]
                R = torch.as_tensor(R, device=dev)
                vw = v_i @ R.T
                kw = k_i @ R.T
                # air: lowest point this far above the floor (jumps); from the bank row, or set per person (previews)
                bank_ok = len(getattr(self, "air", ())) == len(self.pose)
                air = float(p.get("air", float(self.air[p["idx"]]) if bank_ok else 0.0))
                if p.get("mat") is not None:  # on a trampoline bed: stand on the mat, sink into it unless airborne
                    air = (air if air > 0.03 else -p["sag"]) + p["mat"]
                lift = -vw[:, 1].min() + air
                no_seat = bool(p.get("no_seat")) or air > 0.03 or (
                    bank_ok and getattr(self, "gen_lo", None) is not None and p["idx"] >= self.gen_lo)
                # Seated pose: pelvis low but feet on the ground -> put a seat box under it.
                pel = (kw[L_HIP] + kw[R_HIP]) / 2
                # ...only when it looks like sitting: torso upright (< 35 deg) and the pelvis at least 25 cm behind the
                # ankles. A squat keeps the pelvis over the feet and someone on all fours is not upright: no seat.
                tor = kw[29] - pel
                upright = float(tor[1] / tor.norm().clamp(min=1e-6)) > math.cos(math.radians(35))
                behind = float(((pel - (kw[13] + kw[14]) / 2)[[0, 2]]).norm()) > 0.25 * h_i
                if (pel[1] + lift) < 0.75 * h_i and (pel[1] - vw[:, 1].min()) > 0.3 * h_i and upright and behind and not no_seat and g.random() < 0.85:
                    top = float(pel[1] + lift) - 0.1
                    if g.random() < 0.7 and 0.25 < top < 0.85:  # (was: a chair under them) no chairs in our scenes
                        pass
                    else:
                        s["room"]["boxes"].append((p["x"] + float(pel[0]), p["z"] + float(pel[2]), p["yaw"], 0.22,
                                                   top / 2, 0.22))
                off = torch.tensor([p["x"], 0, p["z"]], device=dev)
                off[1] = lift
                Rwc = torch.as_tensor(s["Rwc"], device=dev)
                cam = torch.as_tensor(s["cam"], device=dev)
                vc = (vw + off - cam) @ Rwc.T
                kc = (kw + off - cam) @ Rwc.T
                tris.append(vc[f_i])
                tid.append(torch.full((len(f_i),), j + 1, device=dev))
                tfr.append(torch.full((len(f_i),), b, device=dev))
                per[b].append(kc)
                vcs.append(vc)
            rasterize(torch.cat(tris), torch.cat(tid), torch.cat(tfr), B, intr, keys)
        # furniture meshes (id 0 = not a person), also kept for the IR pass
        self._furn = self.furniture_tris(scenes, [s["room"]["furn"] for s in scenes])
        if self._furn is not None:
            rasterize(self._furn["tri"], torch.zeros(len(self._furn["tri"]), dtype=torch.long, device=dev),
                      self._furn["frame"], B, intr, keys)
        room = render_room([s["room"] for s in scenes], [s["Rwc"] for s in scenes], [s["cam"] for s in scenes], intr,
                           dev)
        keys = torch.minimum(keys, room)
        hit = keys < 2**40
        depth = torch.where(hit, (keys // 16).float() / 1000, torch.zeros_like(keys, dtype=torch.float)).view(B, H, W)
        pid = torch.where(hit, keys % 16, torch.zeros_like(keys)).view(B, H, W)
        for b, s in enumerate(scenes):
            if s.get("realbg") is not None:
                bgd = torch.as_tensor(realbg()["depth"][s["realbg"]].astype(np.float32) / 1000, device=dev)
                mp_ = (pid[b] > 0) & ((bgd == 0) | (depth[b] < bgd))
                depth[b] = torch.where(mp_, depth[b], bgd)
                pid[b] = torch.where(mp_, pid[b], torch.zeros_like(pid[b]))
        self._spr = None
        if any(s.get("sprite") is not None for s in scenes):
            sal = torch.zeros(B, H, W, device=dev)
            smask = torch.zeros(B, H, W, dtype=torch.bool, device=dev)
            for b, s in enumerate(scenes):
                if s.get("sprite") is None:
                    continue
                d_, pd_, lu_, J_ = sprite_layer(*s["sprite"])
                d_, pd_ = torch.as_tensor(d_, device=dev), torch.as_tensor(pd_.astype(np.int64), device=dev)
                n0 = len(s["people"])
                m_ = (d_ > 0) & ((depth[b] == 0) | (d_ < depth[b]))
                depth[b] = torch.where(m_, d_, depth[b])
                pid[b] = torch.where(m_, pd_ + n0, pid[b])
                # 850 nm reflectance: skin / fabric brightness from the colour image, squashed to a plausible range
                lum = torch.as_tensor(lu_.astype(np.float32) / 255.0, device=dev)
                sal[b] = torch.where(m_, (0.06 + 0.7 * lum ** 1.5) * float(g.uniform(0.8, 1.2)), sal[b])
                smask[b] = m_
                for q, j in enumerate(J_):
                    s["people"].append(dict(sprite=s["sprite"], child=None, idx=0, x=0.0, z=float(j[[9, 10], 2].mean()),
                                            hair=False, yaw=0.0, no_seat=True))
                    per[b].append(torch.as_tensor(j, device=dev))
            self._spr = (smask, sal)

        # Background (empty room) as a fixed install would capture it: furniture mostly unchanged.
        bgs = []
        for s in scenes:
            r = dict(s["room"])
            bx = list(r["boxes"])
            if bx and g.random() < 0.3:  # something moved since the background was captured
                k = int(g.integers(len(bx)))
                c = bx[k]
                bx[k] = (c[0] + g.uniform(-0.5, 0.5), c[1] + g.uniform(-0.5, 0.5), c[2] + g.uniform(-1, 1), *c[3:])
                if g.random() < 0.5:
                    bx.pop(k)
            r["boxes"] = bx
            fu = []
            for it in r.get("furn", []):  # chairs and other light items get moved around; heavy items rarely
                mv = it["kind"] in MOVABLE or it["kind"] == "seat"
                u = g.random()
                if u < (0.12 if mv else 0.02):
                    continue  # not there when the background was captured
                if u < (0.45 if mv else 0.06):
                    it = dict(it, x=it["x"] + g.uniform(-0.5, 0.5), z=it["z"] + g.uniform(-0.5, 0.5),
                              yaw=it["yaw"] + g.uniform(-0.8, 0.8))
                fu.append(it)
            r["furn"] = fu
            bgs.append(r)
        bkeys = render_room(bgs, [s["Rwc"] for s in scenes], [s["cam"] for s in scenes], intr, dev)
        bf = self.furniture_tris(scenes, [r["furn"] for r in bgs])
        if bf is not None:
            fk = torch.full_like(bkeys, 2**40)
            rasterize(bf["tri"], torch.zeros(len(bf["tri"]), dtype=torch.long, device=dev), bf["frame"], B, intr, fk)
            bkeys = torch.minimum(bkeys, fk)
        bg = torch.where(bkeys < 2**40, (bkeys // 16).float() / 1000, torch.zeros_like(bkeys, dtype=torch.float)).view(B, H, W)
        for b, s in enumerate(scenes):  # real room: its own empty capture
            if s.get("realbg") is not None:
                bg[b] = torch.as_tensor(realbg()["depth"][s["realbg"]].astype(np.float32) / 1000, device=dev)

        cut = 1.45 + 0.35 * torch.rand(B, 1, 1, device=dev, generator=self.gen)  # NFOV illuminated area
        ird = self.render_ir(scenes, allp, vcs, per, pid, intr, depth, cut)
        for b, s in enumerate(scenes):  # real room: its own IR (the sensor's actual reflectances and gain)
            if s.get("realbg") is not None:
                rir = torch.as_tensor(realbg()["ir"][s["realbg"]].astype(np.float32), device=dev)
                ird["ir"][b] = torch.where(pid[b] == 0, rir, ird["ir"][b])
                ird["sig"][b] = torch.where(pid[b] == 0, rir, ird["sig"][b])
        noisy = self.tof_noise(depth, pid, scenes, per, intr, amp=ird["sig"], cut=cut, amp_meas=ird["ir"])
        bgn = self.tof_noise(bg, torch.zeros_like(pid), scenes, [[] for _ in range(B)], intr, strength=0.3)
        for b, s in enumerate(scenes):  # a raw real frame already carries real noise: keep it as it is
            if s.get("realbg") is not None and int(realbg()["raw"][s["realbg"]]):
                rd_ = torch.as_tensor(realbg()["depth"][s["realbg"]].astype(np.float32) / 1000, device=dev)
                noisy[b] = torch.where(pid[b] == 0, rd_, noisy[b])
        for b, s in enumerate(scenes):
            for nt in s.get("nets", []):
                noisy[b], ird["ir"][b] = self.net_pass(s, nt, noisy[b], ird["ir"][b], intr[b])
        use_bg = torch.rand(B, device=dev, generator=self.gen) < bg_p
        fg = torch.where((noisy > 0) & (bgn > 0), (bgn - noisy).clamp(0, 2) / 2, torch.zeros_like(noisy))
        fg = fg * use_bg[:, None, None]
        irn = ir_input(ird["ir"], noisy > 0)
        irn = irn * (torch.rand(B, device=dev, generator=self.gen) >= IR_DROP)[:, None, None]
        x = torch.stack([noisy / ZMAX, fg, irn], 1)

        for b in range(B):
            # visibility is judged on the noisy input: a person lost to dropout is not a target
            targets[b] = self.labels(per[b], torch.where(noisy[b] > 0, pid[b], torch.zeros_like(pid[b])), intr[b],
                                     scenes[b], depth[b])
        raw = dict(depth=depth, noisy=noisy, pid=pid, bg=bgn, scenes=scenes, **ird)
        return x, targets, raw

    def net_pass(self, s, nt, z, ir, intr):
        """Safety net (box enclosure of vertical panels): rays crossing a cord get the cord's depth (sometimes), or no
        return (thin black cord, mixed signal), with a probability set by how much of the pixel the cord covers."""
        dev, gen = self.dev, self.gen
        fx, fy, cx, cy = intr.tolist()
        vs, us = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
        dc = torch.stack([(us - cx) / fx, (vs - cy) / fy, torch.ones_like(us)], -1)
        d = dc @ torch.as_tensor(s["Rwc"], device=dev)
        o = torch.as_tensor(s["cam"], device=dev)
        tbest = torch.full((H, W), 1e9, device=dev)
        cover = torch.zeros(H, W, device=dev)
        for axis, val, lo, hi in ((2, nt["z"] - nt["hz"], nt["x"] - nt["hx"], nt["x"] + nt["hx"]),
                                  (2, nt["z"] + nt["hz"], nt["x"] - nt["hx"], nt["x"] + nt["hx"]),
                                  (0, nt["x"] - nt["hx"], nt["z"] - nt["hz"], nt["z"] + nt["hz"]),
                                  (0, nt["x"] + nt["hx"], nt["z"] - nt["hz"], nt["z"] + nt["hz"])):
            t = (val - o[axis]) / d[..., axis]
            P = o + t[..., None] * d
            a = P[..., 0] if axis == 2 else P[..., 2]
            y = P[..., 1]
            inside = (t > 0) & (a > lo) & (a < hi) & (y > nt["y0"]) & (y < nt["y1"])
            zc = t * dc[..., 2]  # depth along the optical axis
            foot = zc.clamp(min=0.3) / fx  # metres per pixel at that depth
            fa = torch.remainder(a, nt["sp"]) / nt["sp"]
            fb = torch.remainder(y, nt["sp"]) / nt["sp"]
            near = torch.minimum(torch.minimum(fa, 1 - fa), torch.minimum(fb, 1 - fb)) * nt["sp"]
            cov = ((nt["cw"] + foot) / 2 - near).clamp(min=0) / foot.clamp(min=1e-4)
            cov = cov.clamp(0, 1) * inside
            better = inside & (zc < tbest)
            tbest = torch.where(better, zc, tbest)
            cover = torch.where(better, torch.maximum(cover, cov), cover)
        hitn = (cover > 0) & ((z == 0) | (tbest < z))
        r = torch.rand(H, W, device=dev, generator=gen)
        drop = hitn & (r < cover * 0.9)
        cord = hitn & (r < cover * 0.25)
        z = torch.where(drop, torch.zeros_like(z), z)
        z = torch.where(cord, tbest, z)
        ir = torch.where(hitn, ir * (1 - 0.8 * cover), ir)
        return z, ir

    def furniture_tris(self, scenes, furns):
        """Camera-frame triangles, per-face 850 nm reflectance and unit normals of every furniture item."""
        dev = self.dev
        T, A, Fr = [], [], []
        for b, (s, items) in enumerate(zip(scenes, furns)):
            for it in items:
                v, f, a = place(it["mesh"], it["x"], it["z"], it["yaw"])
                if len(f) == 0:
                    continue
                vc = (v - s["cam"]) @ s["Rwc"].T  # numpy, camera frame
                T.append(vc[f].astype(np.float32))
                A.append(a)
                Fr.append(np.full(len(f), b, np.int64))
        if not T:
            return None
        tri = torch.as_tensor(np.concatenate(T), device=dev)
        nrm = F.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
        return dict(tri=tri, alb=torch.as_tensor(np.concatenate(A), device=dev), nrm=nrm,
                    frame=torch.as_tensor(np.concatenate(Fr), device=dev))

    # ---- active IR (850 nm amplitude) image
    def person_albedo(self, v, k, p):
        """Per-vertex 850 nm reflectance for one person. v (V, 3) camera-frame verts, k (30, 3) BODY keypoints.

        Regions come from the nearest bone segment; the head is split into face skin vs hair by the head's facing
        direction. Every reflectance is randomised widely: real values are unknown until the sensor is calibrated.
        """
        g, dev = self.ir_rng, v.device
        U = lambda a, b: float(g.uniform(a, b))
        pel = (k[L_HIP] + k[R_HIP]) / 2
        neck, hc, nose = k[29], (k[3] + k[4]) / 2, k[0]
        ext = lambda a, b, s: k[b] + (k[b] - k[a]) * s  # point beyond joint b along a->b
        segs = [  # (start, end, region)
            (hc, hc, 0),  # head
            (neck, pel, 1),  # torso
            (k[5], k[7], 2), (k[6], k[8], 2),  # upper arms
            (k[7], k[22], 3), (k[8], k[21], 3),  # forearms
            (k[22], ext(7, 22, 0.45), 4), (k[21], ext(8, 21, 0.45), 4),  # hands
            (k[9], k[11], 5), (k[10], k[12], 5),  # thighs
            (k[11], k[13], 6), (k[12], k[14], 6),  # shins
            (k[17], k[15], 7), (k[20], k[18], 7),  # feet
        ]
        a = torch.stack([s[0] for s in segs])
        b = torch.stack([s[1] for s in segs])
        ab = b - a
        t = (((v[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-8)[None]).clamp(0, 1)
        dist = (v[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1)
        dist[:, 0] -= 0.05  # head is a ball, not a line
        reg = torch.tensor([s[2] for s in segs], device=dev)[dist.argmin(1)]

        skin = U(0.35, 0.65)  # NIR skin reflectance varies far less with skin tone than visible
        top, bottom, shoes = U(0.04, 0.9), U(0.04, 0.9), U(0.03, 0.5)
        rho = torch.empty(len(v), device=dev)
        lut = torch.tensor([skin, top, top, top, skin, bottom, bottom, shoes], device=dev)
        sleeves = g.choice(["long", "short", "none"], p=[0.5, 0.4, 0.1])
        if sleeves != "long":
            lut[3] = skin
        if sleeves == "none":
            lut[2] = skin
        if g.random() < 0.3:  # shorts / skirt
            lut[6] = skin
        rho[:] = lut[reg]

        # clothing pattern: stripes or blotches on top/bottom, as dyes often change brightness in NIR
        cloth = (reg >= 1) & (reg <= 3) & (lut[reg] != skin) | (reg == 5) | ((reg == 6) & (lut[6] != skin))
        if g.random() < 0.4:
            axis = F.normalize(torch.as_tensor(g.normal(size=3), device=dev, dtype=v.dtype), dim=0)
            ph = (v @ axis) * 2 * math.pi / U(0.04, 0.25) + U(0, 6.3)
            rho = torch.where(cloth, rho * (1 + U(0.2, 0.7) * torch.sin(ph).sign()), rho)
        rho = rho * (1 + 0.08 * torch.randn(len(v), device=dev, generator=self.ir_gen))

        # head: face skin in front, hair on top/back (or bald / hat / long hair over the upper back)
        up = F.normalize(hc - neck, dim=0)
        fwd = nose - hc
        fwd = F.normalize(fwd - (fwd @ up) * up, dim=0)
        d = v - hc
        f = (d @ fwd) / d.norm(dim=-1).clamp(min=1e-6)
        h = d @ up
        head = reg == 0
        face = head & (f > 0.15) & (h < U(0.03, 0.08))
        style = "dark" if p["hair"] else g.choice(["short", "long", "bald", "hat"], p=[0.55, 0.25, 0.1, 0.1])
        hair = {"dark": U(0.04, 0.2), "short": U(0.1, 0.55), "long": U(0.1, 0.55), "bald": skin,
                "hat": U(0.04, 0.9)}[style]
        rho = torch.where(head, torch.where(face, torch.full_like(rho, skin), torch.full_like(rho, hair)), rho)
        if style == "long":  # hair down the upper back
            back = (reg == 1) & ((v - neck) @ fwd < 0) & ((v - neck) @ up > -U(0.1, 0.3))
            rho = torch.where(back, torch.full_like(rho, hair), rho)
        neck_skin = (reg == 1) & ((v - neck) @ up > -0.02) & ((v - neck) @ fwd > -0.03)
        rho = torch.where(neck_skin & (style != "long"), torch.full_like(rho, skin), rho)
        return rho.clamp(0.02, 0.95), str(style), str(sleeves)

    def render_ir(self, scenes, allp, vcs, per, pid, intr, depth, cut):
        """Active-brightness image: counts = gain * reflectance * cos(incidence) * illumination(u, v) / r^2 + noise.

        The emitter sits next to the lens and the room is dark, so no ambient term. Not modelled: multipath,
        skin subsurface blur, specular highlights, the exact Femto Bolt illumination profile and gain.
        """
        B, dev, g = len(scenes), self.dev, self.ir_rng
        vs, us = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing="ij")
        alb = torch.zeros(B, H, W, device=dev)
        cos = torch.zeros(B, H, W, device=dev)
        meta = [[] for _ in range(B)]
        dirs = []
        for b in range(B):
            fx, fy, cx, cy = intr[b].tolist()
            dc = torch.stack([(us - cx) / fx, (vs - cy) / fy, torch.ones_like(us)], -1)
            dirs.append(dc)
        dirs = torch.stack(dirs)  # (B, H, W, 3) camera-frame rays with z = 1

        # people: z-buffer again with the triangle index as id, then per-pixel albedo and normal of that triangle
        if allp:
            fa, fn, tris, tfr = [], [], [], []
            for i, ((b, j, p), vc) in enumerate(zip(allp, vcs)):
                if p.get("_sx") is not None:  # SMPL-X person: body + outfit + hair, reflectance per face
                    d = p["_sx"]
                    faces = d["faces"]
                    fa.append(d["face_albedo"] * float(g.uniform(0.85, 1.15)))
                    meta[b].append(dict(hair=d["hair"], sleeves=None, outfit=d["outfit"]))
                else:
                    faces = self.body.faces
                    rho, style, sleeves = self.person_albedo(vc, per[b][j], p)
                    meta[b].append(dict(hair=style, sleeves=sleeves))
                    fa.append(rho[faces].mean(1))
                vn = vertex_normals(vc[None], faces)[0]
                fn.append(F.normalize(vn[faces].mean(1), dim=-1))
                tris.append(vc[faces])
                tfr.append(torch.full((len(faces),), b, device=dev))
            fa, fn = torch.cat(fa), torch.cat(fn)
            keys = torch.full((B * H * W,), 2**62, dtype=torch.long, device=dev)
            rasterize(torch.cat(tris), torch.arange(1, len(fa) + 1, device=dev), torch.cat(tfr), B, intr, keys,
                      mult=2**24)
            hitp = keys < 2**62
            tid = torch.where(hitp, keys % 2**24 - 1, torch.zeros_like(keys)).view(B, H, W)
            onp = (pid > 0) & hitp.view(B, H, W)
            alb = torch.where(onp, fa[tid], alb)
            n = fn[tid]
            cos = torch.where(onp, (n * F.normalize(dirs, dim=-1)).sum(-1).abs(), cos)

        if getattr(self, "_spr", None) is not None:
            smask, sal = self._spr
            P3 = dirs * depth[..., None]
            gx_ = torch.zeros_like(P3)
            gy_ = torch.zeros_like(P3)
            gx_[:, :, 1:-1] = P3[:, :, 2:] - P3[:, :, :-2]
            gy_[:, 1:-1] = P3[:, 2:] - P3[:, :-2]
            nrm_ = F.normalize(torch.cross(gx_, gy_, dim=-1), dim=-1)
            alb = torch.where(smask, sal, alb)
            cos = torch.where(smask, (nrm_ * F.normalize(dirs, dim=-1)).sum(-1).abs().clamp(min=0.2), cos)

        # furniture: z-buffer with the face index as id; a pixel is furniture if that face is the visible surface
        onf = torch.zeros(B, H, W, dtype=torch.bool, device=dev)
        fu = getattr(self, "_furn", None)
        if fu is not None:
            fk = torch.full((B * H * W,), 2**62, dtype=torch.long, device=dev)
            rasterize(fu["tri"], torch.arange(1, len(fu["alb"]) + 1, device=dev), fu["frame"], B, intr, fk, mult=2**24)
            hitf = fk < 2**62
            fid = torch.where(hitf, fk % 2**24 - 1, torch.zeros_like(fk)).view(B, H, W)
            fmm = torch.where(hitf, fk // 2**24, torch.full_like(fk, -1)).view(B, H, W)
            onf = (pid == 0) & (fmm == (depth * 1000).round().long())
            alb = torch.where(onf, fu["alb"][fid], alb)
            cos = torch.where(onf, (fu["nrm"][fid] * F.normalize(dirs, dim=-1)).sum(-1).abs(), cos)

        # room: analytic surfaces with their own reflectance
        for b, s in enumerate(scenes):
            a, c = self.room_ir(s, dirs[b])
            m = (pid[b] == 0) & ~onf[b]
            alb[b] = torch.where(m, a, alb[b])
            cos[b] = torch.where(m, c, cos[b])

        # surface texture on everything that is not a person (carpet, fabric, wood grain, paint): smooth random
        # reflectance variation, so weak-return dropout comes in patches as on the real sensor, not as salt-and-pepper
        tex = torch.exp(0.12 * F.interpolate(torch.randn(B, 1, 18, 20, device=dev, generator=self.ir_gen), size=(H, W),
                                             mode="bicubic", align_corners=False)[:, 0]
                        + 0.1 * F.interpolate(torch.randn(B, 1, 72, 80, device=dev, generator=self.ir_gen), size=(H, W),
                                              mode="bilinear", align_corners=False)[:, 0])
        alb = torch.where(pid == 0, (alb * tex).clamp(0, 0.95), alb)
        r2 = depth ** 2 * (dirs ** 2).sum(-1)
        un, vn = (us - W / 2) / (W / 2), (vs - H / 2) / (H / 2)
        out = torch.zeros(B, H, W, device=dev)
        clean = torch.zeros(B, H, W, device=dev)
        for b in range(B):
            # fitted to a real Azure Kinect recording: fairly flat illumination inside the NFOV octagon; gain ~1400
            # (white wall at 4 m ~ 40 counts); temporal IR noise variance ~0.5-0.9 x the signal. The gain range is
            # wide (x0.5-2) because the Femto Bolt's scaling is unknown; the model input is normalised per frame.
            # outside the NFOV octagon depth is cut (tof_noise) but the IR image still shows dimmer content
            corner = g.uniform(0.25, 0.5)
            illum = (1 - g.uniform(0.05, 0.25) * (un ** 2 + vn ** 2)) * (
                corner + (1 - corner) * torch.sigmoid((cut[b] - un.abs() - vn.abs()) / 0.05))
            gain = IR_GAIN * math.exp(g.uniform(math.log(0.5), math.log(2.0)))
            sig = gain * alb[b] * cos[b] * illum / r2[b].clamp(min=0.04)
            sig = torch.where(depth[b] > 0, sig, torch.zeros_like(sig))
            noise = torch.randn(H, W, device=dev, generator=self.ir_gen) * (g.uniform(0.5, 0.9) * sig + 1).sqrt()
            out[b] = (sig + noise + g.uniform(0, 3)).clamp(0, 30000).round()
            clean[b] = sig
        return dict(ir=out, sig=clean, albedo=alb, ir_meta=meta)

    def room_ir(self, s, dc):
        """Reflectance and |cos(incidence)| of the room surface each ray hits (same geometry as render_room)."""
        g, dev = self.ir_rng, self.dev
        r = s["room"]
        d = dc.reshape(-1, 3) @ torch.as_tensor(s["Rwc"], device=dev)
        o = torch.as_tensor(s["cam"], device=dev)
        dn = F.normalize(d, dim=-1)
        t = torch.full((len(d),), 1e9, device=dev)
        a = torch.zeros(len(d), device=dev)
        c = torch.zeros(len(d), device=dev)

        def take(tt, hit, alb, cosv):
            nonlocal t, a, c
            w = hit & (tt < t)
            t = torch.where(w, tt, t)
            a = torch.where(w, torch.full_like(a, alb) if not torch.is_tensor(alb) else alb, a)
            c = torch.where(w, cosv, c)

        def plane(axis, val, alb):
            tt = (val - o[axis]) / d[:, axis]
            take(tt, (tt > 0) & torch.isfinite(tt), alb, dn[:, axis].abs())

        plane(1, 0.0, float(g.uniform(0.1, 0.7)))
        if r["ceiling"] is not None:
            plane(1, r["ceiling"], float(g.uniform(0.5, 0.9)))
        for axis, val in r["walls"]:  # interior paint is bright at 850 nm
            plane(axis, val, float(g.uniform(0.35, 0.9)))
        for bx in r["boxes"]:
            R = torch.as_tensor(rot_y(-bx[2]), device=dev)
            cc = torch.tensor([bx[0], bx[4], bx[1]], device=dev)
            oo = (o - cc) @ R.T
            dd = d @ R.T
            half = torch.tensor([bx[3], bx[4], bx[5]], device=dev)
            inv = 1 / torch.where(dd.abs() < 1e-9, torch.full_like(dd, 1e-9), dd)
            t1, t2 = (-half - oo) * inv, (half - oo) * inv
            tmin = torch.minimum(t1, t2)
            tn, ax = tmin.max(-1)
            tf = torch.maximum(t1, t2).min(-1).values
            cosv = (dd.gather(1, ax[:, None])[:, 0] / dd.norm(dim=-1)).abs()
            take(tn, (tn <= tf) & (tn > 0), float(bx[6]) if len(bx) > 6 else float(g.uniform(0.05, 0.8)), cosv)
        return a.view(H, W), c.view(H, W)

    # ---- labels
    def labels(self, kps, pid, intr, scene, depth=None):
        """depth (H, W) clean depth, for the visibility label: a joint is visible when, in a 5x5 window at its pixel,
        at least half the valid-return pixels are this person's and their surface is no more than 20 cm in front
        of the joint (so a joint behind the person's own arm or torso counts as hidden)."""
        dev = self.dev
        out = dict(box=[], kp2d=[], abs3d=[], pose=[], shape=[], child=[], vis=[], ign=[], occ=[], src=[], has_param=[])
        off = torch.arange(-2, 3, device=dev)
        fx, fy, cx, cy = intr.tolist()
        counts = torch.bincount(pid.flatten(), minlength=16)
        for j, (kc, p) in enumerate(zip(kps, scene["people"])):
            z = kc[:, 2].clamp(min=0.1)
            u = (kc[:, 0] / z * fx + cx) / W
            v = (kc[:, 1] / z * fy + cy) / H
            inside = ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (kc[:, 2] > 0.1)).float()
            if counts[j + 1] < (20 if IGNORE else 150) or inside.sum() < 6:
                continue  # (almost) no valid depth pixels or < 6 joints in frame: not a target
            k2 = torch.stack([u, v, inside], -1)
            uv = k2[inside > 0, :2]
            lo, hi = uv.min(0).values, uv.max(0).values
            pad = 0.05 * (hi - lo)
            lo, hi = (lo - pad).clamp(0, 1), (hi + pad).clamp(0, 1)
            out["box"].append(torch.cat([(lo + hi) / 2, hi - lo]))
            out["kp2d"].append(k2)
            out["abs3d"].append(kc)
            sx_ = p.get("_sx") is not None or p.get("sprite") is not None
            out["pose"].append(torch.zeros(204, device=dev) if sx_ else torch.as_tensor(self.pose[p["idx"]], device=dev))
            out["shape"].append(torch.zeros(45, device=dev) if sx_ else
                                torch.as_tensor(self.shape[p.get("shape_idx", p["idx"])], device=dev))
            out["src"].append(torch.tensor(2 if p.get("sprite") is not None else 1 if sx_ else 0, device=dev))
            out["has_param"].append(torch.tensor(0.0 if sx_ else 1.0, device=dev))
            out["child"].append(torch.tensor(float(p["child"] is not None), device=dev))
            if depth is not None:
                px = (u * W).round().long()[:, None, None] + off[None, :]
                py = (v * H).round().long()[:, None, None] + off[:, None]
                px, py = px.clamp(0, W - 1), py.clamp(0, H - 1)
                own = pid[py, px] == j + 1
                n_own = own.sum((1, 2))
                surf = (depth[py, px] * own).sum((1, 2)) / n_own.clamp(min=1)
                mine = (n_own >= 0.5 * (pid[py, px] > 0).sum((1, 2)).clamp(min=1)) & (n_own > 0)
                vis = mine & (surf > kc[:, 2] - 0.2) & (inside > 0)
                out["vis"].append(vis.float())
                # occ: covered by something that is not this person (furniture, wall, another person) or out of frame;
                # hidden behind the person's own body does not count (ordinary self-occlusion)
                out["occ"].append((~mine | (inside == 0)).float())
            else:
                out["vis"].append(torch.zeros(len(BODY), device=dev))
                out["occ"].append(torch.zeros(len(BODY), device=dev))
            # BEDLAM cut-outs: parts hidden by BEDLAM's own furniture are simply missing (our room has nothing in
            # front of them), which a real sensor never shows -> such people are ignored, not learned from
            cut_off = False
            if p.get("sprite") is not None and depth is not None and inside.sum() > 0:
                # vanished joint: in frame, not this person's pixels, and the sensor sees FARTHER than the joint there
                far = depth[py, px].flatten(1).median(1).values > kc[:, 2] + 0.3
                gone = (out["occ"][-1] > 0) & (inside > 0) & far
                cut_off = float(gone.sum() / inside.sum()) > SPRITE_OCC
            out["ign"].append(torch.tensor(bool(IGNORE) and (int(counts[j + 1]) < IGN_PX or cut_off or
                                                             float(out["vis"][-1].sum()) < 3), device=dev))
        sizes = dict(box=(4,), kp2d=(len(BODY), 3), abs3d=(len(BODY), 3), pose=(204,), shape=(45,), child=(),
                     vis=(len(BODY),), ign=(), occ=(len(BODY),), src=(), has_param=())
        t = {k: torch.stack(v) if v else torch.zeros((0, *sizes[k]), device=dev) for k, v in out.items()}
        t["ign"] = t["ign"].bool()  # (an empty frame stacks to float)
        t["src"] = t["src"].long()
        root = (t["abs3d"][:, L_HIP] + t["abs3d"][:, R_HIP]) / 2
        t["root"] = root
        t["rel3d"] = t["abs3d"] - root[:, None]
        return t

    # ---- ToF sensor model
    def tof_noise(self, d, pid, scenes, per, intr, strength=1.0, amp=None, cut=None, amp_meas=None):
        """amp (B, H, W): clean active-IR signal in counts. When given, random depth noise follows the return strength
        (sigma ~ 1/sqrt(signal), as for shot-noise-limited iToF) and pixels with too weak or saturated a return are
        invalidated, as the sensor does. Without it (background capture), noise grows with distance."""
        B, dev, gen = d.shape[0], self.dev, self.gen
        r = lambda *s: torch.rand(*s, device=dev, generator=gen)
        valid = d > 0
        pad = F.pad(torch.where(valid, d, torch.full_like(d, 50.0))[:, None], (1, 1, 1, 1), mode="replicate")
        lmin = -F.max_pool2d(-pad, 3, 1)[:, 0]
        lmax = F.max_pool2d(F.pad(d[:, None], (1, 1, 1, 1), mode="replicate"), 3, 1)[:, 0]
        jump = (lmax - lmin)
        edge = valid & (jump > 0.05 + 0.02 * d)
        # depth slope -> grazing-angle noise
        gx = (d[:, :, 2:] - d[:, :, :-2]).abs()
        gy = (d[:, 2:] - d[:, :-2]).abs()
        slope = torch.zeros_like(d)
        slope[:, :, 1:-1] += gx
        slope[:, 1:-1] += gy
        slope = (slope * FX / d.clamp(min=0.3) / 2).clamp(0, 4) * (~edge)

        k = (0.5 + r(B, 1, 1)) * strength  # per-frame noise level
        if amp is None:
            sigma = (0.001 + 0.001 * k * d ** 2) * (1 + 0.5 * slope)
        else:  # fitted to a real Azure Kinect: temporal std ~26 mm / sqrt(IR counts) (7 mm at 15, 1 mm at 700)
            k = (0.8 + 0.5 * r(B, 1, 1)) * strength
            sigma = (0.0004 + 0.026 * k / amp.clamp(min=3).sqrt()).clamp(max=0.06) * (1 + 0.2 * slope)
        n = torch.randn(d.shape, device=dev, generator=gen)
        if SIM_V3 and amp is not None:  # smoothed like the depth engine: mostly correlated over ~3 px, lower overall
            nb = _blur(n, 3)
            n = 0.35 * n + 0.94 * nb / nb.std((1, 2), keepdim=True).clamp(min=1e-6)
            sigma = sigma * V3_NOISE
        z = d + n * sigma
        # per-frame systematic error, within the Azure Kinect / Femto Bolt spec (< 11 mm + 0.1 % of distance):
        # scale +-0.2 %, offset +-8 mm. Labels are not shifted with it, so keep it at the spec, not above.
        z = z * (1 + (r(B, 1, 1) - 0.5) * 0.004 * strength) + (r(B, 1, 1) - 0.5) * 0.016 * strength
        if strength >= 1:
            def blobs(q):
                f = F.interpolate(r(B, 1, 18, 20), size=(H, W), mode="bicubic", align_corners=False)[:, 0]
                return f > q
            if amp is not None:
                # Real Azure Kinect: almost no mixed 'flying' pixels survive (0.02%); depth edges come out as an
                # invalid halo 1-3 px wide instead.
                # real halos at near edges are several px wide (chair back, table edge in the office recording)
                kk = (int(self.rng.choice([1, 3, 5], p=[0.4, 0.45, 0.15])) if SIM_V3 else  # v3: real outlines are thin
                      int(self.rng.choice([1, 3, 5, 7], p=[0.2, 0.35, 0.3, 0.15])))
                halo = F.max_pool2d(edge[:, None].float(), kk, 1, kk // 2)[:, 0] > 0 if kk > 1 else edge
                hu = _coherent_uniform(B, dev, gen, 3, pix=0.25) if SIM_V3 else r(d.shape)  # v3: solid halo runs
                z = torch.where(halo & (hu < 0.6 + 0.4 * r(B, 1, 1)), torch.zeros_like(z), z)
                # weak return -> invalid, decided on the measured (noisy) IR like the sensor: real valid share was
                # 27% at IR 5-15, 76% at 15-30, 97% above 30. Saturation -> invalid.
                am = amp_meas if amp_meas is not None else amp
                if SIM_V3:
                    # decided on a locally averaged return (not the noisy per-pixel reading) with a patchy random field
                    # weak return: decided on a locally averaged return, not the noisy per-pixel reading, so holes
                    # appear on genuinely dark / far surfaces (fine-grained there, as on a real dark floor) instead of
                    # everywhere the reading happens to dip
                    thr = V3_THR * (1 + r(B, 1, 1))
                    p_ok = torch.sigmoid((_blur(am, 9) - thr) / 3)
                    wu = _coherent_uniform(B, dev, gen, 10, pix=0.25)  # large smooth regions (real far walls), not spots
                    z = torch.where((wu > p_ok) | (amp > 25000), torch.zeros_like(z), z)
                    # surfaces seen almost edge-on (> ~75 deg: side walls, object sides): coherent black streaks.
                    # (slope is tan(incidence) capped at 4; floors seen from ~1.5 m up stay below ~3 and are kept)
                    p_g = torch.sigmoid((_blur(slope, 5) - V3_GRAZE) / 0.12) * (0.6 + 0.4 * r(B, 1, 1))
                    z = torch.where(_coherent_uniform(B, dev, gen, 4) < p_g, torch.zeros_like(z), z)
                else:
                    thr = 8 + 7 * r(B, 1, 1)
                    p_ok = torch.sigmoid((am - thr) / 4)
                    z = torch.where((r(d.shape) > p_ok) | (amp > 25000), torch.zeros_like(z), z)
            else:
                # flying pixels at depth edges: some mixed values, the rest invalidated
                fly = edge & (r(d.shape) < r(B, 1, 1) * 0.8)
                mixed = lmin + r(d.shape) * (lmax - lmin)
                z = torch.where(fly & (r(d.shape) < 0.4), mixed, z)
                z = torch.where(fly & (r(d.shape) < 0.6), torch.zeros_like(z), z)
                z = torch.where(blobs(0.95 + 0.05 * r(B, 1, 1)), torch.zeros_like(z), z)
                z = torch.where(blobs(0.80 + 0.2 * r(B, 1, 1)) & (pid > 0), torch.zeros_like(z), z)
            # hair: drop the top of some heads (only without an IR signal; with it, dark hair drops out by itself)
            for b in range(B if amp is None else 0):
                fx, fy, cx, cy = intr[b].tolist()
                for j, (kc, p) in enumerate(zip(per[b], scenes[b]["people"])):
                    if not p["hair"]:
                        continue
                    head = kc[[1, 2, 3, 4]].mean(0)
                    if head[2] < 0.3:
                        continue
                    hu, hv = head[0] / head[2] * fx + cx, head[1] / head[2] * fy + cy
                    rad = 0.13 * fx / head[2]
                    u0, u1 = int(max(0, hu - rad)), int(min(W, hu + rad + 1))
                    v0, v1 = int(max(0, hv - rad)), int(min(H, hv + 0.3 * rad + 1))
                    if u0 >= u1 or v0 >= v1:
                        continue
                    win = (pid[b, v0:v1, u0:u1] == j + 1) & (r(v1 - v0, u1 - u0) < 0.5 + 0.5 * float(r(1)))
                    z[b, v0:v1, u0:u1] = torch.where(win, torch.zeros_like(win, dtype=z.dtype), z[b, v0:v1, u0:u1])
        # range limit: dropout grows past r0 (NFOV unbinned is rated to ~3.9 m, binned ~5.5 m)
        if amp is not None:  # with an IR signal, range loss already comes from the weak return; keep a mild extra
            r0 = 5.5 + 2.0 * r(B, 1, 1)  # real: ~17% flicker-invalid at 4.5-6 m in total
            uu = _coherent_uniform(B, dev, gen, 8) if SIM_V3 else r(d.shape)
            drop = uu < torch.sigmoid((z - r0) / 0.3) * (0.3 * r(B, 1, 1))
        else:
            r0 = 3.8 + 2.2 * r(B, 1, 1)
            drop = r(d.shape) < torch.sigmoid((z - r0) / 0.3) * (0.3 + 0.7 * r(B, 1, 1))
        z = torch.where(drop | ~valid, torch.zeros_like(z), z)
        # NFOV corners are outside the illuminated area
        vs, us = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
                                indexing="ij")
        cut = (1.45 + 0.35 * r(B, 1, 1)) if cut is None else cut
        z = torch.where((us.abs() + vs.abs())[None] > cut, torch.zeros_like(z), z)
        z = torch.where((z < ZMIN) | (z > ZMAX), torch.zeros_like(z), z)
        return (z * 1000).round() / 1000
