"""Real scanned rooms for the simulator: ARKitScenes (Apple, CC BY-NC-SA 4.0; iPad LiDAR reconstructions of ~1,600
real homes: living rooms, bedrooms, kitchens, offices). Each room is downloaded, made upright (floor at y = 0, y up),
wall-aligned, simplified, split into small triangles for the depth rasteriser, and given a floor-plan map of where
people can stand. depth_sim.py renders people inside these rooms (SCAN_P of scenes).

usage: python prep_scans.py <n_rooms> [seed]
writes ../real_data/arkitscenes/rooms/<video_id>.npz
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys
import urllib.request

import numpy as np
import trimesh
import fast_simplification
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from furniture import subdivide

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(HERE, "..", "real_data", "arkitscenes")
URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/{fold}/{vid}/{vid}_3dod_mesh.ply"
CELL = 0.1  # floor-plan cell (m)
TARGET_FACES = 120_000


def upright(v, f):
    """Rotate so gravity-up is +y, put the floor at y = 0 and align the dominant wall direction with x/z."""
    tm = trimesh.Trimesh(v, f, process=False)
    n, area = tm.face_normals, tm.area_faces
    up = int(np.argmax([(area * (np.abs(n[:, a]) > 0.9)).sum() for a in range(3)]))  # floors/tables/ceiling
    R = {0: np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]), 1: np.eye(3), 2: np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])}[up]
    v, n = v @ R.T, n @ R.T
    if (area * (n[:, 1] > 0.9)).sum() < (area * (n[:, 1] < -0.9)).sum() * 0.5:  # mostly seeing ceilings: flip
        v, n = v * [1, -1, -1], n * [1, -1, -1]
    # floor = lowest height bin holding a good share of upward-facing area
    c = v[f].mean(1)[:, 1]
    upf = n[:, 1] > 0.9
    h, e = np.histogram(c[upf], bins=np.arange(c.min() - 0.05, c.max() + 0.05, 0.05), weights=area[upf])
    floor = e[np.argmax(h > 0.15 * h.max())] + 0.025
    v = v - [0, floor, 0]
    # walls: area-weighted histogram of horizontal normal angles modulo 90 deg
    wall = np.abs(n[:, 1]) < 0.2
    ang = np.degrees(np.arctan2(n[wall, 2], n[wall, 0])) % 90
    hist, _ = np.histogram(ang, bins=90, range=(0, 90), weights=area[wall])
    a = np.radians(np.argmax(np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5), "valid")) + 0.5)
    ca, sa = np.cos(a), np.sin(a)
    Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    return (v @ Ry.T).astype(np.float32)


def floor_plan(v, f):
    """Floor-plan grids (CELL m): scanned floor, and free floor where a person can stand (0.2 m from anything
    between 0.15 and 1.9 m high)."""
    lo = v[:, [0, 2]].min(0) - 0.5
    shape = np.ceil((v[:, [0, 2]].max(0) + 0.5 - lo) / CELL).astype(int)
    ij = lambda p: np.clip(((p[:, [0, 2]] - lo) / CELL).astype(int), 0, shape - 1)
    tm = trimesh.Trimesh(v, f, process=False)
    c, n = tm.triangles_center, tm.face_normals
    fl = np.zeros(shape, bool)
    k = ij(c[(n[:, 1] > 0.8) & (np.abs(c[:, 1]) < 0.08)])
    fl[k[:, 0], k[:, 1]] = True
    fl = ndimage.binary_closing(fl, iterations=2)
    occ = np.zeros(shape, bool)
    k = ij(c[(c[:, 1] > 0.15) & (c[:, 1] < 1.9)])
    occ[k[:, 0], k[:, 1]] = True
    free = ndimage.binary_erosion(fl, iterations=1) & ~ndimage.binary_dilation(occ, iterations=2)
    return fl, free, occ, lo.astype(np.float32)


def process(path, out):
    m = trimesh.load(path, process=False)
    v, f = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    col = np.asarray(m.visual.vertex_colors)[:, :3].astype(np.float32) / 255
    v = upright(v, f)
    if len(f) > TARGET_FACES:
        v2, f2 = fast_simplification.simplify(v, f.astype(np.int32), 1 - TARGET_FACES / len(f))
    else:
        v2, f2 = v, f
    lum = (col @ [0.299, 0.587, 0.114])[cKDTree(v).query(v2)[1]]  # colour of the nearest original vertex
    a = lum[f2].mean(1).astype(np.float32)
    v3, f3, a3 = subdivide(v2.astype(np.float32), f2.astype(np.int64), a)
    fl, free, occ, lo = floor_plan(v3, f3)
    np.savez_compressed(out, v=v3.astype(np.float32), f=f3.astype(np.int32), lum=a3.astype(np.float16),
                        floor=fl, free=free, occ=occ, lo=lo, cell=np.float32(CELL))
    return len(f3), fl.sum() * CELL ** 2, free.sum() * CELL ** 2


if __name__ == "__main__":
    import csv
    n_rooms = int(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    meta = os.path.join(ROOT, "metadata.csv")
    os.makedirs(os.path.join(ROOT, "raw"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "rooms"), exist_ok=True)
    if not os.path.exists(meta):
        urllib.request.urlretrieve("https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/metadata.csv", meta)
    rows = [r for r in csv.DictReader(open(meta)) if r["is_in_threedod"] == "True"]
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    seen, done = set(), 0
    for r in rows:  # one recording per visited home (visit_id), when known
        if done >= n_rooms:
            break
        if r["visit_id"] != "NA" and r["visit_id"] in seen:
            continue
        seen.add(r["visit_id"])
        vid, out = r["video_id"], os.path.join(ROOT, "rooms", r["video_id"] + ".npz")
        if os.path.exists(out):
            done += 1
            continue
        raw = os.path.join(ROOT, "raw", vid + ".ply")
        try:
            if not os.path.exists(raw):
                urllib.request.urlretrieve(URL.format(fold=r["fold"], vid=vid), raw + ".tmp")
                os.replace(raw + ".tmp", raw)
            nf, fa, fr = process(raw, out)
            if fr < 3.0:  # too little free floor for people: drop
                os.remove(out)
                print(f"{vid}: skipped (free floor {fr:.1f} m2)", flush=True)
            else:
                done += 1
                print(f"{vid}: {nf} triangles, floor {fa:.0f} m2, free {fr:.0f} m2  [{done}/{n_rooms}]", flush=True)
            os.remove(raw)
        except Exception as e:
            print(f"{vid}: failed ({e})", flush=True)
