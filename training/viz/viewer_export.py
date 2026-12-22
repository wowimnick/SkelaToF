"""Exports frames for the 3D viewer (viewer3d.html, embedded in the dashboard): point cloud from the depth image
(coloured by IR), the model's 3D skeletons (filled joint = visible, sensor depth used; hollow = hidden, estimated)
and, for simulated frames, the true skeletons.

usage: python viewer_export.py [ckpt] [n_sim_frames]       one export
       python viewer_export.py --watch [n_sim_frames]       re-export whenever depth_last.pt changes (CPU only,
                                                             leaves the training process alone)
writes viewer_data.json next to this script (served with the dashboard on 127.0.0.1:8765)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import base64
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import real_io
from depth_sim import DepthSim
from model_depth import CX, CY, FX, FY, H, W, OneStageDepth

torch.set_grad_enabled(False)
torch.set_num_threads(3)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRIDE = 2


def cloud(depth, irn):
    """Back-project every STRIDE-th valid pixel. Returns base64 int16 xyz (mm, y up) and uint8 IR grey."""
    vs, us = np.mgrid[0:H:STRIDE, 0:W:STRIDE]
    d = depth[vs, us]
    ok = d > 0
    z = d[ok]
    x = (us[ok] - CX) / FX * z
    y = -(vs[ok] - CY) / FY * z
    xyz = (np.stack([x, y, z], 1) * 1000).round().astype(np.int16)
    g = (np.clip(irn[vs, us][ok] * 1.6 - 0.35, 0, 1) * 255).astype(np.uint8)
    return base64.b64encode(xyz.tobytes()).decode(), base64.b64encode(g.tobytes()).decode(), int(ok.sum())


def skel(a3):
    return (np.asarray(a3, np.float64) * [1, -1, 1]).round(4).tolist()  # camera frame -> y up


def collect(n_sim=6):
    """Fixed frames: n_sim simulated held-out frames with 2-4 people, plus the real empty office."""
    items = []
    sim = DepthSim("val", device="cpu", seed=8)
    sim.reseed(4242)
    while len(items) < n_sim:
        x, tg, raw = sim.batch(4)
        for b in range(4):
            if len(items) < n_sim and 2 <= len(tg[b]["root"]) <= 4:
                items.append((f"simulated frame {len(items) + 1} ({len(tg[b]['root'])} people)", x[b],
                              raw["noisy"][b].numpy(), tg[b]))
    rd = os.path.join(HERE, "..", "real_data", "azure_office_nfov", "extracted")
    if os.path.exists(os.path.join(rd, "frames.npz")):
        D, IR, _ = real_io.load(rd)
        Db = np.where(D[:100] > 0, D[:100], np.nan)
        bg = np.nan_to_num(np.nanmedian(Db, 0)).astype(np.float32)
        for name, b in (("REAL Azure Kinect: empty office, with background subtraction", bg),
                        ("REAL Azure Kinect: empty office, no background", None)):
            items.append((name, real_io.model_input(D[200:201], IR[200:201], bg=b)[0], D[200], None))
    return items


def export(m, items, step, path=os.path.join(HERE, "viewer_data.json")):
    frames = []
    for name, x, depth, targets in items:
        out = m(x[None])
        sc = out["score"][0].sigmoid()
        keep = torch.nonzero(sc > 0.5).flatten().tolist()
        pts, ir, n = cloud(depth, x[2].numpy())
        fr = dict(name=name, n=n, pts=pts, ir=ir,
                  pred=[dict(j=skel(out["abs3d"][0, q]), vis=(out["vis"][0, q] > 0.5).int().tolist(),
                             score=round(float(sc[q]), 2)) for q in keep])
        if targets is not None:
            fr["gt"] = [dict(j=skel(a), child=bool(c > 0.5)) for a, c in zip(targets["abs3d"], targets["child"])]
            errs = []
            for p in fr["pred"]:  # per-person pelvis-aligned error against the nearest true person
                pj = np.array(p["j"])
                best = None
                for g in fr["gt"]:
                    gj = np.array(g["j"])
                    dpel = np.linalg.norm(pj[[9, 10]].mean(0) - gj[[9, 10]].mean(0))
                    if dpel < 0.5 and (best is None or dpel < best[0]):
                        best = (dpel, np.linalg.norm((pj - pj[[9, 10]].mean(0)) - (gj - gj[[9, 10]].mean(0)), axis=1).mean())
                if best:
                    errs.append(round(best[1] * 1000))
            fr["err_mm"] = errs
        frames.append(fr)
        print(f"  {name}: {len(keep)} predicted, errors (mm) {fr.get('err_mm')}", flush=True)
    tmp = path + ".tmp"
    json.dump(dict(step=step, updated=time.time(), frames=frames), open(tmp, "w"))
    os.replace(tmp, path)


def load(ck_path):
    m = OneStageDepth().eval()
    ck = torch.load(ck_path, map_location="cpu")
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    return m, (ck.get("step", "best") if "model" in ck else "best")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        ns = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        items = collect(ns)
        ck_path, seen = os.path.join(HERE, "depth_last.pt"), None
        while True:
            try:
                mt = os.path.getmtime(ck_path)
                if mt != seen and time.time() - mt > 60:  # wait until the file has been written completely
                    m, step = load(ck_path)
                    print(f"exporting checkpoint step {step}", flush=True)
                    export(m, items, step)
                    seen = mt
            except Exception as e:  # file being replaced, etc.: try again next round
                print("watch:", e, flush=True)
            time.sleep(30)
    else:
        ck_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "depth_last.pt")
        ns = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        m, step = load(ck_path)
        export(m, collect(ns), step)
        print("wrote viewer_data.json, checkpoint step", step)
