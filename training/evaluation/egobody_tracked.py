r"""EgoBody held-out people through the APP's full pipeline: frame model -> floor-based world frame -> the engine's ID
tracker (engine/tracker.py, unchanged) -> temporal net. Scores what the app would actually output per frame.

Each test camera sequence (S24 S25 S31-S34, 20 sequences, 35,436 frames, two people) is played in time order (30 fps)
with a fresh tracker; the floor comes from the first frame's depth exactly as the engine finds it (geometry.fit_floor_level).

Stage 1 (GPU): python egobody_tracked.py dets <frame_ckpt> [name]   -> <KJT_DATA>\egobody_dets_<name>.pkl
   every frame model detection with score >= 0.2 (camera frame), so tracker settings can be replayed without the GPU
Stage 2:       python egobody_tracked.py track <name> [det_thr=0.35] [confirm=5] [temporal=1]
   variants scored: model only (score > 0.5, as egobody_set.evaluate), tracker output, tracker + temporal net
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(HERE, "..", "engine")
sys.path.insert(0, ENGINE)
import geometry as G  # noqa: E402
from tracker import Track, Tracker  # noqa: E402

from egobody_set import U12, EgoData, _rigid_np, correct  # noqa: E402
from model_depth import CX, CY, FX, FY  # noqa: E402

DETS = (_os.environ.get("KJT_DATA", "kjt_data") + r"\egobody_dets_{}.pkl")
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
FPS = 30.0


def sequences(E):
    m = E.m
    order = sorted(range(E.N), key=lambda i: (m["rec"][i], m["view"][i], m["frame"][i]))
    seqs = []
    for i in order:
        k = (str(m["rec"][i]), str(m["view"][i]))
        if not seqs or seqs[-1][0] != k:
            seqs.append((k, []))
        seqs[-1][1].append(i)
    return seqs


@torch.no_grad()
def dets(ckpt, name):
    from model_depth import ZMAX_IN, OneStageDepth
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = OneStageDepth().cuda().eval()
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    so = ck["src_off"][1].numpy() if isinstance(ck, dict) and "src_off" in ck else None
    E = EgoData(("test",))
    out = dict(ckpt=ckpt, src_off=so, frames={}, floor={})
    t0 = time.time()
    seqs = sequences(E)
    done = 0
    for k, ii in seqs:
        D0 = E.depth_mm(ii[0]).astype(np.float32) / 1000
        r = G.fit_floor_level(G.unproject(D0, K, stride=4))
        out["floor"][k] = None if r is None or r[2] < 0.08 else (np.asarray(r[0], float), float(r[1]))
        for s in range(0, len(ii), 16):
            b = ii[s:s + 16]
            x = torch.zeros(len(b), 3, 576, 640)
            for j, i in enumerate(b):
                x[j, 0] = torch.from_numpy(E.depth_mm(i).astype(np.float32) / 1000 / ZMAX_IN)
            with torch.autocast("cuda", dtype=torch.float16):
                o = m(x.cuda())
            sc = o["score"].float().sigmoid().cpu().numpy()
            P = o["abs3d"].float().cpu().numpy()
            V = o["vis"].float()
            V = (V.sigmoid() if (V.min() < 0 or V.max() > 1) else V).cpu().numpy()
            for j, i in enumerate(b):
                q = np.nonzero(sc[j] >= 0.2)[0]
                out["frames"][i] = [(P[j, a], V[j, a], float(sc[j, a])) for a in q]
        done += len(ii)
        print(f"{k[0]} {k[1]}: {done}/{E.N} frames, {(time.time() - t0) / 60:.0f} min", flush=True)
    pickle.dump(out, open(DETS.format(name), "wb"))


def load_temporal(path=os.path.join(HERE, "temporal_net.pt")):
    import temporal_net as T
    net = T.TemporalNet().eval()
    net.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return net


def temporal_input(P, vis, present, cam):
    """= engine/infer.make_temporal_input"""
    T = len(present)
    filled = np.where(present[:, None, None], P, np.nan)
    for t in range(1, T):
        if not present[t]:
            filled[t] = filled[t - 1]
    first = int(np.argmax(present))
    filled[:first] = filled[first]
    filled = np.nan_to_num(filled)
    anchor = (filled[-1, 9] + filled[-1, 10]) / 2
    anchor[1] = 0
    filled = filled - anchor
    x = np.concatenate([filled.reshape(T, -1), np.where(present[:, None], vis, 0), present[:, None].astype(np.float32),
                        np.repeat(((cam - anchor) / 5)[None], T, 0), np.full((T, 1), 1 / 3, np.float32)], -1)
    return x.astype(np.float32), filled.astype(np.float32), anchor


class Score:
    def __init__(self):
        self.found, self.false, self.err, self.pel, self.jit, self.n_out = [], [], [], [], [], []

    def frame(self, people, gts):
        """people: list of (30,3) camera frame; gts: list of (30,3)"""
        used = set()
        for G_ in gts:
            gp = G_[[9, 10]].mean(0)
            best, bd = None, 0.5
            for q, P in enumerate(people):
                dd = np.linalg.norm(P[[9, 10]].mean(0) - gp)
                if q not in used and dd < bd:
                    best, bd = q, dd
            self.found.append(best is not None)
            if best is None:
                continue
            used.add(best)
            A = _rigid_np(G_[U12], people[best][U12])
            self.err.append(np.linalg.norm(A - G_[U12], axis=1).mean())
            self.pel.append(bd)
        self.false.append(len(people) - len(used))
        self.n_out.append(len(people))

    def result(self):
        return dict(found=float(np.mean(self.found)), false_per_100=float(np.mean(self.false)) * 100,
                    err12=float(np.mean(self.err)) * 1000, pelvis=float(np.mean(self.pel)) * 1000,
                    frames_with_false=float(np.mean(np.array(self.false) > 0)) * 100)


def truth_floor(E, ii, so):
    """floor as a calibrated install would have it: plane through the labelled people's lowest foot points (camera
    frame), placed so the lowest foot joint sits 4 cm above it (as in the room where automatic detection worked)"""
    m = E.m
    pts = []
    for i in ii[::5]:
        for p in range(int(m["n"][i])):
            Gt = correct(m["J"][i][p], so)
            f = Gt[[13, 14, 15, 16, 17, 18, 19, 20]]
            pts.append(f[np.argmax(f[:, 1])])  # camera y points down: the lowest foot point has the largest y
    P = np.array(pts)
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][-1]
    if n[1] > 0:
        n = -n  # floor normal points up (camera -y)
    d = -((c - 0.04 * n) @ n)
    return n, float(d)


@torch.no_grad()
def track(name, det_thr=0.35, confirm=5, use_temporal=True, floor="auto"):
    D = pickle.load(open(DETS.format(name), "rb"))
    E = EgoData(("test",))
    m = E.m
    so = D["src_off"]
    net = load_temporal().cuda() if use_temporal else None
    S = dict(model_only=Score(), model_035=Score(), tracker=Score(), tracker_temporal=Score())
    jit = dict(tracker=[], tracker_temporal=[], truth=[])
    for k, ii in sequences(E):
        fl = floor[k] if isinstance(floor, dict) else D["floor"][k] if floor == "auto" else truth_floor(E, ii, so)
        n, d = fl if fl is not None else G.default_world()
        Rb, tb = G.world_from_floor(np.asarray(n, float), float(d))
        Track._next_id = 1
        tr_ = Tracker(fps=FPS, max_people=6, hi_thr=0.6)
        tr_.CONFIRM_HITS = int(confirm)
        prev = {}
        for i in ii:
            raw = D["frames"][i]
            gts = [correct(m["J"][i][p], so) for p in range(int(m["n"][i]))]
            S["model_only"].frame([P for P, _, s in raw if s > 0.5], gts)
            S["model_035"].frame([P for P, _, s in raw if s > det_thr], gts)
            dets = []
            for P, v, s in raw:
                if s < det_thr:
                    continue
                Pb = P @ Rb.T + tb
                dets.append(dict(P=Pb, P_grav=Pb * np.array([-1, 1, 1], np.float32), vis=v, score=s, P_v=P))
            tracks = tr_.step(dets, t=float(m["frame"][i]) / FPS)
            to_cam = lambda Pb: (Pb - tb) @ Rb  # noqa: E731
            out_raw = [to_cam(t.det["P"]) for t in tracks]
            out_tmp = list(out_raw)
            if net is not None and tracks:
                cam_g = tb * np.array([-1, 1, 1])
                xs, fs, ans, who = [], [], [], []
                for q, t in enumerate(tracks):
                    w = list(t.win)
                    if not any(p for _, _, p in w):
                        continue
                    T = 48
                    pres = np.zeros(T, bool)
                    Pw = np.full((T, 30, 3), np.nan, np.float32)
                    Vw = np.zeros((T, 30), np.float32)
                    for kk, (pg, vv, p) in enumerate(w[-T:]):
                        j = T - len(w[-T:]) + kk
                        if p:
                            pres[j], Pw[j], Vw[j] = True, pg, vv
                    x, f, a = temporal_input(Pw, Vw, pres, cam_g)
                    xs.append(x), fs.append(f), ans.append(a), who.append(q)
                if xs:
                    o, _ = net(torch.from_numpy(np.stack(xs)).cuda(), torch.from_numpy(np.stack(fs)).cuda())
                    o = o[:, -1].float().cpu().numpy()
                    for kk, q in enumerate(who):
                        out_tmp[q] = to_cam((o[kk] + ans[kk]) * np.array([-1, 1, 1], np.float32))
            S["tracker"].frame(out_raw, gts)
            S["tracker_temporal"].frame(out_tmp, gts)
            # jitter: frame-to-frame joint acceleration of the same track id (mm), vs the labels' own
            cur = {t.id: (r, tt) for t, r, tt in zip(tracks, out_raw, out_tmp)}
            for tid, (r, tt) in cur.items():
                if tid in prev and "pp" in prev[tid]:
                    (r1, t1), (r0, t0_) = prev[tid]["p"], prev[tid]["pp"]
                    jit["tracker"].append(np.linalg.norm(r - 2 * r1 + r0, axis=1).mean())
                    jit["tracker_temporal"].append(np.linalg.norm(tt - 2 * t1 + t0_, axis=1).mean())
            prev = {tid: dict(p=v, **({"pp": prev[tid]["p"]} if tid in prev else {})) for tid, v in cur.items()}
    res = {k: v.result() for k, v in S.items()}
    for k in ("tracker", "tracker_temporal"):
        res[k]["jitter_accel_mm"] = float(np.mean(jit[k])) * 1000
    res["settings"] = dict(det_thr=det_thr, confirm=confirm, frame_ckpt=D["ckpt"], floor=floor if isinstance(floor, str) else "given")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "dets":
        dets(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.basename(sys.argv[2]).replace(".pt", ""))
    else:
        a = sys.argv[2:]
        r = track(a[0], float(a[1]) if len(a) > 1 else 0.35, int(a[2]) if len(a) > 2 else 5,
                  (a[3] != "0") if len(a) > 3 else True, a[4] if len(a) > 4 else "auto")
        print(json.dumps(r, indent=1))
