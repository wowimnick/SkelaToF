"""Azure Kinect Body Tracking SDK (k4abt 1.1.2, full model) on the EgoBody held-out test people, scored exactly like
our model in egobody_set.evaluate (same frames, same labels, same matching, 12 joints rigid-aligned per person).

EgoBody recorded depth only (no IR), and Azure's network needs an IR image: it gets one made from the depth alone
(azure_depthonly.fake_ir). On UNIPD that cost Azure about 7 mm (61 -> 68 mm), so Azure is somewhat handicapped here.
Each camera sequence is fed in time order to a fresh tracker (it tracks bodies over consecutive frames).

Azure's joints have their own definition (e.g. its hips sit elsewhere than SMPL-X's). Scored two ways:
  raw        Azure joints as they are
  def-fixed  a constant per-joint offset in the body frame (as our model's learned src_off) fitted on the other half of
             the test recordings, then applied (2-fold, split by recording) - removes the definition difference only

usage: python azure_egobody.py run [mode=cpu|directml] [max_frames]   -> <KJT_DATA>\\azure_egobody_test.pkl
       python azure_egobody.py score [ckpt_for_src_off]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import pickle
import sys
import time

import numpy as np

from azure_bt import AzureTracker
from azure_depthonly import fake_ir
from egobody_set import U12, EgoData, _rigid_np, correct
from unipd_eval import AZ

OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\azure_egobody_test.pkl")
AZ_PEL = [18, 22]


def run(mode="cpu", max_frames=None):
    E = EgoData(("test",))
    m = E.m
    order = sorted(range(E.N), key=lambda i: (m["rec"][i], m["view"][i], m["frame"][i]))
    if max_frames:
        order = order[:int(max_frames)]
    res = pickle.load(open(OUT, "rb")) if os.path.exists(OUT) and not max_frames else {}
    seqs = []
    for i in order:
        k = (m["rec"][i], m["view"][i])
        if not seqs or seqs[-1][0] != k:
            seqs.append((k, []))
        seqs[-1][1].append(i)
    t0, done = time.time(), 0
    for k, ii in seqs:
        if all(i in res for i in ii):
            done += len(ii)
            continue
        with AzureTracker(mode=mode) as az:
            for i in ii:
                D = E.depth_mm(i)
                bodies = az.track(D, fake_ir(D.astype(np.float32) / 1000), int(m["frame"][i]) * 33333 + 1)
                res[i] = [P for P, _c in bodies]
                done += 1
                if done % 500 == 0:
                    r = done / (time.time() - t0)
                    print(f"  {done}/{len(order)} frames, {r:.1f} fps, ETA {(len(order) - done) / r / 60:.0f} min",
                          flush=True)
        if not max_frames:
            pickle.dump(res, open(OUT + ".tmp", "wb"))
            os.replace(OUT + ".tmp", OUT)
        print(f"{k[0]} {k[1]} done ({done}/{len(order)})", flush=True)
    if max_frames:
        pickle.dump(res, open(OUT.replace(".pkl", "_trial.pkl"), "wb"))
    print(f"finished {done} frames in {(time.time() - t0) / 60:.0f} min")


def body_R(G):
    x = G[10] - G[9]
    x = x / np.linalg.norm(x)
    y = (G[5] + G[6]) / 2 - (G[9] + G[10]) / 2
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], -1)


def score(path=OUT, ckpt=None):
    import torch
    so = None
    if ckpt:
        so = torch.load(ckpt, map_location="cpu", weights_only=False)["src_off"][1].numpy()
    res = pickle.load(open(path, "rb"))
    E = EgoData(("test",))
    m = E.m
    rows, false, found = [], [], []
    who = []
    for i in sorted(res):
        dets = res[i]
        used = set()
        for k in range(int(m["n"][i])):
            G = correct(m["J"][i][k], so)
            gp = G[[9, 10]].mean(0)
            best, bd = None, 0.5
            for q, P in enumerate(dets):
                dd = np.linalg.norm(P[AZ_PEL].mean(0) - gp)
                if q not in used and dd < bd:
                    best, bd = q, dd
            found.append(best is not None)
            if best is None:
                who.append((i, k, np.nan))
                continue
            used.add(best)
            Q = dets[best][AZ]
            R = body_R(G)
            who.append((i, k, np.linalg.norm(_rigid_np(G[U12], Q) - G[U12], axis=1).mean()))
            rows.append(dict(rec=m["rec"][i], G=G[U12], Q=Q, R=R, pel=bd,
                             vis=np.where(m["inside"][i][k][U12], m["vis"][i][k][U12], -1)))
        false.append(len(dets) - len(used))
    np.save(path.replace(".pkl", "_people.npy"), np.array(who, np.float64))
    recs = sorted({r["rec"] for r in rows})
    half = set(recs[::2])

    def errs(off=None):
        e = []
        for r in rows:
            Q = r["Q"]
            if off is not None:
                Q = Q - off[r["rec"] in half] @ r["R"].T
            A = _rigid_np(r["G"], Q)
            e.append(np.linalg.norm(A - r["G"], axis=1))
        return np.array(e) * 1000

    # per-joint constant offset in the body frame, fitted on one half of the recordings, used on the other
    off = {}
    for h in (True, False):
        fit = [r for r in rows if (r["rec"] in half) != h]
        off[h] = (np.mean([(r["Q"] - r["G"] - (r["Q"] - r["G"]).mean(0)) @ r["R"] for r in fit], 0) if fit
                  else np.zeros((len(U12), 3)))
    out = dict(frames=len(res), people=len(found), found=float(np.mean(found)), false_per_frame=float(np.mean(false)),
               pelvis_pos=float(np.mean([r["pel"] for r in rows])) * 1000)
    names = ["l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri",
             "r_wri"]
    V = np.array([r["vis"] for r in rows])
    for tag, e in (("raw", errs()), ("def_fixed", errs(off))):
        out[tag] = dict(err12=float(e.mean()), j12={n: float(v) for n, v in zip(names, e.mean(0))},
                        visible={n: float(e[V[:, j] == 1, j].mean()) for j, n in enumerate(names)},
                        hidden={n: float(e[V[:, j] == 0, j].mean()) for j, n in enumerate(names)})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*(sys.argv[2:4]))
    else:
        import json
        print(json.dumps(score(ckpt=sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
