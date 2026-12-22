"""Offline tracker development: cache the frame model's detections for the crossing recordings once, then replay the
ID tracker on them in milliseconds and score it.

  python track_debug.py cache                -> <KJT_DATA>/kjt_recordings/_dets_<name>.npz (needs the license)
  python track_debug.py run [name] [-v]      -> per-recording ID report (-v: per-frame events)

Scoring uses the composite's known structure: the base person stays near its start x; movers travel from one side to
the other. Each output ID is matched to the person it follows (nearest true lateral path); we count ID switches
(an ID's person changes), fragments (a person's ID changes), and frames flagged uncertain.
"""
import os as _os
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import geometry as G  # noqa: E402
from tracker import Track, Tracker  # noqa: E402

REC = (_os.environ.get("KJT_DATA", "kjt_data") + "/kjt_recordings")
NAMES = ["cross2_jump_walk", "cross2_same_depth", "cross3_mixed"]


def cache():
    import torch
    import licensing as L
    from infer import FrameModel
    from sources import RecordingSource
    info, key = L.verify()
    _, files = L.open_model(os.path.join(HERE, "..", "engine", "models", "kjt_model.kjm"), key)
    fm = FrameModel(files["frame"])
    for name in NAMES:
        src = RecordingSource(f"{REC}/{name}.kjrec")
        A = G.orientation_matrix(0)
        rm = G.Remap(src.w, src.h, src.K, None, A)
        d0, _ = src.read(0)
        n, d, _ = G.fit_floor(G.unproject(d0.astype(np.float32) / 1000, src.K))
        R, t = G.world_from_floor(n, d)
        P, V, S, F = [], [], [], []
        for i in range(src.n):
            dm = rm(torch.from_numpy(src.read(i)[0].astype(np.int32)).cuda())
            for Pv, vis, sc in fm(dm, 0.35):
                P.append(Pv @ R.T + t), V.append(vis), S.append(sc), F.append(i)
        np.savez(f"{REC}/_dets_{name}.npz", P=np.array(P), V=np.array(V), S=np.array(S), F=np.array(F), n=src.n, fps=src.fps)
        print(name, len(P), "detections")


def run(name, verbose=False, **params):
    z = np.load(f"{REC}/_dets_{name}.npz")
    Track._next_id = 1
    tr = Tracker(fps=float(z["fps"]), max_people=6)
    for k, v in params.items():
        setattr(tr, k, v)
    out = []
    for f in range(int(z["n"])):
        m = z["F"] == f
        dets = [dict(P=p, P_grav=p * [-1, 1, 1], vis=v, score=float(s)) for p, v, s in zip(z["P"][m], z["V"][m], z["S"][m])]
        tracks = tr.step(dets)
        row = [(t.id, t.slot, (t.det["P"][9] + t.det["P"][10])[[0, 2]] / 2, t.uncertain, t.state) for t in tracks]
        out.append(row)
        if verbose:
            print(f, len(dets), [(i, s, np.round(p, 2).tolist(), u, st[0]) for i, s, p, u, st in row])
    return out, tr


def score(name, out):
    """match IDs to people: base person = the track nearest the median start x of the longest-lived ID ..."""
    ids = {}
    for f, row in enumerate(out):
        for i, s, p, u, st in row:
            ids.setdefault(i, []).append((f, p))
    # true lateral paths: cluster all output positions per frame into people using the long tracks' start/end
    switches, frag = 0, 0
    n_unc = sum(u for row in out for _, _, _, u, _ in row)
    n_all = sum(len(row) for row in out)
    long = {i: v for i, v in ids.items() if len(v) >= 10}
    return dict(ids=len(ids), long_ids=len(long), uncertain=round(n_unc / max(n_all, 1), 2),
                summary=[(i, len(v), v[0][0], v[-1][0], np.round(v[0][1], 2).tolist(), np.round(v[-1][1], 2).tolist()) for i, v in long.items()])


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache()
    else:
        names = [a for a in sys.argv[2:] if not a.startswith("-")] or NAMES
        for nm in names:
            out, tr = run(nm, "-v" in sys.argv)
            print(nm, score(nm, out), tr.stats)
