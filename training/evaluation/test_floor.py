r"""Test of the engine's automatic floor (engine/geometry.py), on the EgoBody held-out test sequences (20 camera
views, 2 rooms; in room 2 the floor returns no depth) and on the app's recordings that store a floor in their header.

Per EgoBody sequence, against the floor fitted to the labelled people's feet (egobody_tracked.truth_floor):
  old       the previous automatic detection (both mountings tried: the ceiling could win)
  depth     the new depth detection (only surfaces facing the mounting's up)
  people    PeopleFloor on the frame model's detections (step-15000 cache), after the first 90 confident people
  engine    what the engine ends up with (choose_floor)
Errors: tilt (deg) and camera height (cm). Then the full app pipeline (tracker + temporal net) with the engine's floors.

usage: python test_floor.py [dets_name=step15000]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import geometry as G  # noqa: E402

import egobody_tracked as T  # noqa: E402
from egobody_set import EgoData  # noqa: E402

UP = np.array([0.0, -1.0, 0.0])  # upright mounting


def err(f, ref):
    if f is None:
        return None
    _, ang, dh = G.floor_agrees(f[:2], ref[:2])
    return round(ang, 1), round(dh * 100, 1)


def detect(D, hint):
    r = G.fit_floor_level(G.unproject(D, T.K, stride=4), up_hint=hint)
    return None if r is None or r[2] < 0.08 else r  # engine rule: too few floor points -> none


def egobody(name):
    Dt = pickle.load(open(T.DETS.format(name), "rb"))
    E = EgoData(("test",))
    so = Dt["src_off"]
    rows, floors = [], {}
    for k, ii in T.sequences(E):
        truth = T.truth_floor(E, ii, so)
        D0 = E.depth_mm(ii[0]).astype(np.float32) / 1000
        old, new = detect(D0, None), detect(D0, UP)
        pf = G.PeopleFloor()
        stages, tried = {}, 0
        for j, i in enumerate(ii):  # as the engine: first fit after 90 confident people (retried every 90), refits at REFIT
            for P, v, s in Dt["frames"][i]:
                pf.add(P, v, s)
            if "first" not in stages and len(pf) >= tried + pf.MIN_DET:
                tried = len(pf)
                f = pf.fit(level=None if new is None else new[0])
                if f is not None:
                    stages["first"] = (f, round((j + 1) / 30, 1))
            for r_ in pf.REFIT:
                if "first" in stages and f"at{r_}" not in stages and len(pf) >= r_:
                    f = pf.fit(level=None if new is None else new[0])
                    stages[f"at{r_}"] = (f if f is not None else stages["first"][0], round((j + 1) / 30, 1))
            if len(pf) >= pf.max_det:
                break
        last = [stages[k_] for k_ in ("at600", "at300", "first") if k_ in stages]
        people = last[0][0] if last else None
        src, fl, chk = G.choose_floor(None if new is None else new[:2], people)
        floors[k] = fl if fl is not None else G.default_world()
        rows.append(dict(seq=f"{k[0][10:]} {k[1]}", old=err(old, truth), depth=err(new, truth),
                         people_first=err(stages["first"][0], truth) if "first" in stages else None,
                         people=err(people, truth), people_s=last[0][1] if last else None,
                         engine=src or "guess", engine_err=err(floors[k], truth)))
    return rows, floors


def recordings():
    sys.path.insert(0, os.path.join(HERE, "..", "engine"))
    import cv2
    from sources import RecordingSource
    out = []
    for p in sorted(glob.glob((_os.environ.get("KJT_DATA", "kjt_data") + r"\kjt_recordings\*.kjrec"))):
        src = RecordingSource(p)
        D = src.read(0)[0].astype(np.float32) / 1000
        K = src.K
        if src.dist is not None:
            Kn = T.K
            mx, my = cv2.initUndistortRectifyMap(src.K, src.dist, None, Kn, (640, 576), cv2.CV_32FC1)
            D, K = cv2.remap(D, mx, my, cv2.INTER_NEAREST), Kn
        Pc = G.unproject(D, K, stride=4)
        old = G.fit_floor_level(Pc)
        new = G.fit_floor_level(Pc, up_hint=UP)
        hf = src.hdr.get("floor")
        ref = None if not hf else (np.array(hf["n"]), float(hf["d"]))
        o = dict(rec=os.path.basename(p)[:-6], header=hf.get("method") if hf else None,
                 old=None if old is None or old[2] < 0.08 else (G.camera_pose_report(*old[:2])["height_m"], round(old[2], 2)),
                 new=None if new is None or new[2] < 0.08 else (G.camera_pose_report(*new[:2])["height_m"], round(new[2], 2)))
        if ref is not None:
            o["old_vs_header"] = None if o["old"] is None else err(old, ref)
            o["new_vs_header"] = None if o["new"] is None else err(new, ref)
        out.append(o)
        src.close()
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "step15000"
    print("== recordings (frame 0): camera height m, share of points on the floor; error vs header floor (deg, cm)")
    for o in recordings():
        print(" ", o)
    rows, floors = egobody(name)
    print("== EgoBody test sequences: error vs the labelled feet's floor (tilt deg, height cm)")
    for r in rows:
        print(" ", r)
    for key in ("old", "depth", "people_first", "people", "engine_err"):
        v = [r[key] for r in rows if r[key] is not None]
        bad = sum(1 for x in v if x[0] > 6 or abs(x[1]) > 12)
        print(f"  {key:10s}: found in {len(v)}/{len(rows)}, worse than 6 deg / 12 cm in {bad}, "
              f"median tilt {np.median([x[0] for x in v]) if v else float('nan'):.1f} deg, "
              f"median |height| {np.median([abs(x[1]) for x in v]) if v else float('nan'):.1f} cm")
    res = T.track(name, 0.35, 5, True, floors)
    print("== app pipeline with the engine's floors")
    print(json.dumps({k: {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()} for k, v in res.items()}, indent=1))
