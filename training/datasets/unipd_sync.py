r"""Fix the suit-vs-camera clock offset of UNIPD takes (found 2026-12-04: subjects 3 and 4 had the Xsens suit ~0.37 s
late; subjects 1 and 2 are in sync).

Per take (all its cameras together): the suit is re-sampled from the full-rate .mvnx at t_camera + lag for lags in
-1.5..+1.5 s (coarse 33 ms, then 5 ms), compared with the Azure SDK skeleton of the same frames after a per-frame
rigid fit (so the take-level position offset does not matter, only the pose over time), and the lag with the smallest
error wins. Takes with too little motion to tell (error curve flat) use their subject's median lag.

Writes new files only (originals untouched):
  <KJT_DATA>\unipd_sync\<take>__<cam>.npz   suit (T, 1, 23, 3) re-timed, lag (s)
  <KJT_DATA>\unipd_sync\_lags.json          per take: lag, error at lag 0 / best, source (fit | subject median)
  <KJT_DATA>\unipd_sync\_check.json         the take-level suit check (unipd_check.check) redone on the re-timed suit
Subjects 1 and 2 (the real-world test set and viewer clips) are left as they are.

usage: python unipd_sync.py [subject_glob=sbj*]   (skips takes already done; can be re-run as downloads arrive)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_sync")
HELD_OUT = ("sbj01", "sbj02")
MIN_GAIN_MM = 4.0  # error drop (lag 0 -> best) needed to trust a take's own lag
SEARCH_S = 10.0  # +- lag search range (s)
REFINE_S = 0.15  # per-take refinement around the session lag
INCONSISTENT_MM = float("inf")  # off: periodic motions (jog) match themselves a stride later; the per-frame truth check guards instead


def kabsch_err(P, Q):
    """P, Q (F, J, 3) -> (F,) mean joint distance after the best rotation + translation of P onto Q"""
    Pc, Qc = P - P.mean(1, keepdims=True), Q - Q.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.einsum("fji,fjk->fik", Pc, Qc))
    d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", U, Vt)))
    Vt[:, -1] *= d[:, None]
    R = np.einsum("fij,fjk->fik", U, Vt)
    return np.linalg.norm(np.einsum("fji,fik->fjk", Pc, R) - Qc, axis=-1).mean(1)


def interp_suit(X, t):
    """X from unipd_io.read_mvnx, t (T,) s -> (T, 23, 3) world, NaN outside the recording"""
    tt = X["t"]
    k = np.clip(np.searchsorted(tt, t), 1, len(tt) - 1)
    w = ((t - tt[k - 1]) / np.maximum(tt[k] - tt[k - 1], 1e-6))[:, None, None]
    S = X["pos"][k - 1] * (1 - w) + X["pos"][k] * w
    S[(t < tt[0]) | (t > tt[-1])] = np.nan
    return S.astype(np.float32)


def take_frames(files):
    """-> list of (t, Tcw (4, 4), Azure 12 joints camera frame) over all cameras of a take"""
    from real_ha4m import SDK_TO_OURS
    from unipd_eval import OURS
    fr = []
    for f in files:
        z = np.load(f)
        Tcw = np.linalg.inv(z["T_world_cam"])
        for i in range(len(z["t"])):
            bodies = [J for J in z["azure"][i] if np.isfinite(J).all()]
            if len(bodies) == 1:  # single-person takes: one body, no ambiguity
                fr.append((float(z["t"][i]), Tcw, bodies[0][SDK_TO_OURS][OURS]))
    return fr


def lag_curve(X, fr, grid):
    """error (mm) of the re-timed suit vs the Azure skeleton for every lag in grid"""
    from unipd_eval import XS
    t = np.array([f[0] for f in fr])
    A = np.stack([f[2] for f in fr])
    Tcw = np.stack([f[1] for f in fr])

    def err(lag):
        S = interp_suit(X, t + lag)[:, XS]
        ok = np.isfinite(S).all((1, 2))
        if ok.sum() < 20:
            return np.inf
        Sc = np.einsum("fji,fki->fjk", S[ok], Tcw[ok, :3, :3]) + Tcw[ok, None, :3, 3]
        return float(kabsch_err(Sc, A[ok]).mean() * 1000)
    return np.array([err(l) for l in grid]), err


def main(pat):
    """Lag = clock offset between the suit PC and the camera PC: one value per subject session. A single take's
    error curve can have false minima one movement cycle away (jumps, jogging), so the subject's lag comes from the
    sum of all its takes' normalised curves (false minima fall in different places and cancel); each take is then
    refined within +-REFINE_S of it. A take whose own best lag elsewhere is clearly better (> INCONSISTENT_MM) is
    marked inconsistent and not used."""
    import unipd_io as U
    from unipd_fetch import MVNX, Fetch
    os.makedirs(OUT, exist_ok=True)
    lp = os.path.join(OUT, "_lags.json")
    takes = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(DIR, f"{pat}*__k0?.npz"))):
        n = os.path.basename(f)
        if not n.startswith(HELD_OUT):
            takes[n.split("__")[0]].append(f)
    grid = np.arange(-SEARCH_S, SEARCH_S + 1e-6, 1 / 15)
    fetch, curves, errf, X_ = None, {}, {}, {}
    for take, files in takes.items():
        mv = os.path.join(MVNX, take + ".mvnx")
        if not os.path.exists(mv):
            fetch = fetch or Fetch("sync")
            if not fetch.get(f"single_person/{take.split('_')[0]}/xsens/{take}.mvnx", mv):
                print(take, "no suit file", flush=True)
                continue
        X = U.read_mvnx(mv)
        fr = take_frames(files)
        if len(fr) < 20:
            continue
        curves[take], errf[take] = lag_curve(X, fr, grid)
        X_[take] = X
    lags = {}
    for sb in sorted({k[:5] for k in curves}):
        ks = [k for k in curves if k.startswith(sb)]
        tot = np.zeros(len(grid))
        for k in ks:
            c = np.where(np.isfinite(curves[k]), curves[k], np.nan)
            lo, med = np.nanmin(c), np.nanmedian(c)
            if med - lo > MIN_GAIN_MM:  # takes with motion carry the timing information
                tot += np.nan_to_num((c - lo) / (med - lo), nan=1.0)
        L = float(grid[int(np.argmin(tot))])
        print(f"{sb}: session lag {L * 1000:+.0f} ms from {len(ks)} takes", flush=True)
        for k in ks:
            e = errf[k]
            fine = [(e(l), l) for l in np.arange(L - REFINE_S, L + REFINE_S + 1e-6, 0.005)]
            eb, lag = min(fine)
            e0, own = e(0.0), float(np.nanmin(curves[k]))
            src = "inconsistent" if own < eb - INCONSISTENT_MM else ("fit" if e0 - eb >= MIN_GAIN_MM else "flat")
            lags[k] = dict(lag=round(float(lag), 3), session=round(L, 3), err_best=round(eb, 1), err_0=round(e0, 1),
                           own_best=round(own, 1), own_lag=round(float(grid[int(np.nanargmin(curves[k]))]), 3), src=src)
    old = json.load(open(lp)) if os.path.exists(lp) else {}
    changed = {k for k, v in lags.items() if k not in old or abs(old[k].get("lag", 9) - v["lag"]) > 0.005
               or old[k].get("src") != v["src"]
               or not all(os.path.exists(os.path.join(OUT, os.path.basename(f))) for f in takes[k])}  # new cameras
    lags = {**old, **lags}  # keep the other subjects' entries
    json.dump(lags, open(lp, "w"), indent=0)
    for take in sorted(changed):
        v = lags[take]
        if v["src"] == "inconsistent":
            continue
        lag = v["lag"] if v["src"] == "fit" else v["session"]
        v["used"] = lag
        for f in takes[take]:
            np.savez(os.path.join(OUT, os.path.basename(f)), suit=interp_suit(X_[take], np.load(f)["t"] + lag)[:, None],
                     lag=np.float32(lag))
    json.dump(lags, open(lp, "w"), indent=0)
    bad = [k for k, v in lags.items() if v["src"] == "inconsistent"]
    print(f"{len(lags)} takes timed ({len(changed)} new or re-timed), {len(bad)} inconsistent (not used): {bad[:10]}",
          flush=True)
    check(pat, changed)  # only new / re-timed takes are (re)checked; the rest keep their check


def load(f):
    """original take npz with the re-timed suit when there is one -> dict"""
    z = dict(np.load(f))
    s = os.path.join(OUT, os.path.basename(f))
    if os.path.exists(s):
        z["suit"] = np.load(s)["suit"]
    return z


def check(pat, redo=()):
    import torch
    from unipd_check import check as chk
    torch.set_num_threads(2)
    if os.environ.get("CHECK_CUDA") and torch.cuda.is_available():
        torch.set_default_device("cuda")  # same result, ~5x faster
    cp = os.path.join(OUT, os.environ.get("CHECK_FILE", "_check.json"))  # parallel workers: own file, merged after
    res = json.load(open(cp)) if os.path.exists(cp) else {}
    res = {k: v for k, v in res.items() if k.split("__")[0] not in redo}  # re-timed: check again
    lags = json.load(open(os.path.join(OUT, "_lags.json")))
    usable = {k for k, v in lags.items() if v.get("src") != "inconsistent"}
    res = {k: v for k, v in res.items() if k.split("__")[0] in usable}
    files = [f for f in sorted(glob.glob(os.path.join(OUT, f"{pat}*__k0?.npz")))
             if os.path.basename(f).split("__")[0] in usable]
    for k, s in enumerate(files):
        n = os.path.basename(s)
        if n in res and "error" not in res[n]:
            continue
        try:
            with torch.enable_grad():  # an imported module turns autograd off globally
                r = chk(load(os.path.join(DIR, n)))
        except Exception as e:
            r = dict(error=f"{type(e).__name__}: {e}")
        res[n] = r if r is not None else dict(error="too little data")
        if k % 20 == 0:
            json.dump(res, open(cp, "w"), indent=0)
            acc = [v.get("accept") for v in res.values() if "accept" in v]
            print(f"check {k}/{len(files)}: accepted {sum(acc)}/{len(acc)}", flush=True)
    json.dump(res, open(cp, "w"), indent=0)
    acc = [v.get("accept") for v in res.values() if "accept" in v]
    print(f"check done: accepted {sum(acc)}/{len(acc)}", flush=True)


def merge():
    """_check_*.json of parallel check workers -> _check.json"""
    cp = os.path.join(OUT, "_check.json")
    res = json.load(open(cp)) if os.path.exists(cp) else {}
    for f in glob.glob(os.path.join(OUT, "_check_w*.json")):
        res.update({k: v for k, v in json.load(open(f)).items() if "error" not in v or k not in res})
    json.dump(res, open(cp, "w"), indent=0)
    acc = [v.get("accept") for v in res.values() if "accept" in v]
    print(f"merged: {len(res)} take-cameras checked, accepted {sum(acc)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:  # python unipd_sync.py check <pattern>   (suit check only, lags already done)
        check(sys.argv[2])
    elif sys.argv[1:2] == ["merge"]:
        merge()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "sbj*")
