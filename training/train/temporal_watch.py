r"""Live data for temporal_dash.html: evaluates every new temporal-network checkpoint (temporal_net.pt, saved every
500 steps) while it trains, without touching the training process. -> dash/temporal.json

Real test: the held-out UNIPD people (subjects 1-2, never trained on), 10 takes at the full 30 fps, up to 20 s each.
The frame model's detections on them are computed once with a fixed frame-model checkpoint and cached
(<KJT_DATA>\temporal_real_cache.pt); every temporal checkpoint then runs causally on the cached detections (CPU):
  error   12 joints, rigid-aligned per frame (same as the frame model's real-world score), frames with reliable truth
  jitter  mean frame-to-frame acceleration of all joints (mm per frame^2); the suit truth's own value shown for scale
Synthetic test: 12 held-out AMASS clips (300 frames) through the noise model: error, mid-air error, jitter, bone-length
wobble, foot sliding.
Examples for the page's player: 8 s of every real take and 4 synthetic clips (truth / frame model / temporal / Azure).

usage: python temporal_watch.py [frame_ckpt=_archive/depth_v3_step8000.pt]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import re
import sys
import time

import numpy as np
import torch

import temporal_net as T

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = (_os.environ.get("KJT_DATA", "kjt_data") + r"\temporal_real_cache.pt")
CKPT = os.path.join(HERE, "temporal_net.pt")
LOG = os.path.join(HERE, "temporal_net_train.out")
OUT = os.path.join(HERE, "dash", "temporal.json")
SHOW = 240  # frames per example clip in the player (8 s)


def build_cache(dpath):
    import viewer_real as vr
    import unipd_io as U
    from model_depth import OneStageDepth
    from real_ha4m import SDK_TO_OURS
    from unipd_eval import XS, XS_TO_OURS, to_model
    from unipd_frames import good_frame, truth
    m = OneStageDepth().to("cuda").eval()
    ck = torch.load(dpath, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    step = ck.get("step", "?")
    del ck
    chk = json.load(open(os.path.join(vr.DIR, "_check.json")))
    takes = []
    for name in vr.FULL_TAKES:
        c = chk.get(f"{name}__k01.npz", {})
        if not c.get("accept"):
            continue
        sbj = name.split("_")[0]
        B = U.read_bag(os.path.join(vr.BAGS, sbj, "k01", name + ".bag"), every=1, max_frames=600)
        X = U.read_mvnx(os.path.join(vr.BAGS, sbj, "xsens", name + ".mvnx"))
        n = len(B["t"])
        suit = np.full((n, 1, 23, 3), np.nan, np.float32)
        for i in range(n):
            k = int(np.argmin(np.abs(X["t"] - B["t"][i])))
            if abs(X["t"][k] - B["t"][i]) < 0.02:
                suit[i, 0] = X["pos"][k]
        z = dict(depth=B["depth"], K=B["K"], T_world_cam=B["T_world_cam"], suit=suit)
        D = np.stack([to_model(z["depth"][i], z["K"]) for i in range(n)])
        dets = T.frame_model_seq(m, D, "cuda")
        Tg = T.cam_to_grav(B["T_world_cam"])
        P, V, pres = T.track_single(dets, Tg)
        G = np.full((n, 30, 3), np.nan, np.float32)
        good = np.zeros(n, bool)
        AZ = np.full((n, 30, 3), np.nan, np.float32)
        for i in range(n):
            if np.isfinite(suit[i, 0]).all():
                S = truth(z, c, i)
                G[i] = S[XS_TO_OURS] @ Tg[:3, :3].T + Tg[:3, 3]
                good[i] = good_frame(z, c, i, XS)
            ai = int(np.argmin(np.abs(B["t_azure"] - B["t"][i])))
            if abs(B["t_azure"][ai] - B["t"][i]) < 0.04:
                bs = [J[SDK_TO_OURS] for J in B["azure"][ai].values() if np.isfinite(J).all()]
                if bs:
                    J = bs[0] @ Tg[:3, :3].T + Tg[:3, 3]
                    if np.isfinite(G[i]).all() and np.linalg.norm(J[[9, 10]].mean(0) - G[i][[9, 10]].mean(0)) > 0.6:
                        continue
                    AZ[i] = J
        takes.append(dict(name=name, P=P, V=V, pres=pres, G=G, good=good, AZ=AZ, cam=Tg[:3, 3].astype(np.float32),
                          D=D[:SHOW:2].astype(np.float16)))
        print(f"cache {name}: {n} frames, found {pres.mean():.0%}, reliable truth {good.mean():.0%}", flush=True)
    torch.save(dict(takes=takes, frame_step=step), CACHE)


def rigid_err12(g, p):
    from unipd_eval import OURS, rigid
    return float(np.linalg.norm(rigid(g[OURS], p[OURS]) - g[OURS], axis=1).mean() * 1000)


def jitter(A):
    a = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1)
    return float(np.nanmean(a) * 1000)


def synth_set(n=12, length=300):
    d = T.SeqData("val")
    rng = np.random.default_rng(2024)
    out = []
    order = rng.permutation(len(d.st))
    n_air = 0
    for c in order:
        if d.ln[c] < length or len(out) >= n:
            continue
        s = d.st[c] + rng.integers(0, d.ln[c] - length + 1)
        g = d.J[s:s + length].astype(np.float32)
        jumps = (g[:, T.FEET, 1].min(1) > 0.1).sum() > 10
        if (jumps and n_air >= 4) or (not jumps and len(out) - n_air >= n - 4):
            continue  # 4 clips with jumps, 8 without
        n_air += jumps
        g = g - np.array([g[0, 9:11, 0].mean(), 0, g[0, 9:11, 2].mean()], np.float32)
        cam = np.array([rng.uniform(-1, 1), rng.uniform(1.2, 2.2), rng.uniform(3, 5)], np.float32)
        P, V, pres = T.corrupt(g[None], cam[None], rng)
        out.append(dict(G=g, P=P[0], V=V[0], pres=pres[0], cam=cam, air=g[:, T.FEET, 1].min(1) > 0.1))
    # make sure some mid-air clips are shown
    return out


def evaluate(net, real, synth):
    res = dict(real={}, synth={})
    ex = []
    for tk in real:
        Q = T.run_causal(net, tk["P"], tk["V"], tk["pres"], tk["cam"])
        ok = tk["good"] & tk["pres"] & np.isfinite(Q).all((1, 2))
        okA = ok & np.isfinite(tk["AZ"]).all((1, 2))
        e = lambda A, m: float(np.mean([rigid_err12(tk["G"][i], A[i]) for i in np.flatnonzero(m)])) if m.any() else None
        # every frame with suit truth (not only the frames whose truth passes the check), and the wrong-lifted-foot rate
        # (gravity frame: y up; one ankle >= 10 cm higher than the other)
        G = tk["G"]
        al = tk["pres"] & np.isfinite(G).all((1, 2)) & np.isfinite(Q).all((1, 2))
        alA = al & np.isfinite(tk["AZ"]).all((1, 2))
        lift = G[:, 13, 1] - G[:, 14, 1]
        lf = al & (np.abs(np.nan_to_num(lift)) >= 0.10)
        wf = lambda A, m: float(np.mean(np.sign(A[m, 13, 1] - A[m, 14, 1]) != np.sign(lift[m]))) if m.any() else None
        res["real"].setdefault(tk["name"], {}).update(
            raw_all=e(tk["P"], al), temporal_all=e(Q, al), azure_all=e(tk["AZ"], alA), wf_raw=wf(tk["P"], lf),
            wf_tmp=wf(Q, lf), wf_az=wf(tk["AZ"], lf & np.isfinite(tk["AZ"]).all((1, 2))))
        res["real"][tk["name"]].update(raw=e(tk["P"], ok), temporal=e(Q, ok), azure=e(tk["AZ"], okA),
                                       raw_same=e(tk["P"], okA), temporal_same=e(Q, okA),
                                       j_raw=jitter(tk["P"]), j_tmp=jitter(Q), j_az=jitter(tk["AZ"]), j_truth=jitter(tk["G"]),
                                       found=float(tk["pres"].mean()))
        ex.append(dict(name="REAL " + tk["name"], kind="real", G=tk["G"][:SHOW], P=tk["P"][:SHOW], Q=Q[:SHOW],
                       AZ=tk["AZ"][:SHOW], good=tk["good"][:SHOW]))
    for k, s in enumerate(synth):
        Q = T.run_causal(net, s["P"], s["V"], s["pres"], s["cam"])
        P = np.where(s["pres"][:, None, None], s["P"], np.nan)
        err = lambda A: np.linalg.norm(A - s["G"], axis=-1).mean(-1) * 1000
        ei, eo = err(P), err(Q)
        bl = lambda A: np.stack([np.linalg.norm(A[:, a] - A[:, b], axis=-1) for a, b in T.BONES], -1)
        foot_v = lambda A: np.linalg.norm(A[1:, T.FEET] - A[:-1, T.FEET], axis=-1).mean(-1) * 1000
        on = (s["G"][1:, T.FEET, 1].min(1) < 0.05) & (np.linalg.norm(s["G"][1:, T.FEET] - s["G"][:-1, T.FEET], axis=-1).max(1) < 0.01)
        res["synth"][f"clip {k}"] = dict(
            raw=float(np.nanmean(ei)), temporal=float(np.nanmean(eo)),
            air_raw=float(np.nanmean(ei[s["air"]])) if s["air"].any() else None,
            air_tmp=float(np.nanmean(eo[s["air"]])) if s["air"].any() else None,
            j_raw=jitter(P), j_tmp=jitter(Q), j_truth=jitter(s["G"]),
            bone_raw=float(np.nanmean(np.nanstd(bl(P), 0)) * 1000), bone_tmp=float(np.nanmean(np.nanstd(bl(Q), 0)) * 1000),
            slide_raw=float(np.nanmean(foot_v(P)[on])) if on.any() else None,
            slide_tmp=float(np.nanmean(foot_v(Q)[on])) if on.any() else None)
        if k < 4:
            ex.append(dict(name=f"SIM clip {k}" + (" (jumps)" if s["air"].any() else ""), kind="sim", G=s["G"][:SHOW],
                           P=P[:SHOW], Q=Q[:SHOW], AZ=np.full_like(s["G"][:SHOW], np.nan), good=np.ones(SHOW, bool)))
    agg = lambda D, k: float(np.mean([v[k] for v in D.values() if v.get(k) is not None])) if any(
        v.get(k) is not None for v in D.values()) else None
    res["real_mean"] = {k: agg(res["real"], k) for k in next(iter(res["real"].values()))} if res["real"] else {}
    res["synth_mean"] = {k: agg(res["synth"], k) for k in next(iter(res["synth"].values()))} if res["synth"] else {}
    return res, ex


def pack(A):
    """(T, 30, 3) metres -> nested lists of mm ints (null where missing)"""
    A = np.asarray(A, np.float32)
    out = []
    for f in A:
        out.append(None if not np.isfinite(f).all() else np.round(f * 1000).astype(int).ravel().tolist())
    return out


def parse_log():
    rows = []
    if not os.path.exists(LOG):
        return rows, None, None
    total = None
    for ln in open(LOG, errors="ignore"):
        mm = re.match(r"step (\d+)/(\d+) train last-frame (\d+) mm \| val: input (\d+) mm -> temporal (\d+) mm \| ([\d.]+) s/step", ln)
        if mm:
            s, total = int(mm.group(1)), int(mm.group(2))
            rows.append(dict(step=s, train=int(mm.group(3)), val_in=int(mm.group(4)), val_out=int(mm.group(5)),
                             sps=float(mm.group(6))))
    return rows, total, (rows[-1]["sps"] if rows else None)


def main(dpath):
    if not os.path.exists(CACHE):
        build_cache(dpath)
    C = torch.load(CACHE, weights_only=False)
    real, fstep = C["takes"], C["frame_step"]
    synth = synth_set()
    torch.set_num_threads(4)
    hist = json.load(open(OUT))["history"] if os.path.exists(OUT) else []
    last_m = None
    while True:
        rows, total, sps = parse_log()
        cur = dict(updated=time.time(), frame_step=fstep, log=rows, total=total, sec_per_step=sps, history=hist)
        mt = os.path.getmtime(CKPT) if os.path.exists(CKPT) else None
        if mt and mt != last_m:
            time.sleep(2)  # let the save finish
            try:
                ck = torch.load(CKPT, map_location="cpu")
                net = T.TemporalNet().eval()
                net.load_state_dict(ck["model"])
                t0 = time.time()
                res, ex = evaluate(net, real, synth)
                hist = [h for h in hist if h["step"] != ck["step"]] + [dict(step=ck["step"], **res)]
                cur.update(history=hist, examples=[dict(name=e["name"], kind=e["kind"], G=pack(e["G"]), P=pack(e["P"]),
                                                        Q=pack(e["Q"]), AZ=pack(e["AZ"]), good=e["good"].tolist()) for e in ex],
                           examples_step=ck["step"])
                last_m = mt
                print(f"evaluated step {ck['step']} in {time.time() - t0:.0f} s: real {res['real_mean'].get('raw', 0):.0f} -> "
                      f"{res['real_mean'].get('temporal', 0):.0f} mm, jitter {res['real_mean'].get('j_raw', 0):.1f} -> "
                      f"{res['real_mean'].get('j_tmp', 0):.1f} | all frames {res['real_mean'].get('raw_all', 0):.0f} -> "
                      f"{res['real_mean'].get('temporal_all', 0):.0f} (Azure {res['real_mean'].get('azure_all', 0):.0f}) mm, "
                      f"wrong foot {res['real_mean'].get('wf_raw') or 0:.0%} -> {res['real_mean'].get('wf_tmp') or 0:.0%} "
                      f"(Azure {res['real_mean'].get('wf_az') or 0:.0%})", flush=True)
            except Exception as e:
                print("eval failed:", type(e).__name__, e, flush=True)
        if "examples" not in cur and os.path.exists(OUT):  # keep the last examples between checkpoints
            try:
                old = json.load(open(OUT))
                cur["examples"], cur["examples_step"] = old.get("examples", []), old.get("examples_step")
            except Exception:
                pass
        with open(OUT + ".tmp", "w") as fh:
            json.dump(cur, fh)
        os.replace(OUT + ".tmp", OUT)
        time.sleep(20)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "_archive", "depth_v3_step8000.pt"))
