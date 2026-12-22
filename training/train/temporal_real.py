r"""Real error sequences of the frame model, for the temporal network.

build: runs a frame-model checkpoint on EVERY frame of every UNIPD training take-camera (subjects 3-12, the same
take-cameras real_unipd.py trains on, minus the held-out subject 3-4 viewer takes) and stores, per take, the tracked
person's skeleton (gravity frame), the frame model's visibility, the re-timed suit truth and the per-joint
"truth is on the person in depth" mask. These takes were downloaded at 5 fps (0.2 s between frames).
  -> <KJT_DATA>\temporal_real_train.pt
stats: measures the frame model's real error patterns on them (what the temporal noise model is calibrated to).

usage: python temporal_real.py build [frame_ckpt]   |   python temporal_real.py stats
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import sys
import time

import numpy as np
import torch

OUT = os.environ.get("REAL_SEQ", (_os.environ.get("KJT_DATA", "kjt_data") + r"\temporal_real_train.pt"))
SUP = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]  # the 12 joints the suit defines like ours (unipd_eval.OURS order)


def build(dpath):
    import temporal_net as T
    import viewer_real34
    from model_depth import OneStageDepth
    from real_unipd import TAKE_MM
    from unipd_eval import XS, XS_TO_OURS, to_model
    from unipd_frames import joint_ok, truth
    from unipd_sync import DIR, OUT as SYNC, load
    m = OneStageDepth().to("cuda").eval()
    ck = torch.load(dpath, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    step = ck.get("step", "?")
    del ck
    chk = json.load(open(os.path.join(SYNC, "_check.json")))
    held = tuple(t.split("__")[0] + "__" for t in viewer_real34.TAKES)
    names = sorted(k for k, v in chk.items() if v.get("after_mm", 1e9) <= TAKE_MM and not k.startswith(held)
                   and not k.startswith(("sbj01", "sbj02")))
    print(f"{len(names)} take-cameras, frame model step {step}", flush=True)
    takes, t0, nf = [], time.time(), 0
    for k, name in enumerate(names):
        z = load(os.path.join(DIR, name))
        c = chk[name]
        n = len(z["t"])
        D = np.stack([to_model(z["depth"][i], z["K"]) for i in range(n)])
        dets = T.frame_model_seq(m, D, "cuda")
        Tg = T.cam_to_grav(z["T_world_cam"])
        P, V, pres = T.track_single(dets, Tg)
        G = np.full((n, 30, 3), np.nan, np.float32)
        jm = np.zeros((n, 12), bool)
        for i in range(n):
            if not np.isfinite(z["suit"][i, 0]).all():
                continue
            S = truth(z, c, i)
            G[i] = S[XS_TO_OURS] @ Tg[:3, :3].T + Tg[:3, 3]
            jm[i] = joint_ok(z["depth"][i], z["K"], S[XS])
        # the tracker can lock onto someone else: keep detections near the suit's pelvis only
        far = np.linalg.norm(np.nan_to_num(P[:, [9, 10]].mean(1) - G[:, [9, 10]].mean(1), nan=9), axis=-1) > 0.6
        known = np.isfinite(G).all((1, 2))
        pres = pres & ~(far & known)
        takes.append(dict(name=name[:-4], P=P, V=V, pres=pres, G=G, jm=jm, t=np.asarray(z["t"], np.float64),
                          cam=Tg[:3, 3].astype(np.float32)))
        nf += n
        if k % 50 == 0:
            print(f"{k + 1}/{len(names)} take-cameras, {nf} frames, {time.time() - t0:.0f} s", flush=True)
    torch.save(dict(takes=takes, frame_step=step), OUT)
    print(f"{nf} frames -> {OUT}", flush=True)


def stats():
    """real error patterns of the frame model (gravity frame, y up, floor 0)"""
    import re
    C = torch.load(OUT, weights_only=False)
    rows = []
    E, VIS, HID, MOT = [], [], [], []
    swap_n = swap_d = 0
    lift_t, lift_p = [], []
    air_t, air_p = [], []
    dz, scale = [], []
    ac_pairs = []
    for tk in C["takes"]:
        P, G, jm, pres, cam = tk["P"], tk["G"], tk["jm"], tk["pres"], tk["cam"]
        ok = pres & np.isfinite(G).all((1, 2))
        mot = (re.search(r"_(jog|walk|run|jump|squat|bend|sit)", tk["name"]) or [None, "other"])[1]
        R = np.full((len(P), 12, 3), np.nan, np.float32)
        for i in np.flatnonzero(ok):
            p, g = P[i, SUP], G[i, SUP]
            r = (p - p[:2].mean(0)) - (g - g[:2].mean(0))  # pelvis-aligned residual
            r[~jm[i]] = np.nan
            R[i] = r
            E.append(np.linalg.norm(r, axis=-1))
            pel = g[:2].mean(0)
            ray = pel - cam
            ray /= np.linalg.norm(ray)
            HID.append(((g - pel) @ ray) > 0.05)
            MOT.append(mot)
            # depth error of the whole person along the camera ray (absolute, not pelvis aligned)
            dz.append(float((P[i, [9, 10]].mean(0) - pel) @ ray))
            bl = lambda A: np.linalg.norm(A[[2, 3, 6, 7]] - A[[0, 1, 4, 5]], axis=-1).sum()  # thighs + shins
            scale.append(bl(p) / bl(g))
            lift = g[4, 1] - g[5, 1]  # left ankle higher than right (m)
            if abs(lift) >= 0.10 and jm[i, 4] and jm[i, 5]:
                swap_d += 1
                swap_n += np.sign(p[4, 1] - p[5, 1]) != np.sign(lift)
                hi = 4 if lift > 0 else 5
                lift_t.append(g[hi, 1] - g[9 - hi, 1])
                lift_p.append(p[hi, 1] - p[9 - hi, 1])
            fy = min(G[i, 13, 1], G[i, 14, 1])
            if fy > 0.15:
                air_t.append(fy)
                air_p.append(min(P[i, 13, 1], P[i, 14, 1]))
        # temporal correlation of the residual at the 0.2 s frame spacing
        a, b = R[:-1], R[1:]
        m = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
        if m.any():
            ac_pairs.append((a[m], b[m]))
    E = np.array(E)
    HID = np.array(HID)
    MOT = np.array(MOT)
    names = ["L hip", "R hip", "L knee", "R knee", "L ankle", "R ankle", "L shoulder", "R shoulder", "L elbow",
             "R elbow", "L wrist", "R wrist"]
    print(f"{len(E)} real frames with the person found and suit truth (5 fps)")
    print("per joint (pelvis aligned, mm): visible / hidden")
    for j in range(12):
        v, h = E[~HID[:, j], j], E[HID[:, j], j]
        print(f"  {names[j]:10s} {np.nanmean(v) * 1000:5.0f} / {np.nanmean(h) * 1000:5.0f}   (hidden {HID[:, j].mean():.0%})")
    for mo in sorted(set(MOT)):
        print(f"  motion {mo:6s} {np.nanmean(E[MOT == mo]) * 1000:5.0f} mm  ({(MOT == mo).sum()} frames)")
    big = np.nanmean(E, 1) > 0.15
    print(f"frames with mean error > 150 mm: {big.mean():.1%}")
    print(f"wrong lifted foot (one ankle >= 10 cm higher): {swap_n / max(swap_d, 1):.1%} of {swap_d}")
    lt, lp = np.array(lift_t), np.array(lift_p)
    print(f"raised ankle height above the other: truth {lt.mean() * 100:.1f} cm, model {lp.mean() * 100:.1f} cm "
          f"(ratio {np.median(lp / lt):.2f} median)")
    if air_t:
        at, ap = np.array(air_t), np.array(air_p)
        print(f"mid-air (both feet > 15 cm, {len(at)} frames): lowest foot truth {at.mean() * 100:.0f} cm, model "
              f"{ap.mean() * 100:.0f} cm")
    dz = np.array(dz)
    print(f"depth error along the camera ray: mean {dz.mean() * 1000:+.0f} mm, sd {dz.std() * 1000:.0f} mm")
    sc = np.array(scale)
    print(f"leg length model / truth: mean {sc.mean():.3f}, sd {sc.std():.3f}")
    a = np.concatenate([p[0] for p in ac_pairs]).reshape(-1)
    b = np.concatenate([p[1] for p in ac_pairs]).reshape(-1)
    k = np.isfinite(a) & np.isfinite(b)
    print(f"residual correlation between frames 0.2 s apart: {np.corrcoef(a[k], b[k])[0, 1]:.2f}; per-coordinate sd "
          f"{a[k].std() * 1000:.0f} mm")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2] if len(sys.argv) > 2 else "_archive/depth_legs_step16000_final.pt")
    else:
        stats()
