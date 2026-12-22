"""Fixed held-out test set for legs and jumps (training dashboard "Legs" charts): data/leg_test.pt

96 frames, one person each, 2.5-4.5 m from the camera, legs in view:
  48 held-out CMU mocap frames: 6 from each of the 8 held-out jump / raised-leg clips (prep_mocap_bank.HOLDOUT, never
     trained on): the highest jump frames (spread over the flight) and the frames with the most raised thigh
  48 freshly generated frames (new random seed, validation-set bodies and upper bodies): the single leg poses of
     leg_poses.CATS and peak / mid-flight frames of the jump, trampoline, hop, high-knee and kick progressions
Per person: height of the lowest foot above the floor ("air", m) and the larger thigh lift from hanging (deg).
Groups on the dashboard: mid-air (air > 0.15 m), raised leg (thigh lift > 45 deg, on the floor), on the floor.
Also scores the step-16000 model on it (the "before the retrain" reference lines).

usage: python build_leg_test.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import math
import os
import pickle

os.environ["SHAPE_MIX"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from depth_sim import DepthSim, BODY
from leg_poses import CATS, make, render_keys, sequence, standing_rows
from build_gen_bank import SEQS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMU = os.path.join(HERE, "..", "real_data", "cmu_mocap")
OUT = os.path.join(HERE, "data", "leg_test.pt")
CLIPS = ["13_39", "16_03", "49_02", "85_01", "75_16", "05_05", "05_14", "49_18"]


def tilt_only(aa):  # as prep_mocap_bank: keep the tilt against gravity, drop the heading
    R = Rotation.from_rotvec(aa).as_matrix()
    f, u = R @ np.array([0, 0, 1.0]), R @ np.array([0, 1.0, 0])
    h = np.where(np.hypot(f[:, 0], f[:, 2]) > 0.3, np.arctan2(f[:, 0], f[:, 2]), np.arctan2(u[:, 0], u[:, 2]))
    return Rotation.from_matrix(Rotation.from_euler("y", -h[:, None]).as_matrix() @ R).as_rotvec()


def foot_air(d):  # as prep_mocap_bank: lowest foot above the clip's floor, one-frame teleports removed
    low = np.min(np.stack([d[k][:, 1] for k in ("j_lfoot", "j_rfoot", "j_ltoes", "j_rtoes")]), 0)
    fps = float(d["fps"])
    dl = np.diff(low)
    dt = np.linalg.norm(np.diff(d["trans"], axis=0), axis=1)
    dl[(np.abs(dl) * fps > 6) | (dt * fps > 6)] = 0
    low = np.r_[low[0], low[0] + np.cumsum(dl)]
    air = np.clip(low - np.percentile(low, 3), 0, 2.0)
    air[air < 0.03] = 0
    return air


def lift_deg(kp):
    """Larger thigh angle from hanging straight down, in the body frame (pelvis -> mid-shoulder = up)."""
    up = kp[:, [5, 6]].mean(1) - kp[:, [9, 10]].mean(1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = []
    for h, k in ((9, 11), (10, 12)):
        t = kp[:, k] - kp[:, h]
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        out.append(np.degrees(np.arccos(np.clip(-(t * up).sum(1), -1, 1))))
    return np.max(out, 0)


def spread_pick(score, n, gap):
    """n frames with the highest score, at least `gap` frames apart."""
    out = []
    for t in np.argsort(-score):
        if all(abs(int(t) - o) >= gap for o in out):
            out.append(int(t))
        if len(out) == n:
            break
    return out


def main():
    torch.set_grad_enabled(False)
    g = np.random.default_rng(2026)
    sim = DepthSim("val", device="cuda", seed=0)
    kpf = lambda P, S: np.concatenate([sim.body(np.where(np.arange(204) < 6, 0, P[i:i + 512]).astype(np.float32),
                                                S[i:i + 512])[1][:, BODY].cpu().numpy() for i in range(0, len(P), 512)])
    rows, shapes, airs, kinds, kids = [], [], [], [], []
    # ---- held-out mocap
    for clip in CLIPS:
        d = np.load(os.path.join(CMU, "fit", clip + ".npz"))
        pz = d["pose"].astype(np.float32).copy()
        pz[:, 3:6] = tilt_only(pz[:, 3:6])
        pz[:, :3] = 0
        S = np.repeat(d["shape"][None], len(pz), 0).astype(np.float32)
        kp = kpf(pz, S)
        kp = np.einsum("tij,tnj->tni", Rotation.from_rotvec(pz[:, 3:6]).as_matrix(), kp)
        air, lift = foot_air(d), lift_deg(kp)
        gap = max(3, int(float(d["fps"]) / 5))
        pick = spread_pick(air, 3, gap) if air.max() > 0.15 else []
        pick += [t for t in spread_pick(lift, 6, gap) if t not in pick][:6 - len(pick)]
        for t in pick:
            rows.append(pz[t]); shapes.append(d["shape"]); airs.append(float(air[t]))
            kinds.append(f"mocap {clip}"); kids.append(None)
    # ---- generated, on validation-set bases
    recs = []
    for f in sorted(glob.glob(os.path.join(HERE, "data", "full", "v2", "*.pkl"))):
        recs += pickle.load(open(f, "rb"))
    vp = np.concatenate([r["pose"] for r in recs if bool(r["val"])]).astype(np.float32)
    vs = np.concatenate([r["shape"] for r in recs if bool(r["val"])]).astype(np.float32)
    vp[:, :6] = 0
    vkp = kpf(vp, vs)
    st = standing_rows(vkp)
    up = np.flatnonzero((vkp[:, 21, 1] > vkp[:, 0, 1]) & (vkp[:, 22, 1] > vkp[:, 0, 1]))
    up = up if len(up) else st
    cats = list(CATS)
    for i in range(24):
        b = int(st[g.integers(len(st))])
        c = cats[i % len(cats)]
        rows.append(make(vp[b], c, g)); shapes.append(vs[b])
        airs.append(float(g.uniform(0.1, 0.6)) if c == "both feet off floor" else 0.0)
        kinds.append(f"generated {c}"); kids.append(float(g.uniform(6, 12)) if i % 4 == 3 else None)
    for i in range(24):
        b, bu = int(st[g.integers(len(st))]), int(up[g.integers(len(up))])
        kind = SEQS[i % len(SEQS)]
        P, air = render_keys(sequence(kind, g), vp[b], vp[bu])
        if air.max() > 0.1:
            fl = np.flatnonzero(air > 0.3 * air.max())
            t = int(np.argmax(air)) if i % 2 == 0 else int(fl[g.integers(len(fl))])
        else:
            t = int(np.argmax(lift_deg(kpf(P.astype(np.float32), np.repeat(vs[b][None], len(P), 0)))))
        rows.append(P[t]); shapes.append(vs[b]); airs.append(float(air[t]))
        kinds.append(f"generated {kind}"); kids.append(float(g.uniform(6, 12)) if i % 4 == 3 else None)
    sim.pose, sim.shape = np.array(rows, np.float32), np.array(shapes, np.float32)
    sim.air = np.zeros(len(rows), np.float32)
    X, T, tags = [], [], dict(air=[], lift=[], kind=[], child=[])
    for i in range(len(rows)):
        for attempt in range(80):
            sim.rng = np.random.default_rng(10_000 + i + 1000 * attempt)
            sim.ir_rng = np.random.default_rng(20_000 + i + 1000 * attempt)
            sim.n_people = 1
            sc = DepthSim.sample_scene(sim)
            sim.n_people = None
            sc["people"][0].update(idx=i, tilt=(0.0, 0.0), child=kids[i], yaw=float(g.uniform(0, 2 * math.pi)),
                                   no_seat=True, air=airs[i])
            sim.sample_scene = lambda sc=sc: sc
            x, t = sim.batch(1, bg_p=0.7)[:2]
            del sim.sample_scene
            t = t[0]
            if len(t["kp2d"]) != 1 or bool(t["ign"][0]):
                continue
            k2 = t["kp2d"][0].cpu().numpy()
            inside = ((k2[:, :2] > 0.01) & (k2[:, :2] < 0.99)).all()
            dist = float(t["root"][0, 2])
            legs_seen = float(t["vis"][0, 9:21].float().mean())
            if inside and 2.5 < dist < 4.5 and legs_seen > 0.6:
                break
        else:
            print(f"row {i} ({kinds[i]}): no clean placement, skipped")
            continue
        X.append(x[0].half().cpu())
        T.append({k: v.cpu() for k, v in t.items()})
        a3 = t["abs3d"][0].cpu().numpy()[None]
        tags["air"].append(airs[i]); tags["lift"].append(float(lift_deg(a3)[0]))
        tags["kind"].append(kinds[i]); tags["child"].append(kids[i] is not None)
    tags = {k: np.array(v) for k, v in tags.items()}
    L = dict(x=torch.stack(X), targets=T, tags=tags)
    air, lift = tags["air"], tags["lift"]
    print(f"{len(X)} frames: mid-air {np.sum(air > 0.15)}, raised leg on the floor {np.sum((air <= 0.15) & (lift > 45))}, "
          f"rest {np.sum((air <= 0.15) & (lift <= 45))} | children {tags['child'].sum()} | max air {air.max():.2f} m")
    # ---- reference: the step-16000 model
    import train_depth as td
    import viewer_export as ve
    m, step = ve.load(os.path.join(HERE, "_archive", "depth_step16000.pt"))
    m = m.cuda().eval()
    L["base"] = dict(step=step, **td.leg_check(m, L))
    print("step", step, {k: round(v, 1) for k, v in L["base"].items() if isinstance(v, float)})
    torch.save(L, OUT)
    print("->", OUT, f"({os.path.getsize(OUT) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
