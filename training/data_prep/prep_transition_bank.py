r"""Transition poses for the SMPL-X (AMASS) simulator people: the poses still tracked badly AND every pose on the way to
them. Each generated row takes a real AMASS body (its stance, torso, legs, other arm) and moves one arm (or both, or
one leg) a random fraction t ~ U(0, 1) of the way from that body's own pose to a target pose (rotation slerp at the
shoulder / elbow, or hip / knee). So the bank holds the start, the end, and everything between, in equal amounts.

Kinds (rows; targets relative to the body, so with the simulator's random body yaw they are seen from every side):
  raise        one or both arms raised: hands above the shoulders / overhead, front / side / slightly back, elbow
               straight to 90 deg
  point fwd    a straight arm pointing along the body's forward or backward axis (= toward / away from the camera
               when the person faces it or turns away), up to +-35 deg off that axis
  across       arm reaching / pointing across the body to the other side (low to above the head)
  crossed      both arms: folded across the chest (elbows 100-145 deg), or crossed at the forearms / wrists in front
  knee raise   one leg: hip flexed 20-120 deg and knee bent 20-140 deg (high knee, march, jog phases, kick-back)
Rows whose arm passes through the torso are dropped (elbow / wrist < 11 cm from the trunk axis).

Writes (the existing banks are not changed):
  <KJT_DATA>\amass_bank_trans.npz          amass_bank_aug.npz + the transition rows (clip "trans_<kind>_<src>")
  <KJT_DATA>\amass_bank_trans_posew.npy    sampling weights (below)
  <KJT_DATA>\amass_bank_trans_meta.npz     kind, t, source row per transition row (previews / stats)
Weights: original rows keep their pose-focus weights, times x3 for a knee bent 90-150 deg and x4 below 90 deg (all
depths of real mocap squats / lunges / kneels); transition rows get TRANS_SHARE of all draws, split by SHARE.
usage: python prep_transition_bank.py [scale=1.0]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot, Slerp

import prep_leg_weights as L
from pose_conditions import ORDER, conditions, knee_angle
from prep_point_bank import joints, jslice

SRC = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_bank_aug.npz")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_bank_trans.npz")
N = dict(raise_=70000, point_fwd=55000, across=45000, crossed=45000, knee_raise=60000)
SHARE = dict(raise_=0.10, point_fwd=0.05, across=0.12, crossed=0.16, knee_raise=0.06)  # of all AMASS draws
UPRIGHT = 60  # deg: bent-knee boost only for bodies with the torso this close to vertical (not lying / crawling)
TRANS_SHARE = sum(SHARE.values())
L_HIP, R_HIP, L_KNEE, R_KNEE = 1, 2, 4, 5
ARM = {1: (16, 18), -1: (17, 19)}  # side sign -> SMPL-X shoulder, elbow


def unit(v):
    return v / np.linalg.norm(v)


def align(a, b):
    ax = np.cross(a, b)
    ang = np.arccos(np.clip(a @ b, -1, 1))
    return Rot.from_rotvec(ax / max(np.linalg.norm(ax), 1e-8) * ang)


def arm_target(s, u, flex, g, fore=None):
    """shoulder rotation R and elbow rotation E (local, collar frame; rest arm along (s, 0, 0)) putting the upper arm
    along u with the elbow bent `flex` rad; the twist is chosen so the forearm points along `fore`, or for a free arm,
    bends forward / up (a natural elbow), with some jitter"""
    r0 = np.array([s, 0.0, 0.0])
    E = Rot.from_euler("y", -s * flex)  # flexion: forearm swings forward from the T-pose
    A = align(r0, u)
    psis = np.linspace(-np.pi, np.pi, 48, endpoint=False)
    f = np.stack([(A * Rot.from_rotvec(r0 * p) * E).apply(r0) for p in psis])
    free = fore is None
    if free:
        pref = np.array([0, 0.35, 1.0]) - (np.array([0, 0.35, 1.0]) @ u) * u
        if np.linalg.norm(pref) < 1e-3:
            pref = np.array([0, 1.0, 0])
        fore = unit(pref)
    best = psis[int(np.argmax(f @ fore))] + g.normal(0, 0.25 if free else 0.08)
    return (A * Rot.from_rotvec(r0 * best)), E


def make(kind, n, z, w, g, src=None, t=None, seeds=None):
    """src / t / seeds: fixed source rows, transition fractions and per-row target seeds (previews: one target, many t)"""
    if src is None:
        upright = np.flatnonzero(w > 0)
        src = upright[np.minimum(np.searchsorted(np.cumsum(w[upright]) / w[upright].sum(), g.random(n)), len(upright) - 1)]
    pose = z["pose"][src].copy()
    t = None if t is None else np.asarray(t, np.float32)
    if t is None:
        t = g.random(n).astype(np.float32)
    for i in range(n):
        gi = np.random.default_rng(int(seeds[i])) if seeds is not None else g
        if kind == "knee_raise":
            s = 1 if gi.random() < 0.5 else -1
            hip, knee = (L_HIP, L_KNEE) if s == 1 else (R_HIP, R_KNEE)
            phi = np.radians(gi.uniform(20, 120)) if gi.random() < 0.8 else np.radians(gi.uniform(-25, 20))  # some kick-backs
            th = np.radians(gi.uniform(20, 140))
            H1 = Rot.from_euler("xz", [-phi, s * gi.uniform(-0.05, 0.25)])
            K1 = Rot.from_euler("x", th)
            for j, R1 in ((hip, H1), (knee, K1)):
                R0 = Rot.from_rotvec(pose[i, jslice(j)])
                pose[i, jslice(j)] = Slerp([0, 1], Rot.concatenate([R0, R1]))(t[i]).as_rotvec()
            continue
        arms = []
        if kind == "raise_":
            both = gi.random() < 0.35
            sides = [1, -1] if both else [1 if gi.random() < 0.5 else -1]
            az0, el0 = gi.uniform(-0.5, 1.6), gi.uniform(0.25, 1.45)  # azimuth from the side (0) to the front (pi/2)
            for s in sides:
                az = az0 + (gi.normal(0, 0.25) if both else 0)
                el = np.clip(el0 + (gi.normal(0, 0.15) if both else 0), 0.15, 1.55)
                u = unit(np.array([s * np.cos(el) * np.cos(az), np.sin(el), np.cos(el) * np.sin(az)]))
                arms.append((s, u, np.radians(gi.uniform(0, 90)) if gi.random() < 0.6 else np.radians(gi.uniform(0, 15)), None))
        elif kind == "point_fwd":
            s = 1 if gi.random() < 0.5 else -1
            back = gi.random() < 0.3
            zc = -1.0 if back else 1.0
            u = unit(np.array([s * gi.uniform(-0.25, 0.55), gi.uniform(-0.55, 0.6) if not back else gi.uniform(-0.8, 0.2), zc]))
            arms.append((s, u, np.radians(gi.uniform(0, 20)), None))
        elif kind == "across":
            s = 1 if gi.random() < 0.5 else -1
            u = unit(np.array([-s * gi.uniform(0.3, 1.0), gi.uniform(-0.6, 0.8), gi.uniform(0.25, 1.0)]))
            arms.append((s, u, np.radians(gi.uniform(0, 60)), None))
        elif kind == "crossed":
            if gi.random() < 0.6:  # folded across the chest: upper arms down-forward, forearms across in front
                for s in (1, -1):
                    u = unit(np.array([s * gi.uniform(-0.05, 0.25), -gi.uniform(0.55, 0.9), gi.uniform(0.25, 0.6)]))
                    fore = unit(np.array([-s * 1.0, gi.uniform(-0.1, 0.35), gi.uniform(0.05, 0.35)]))
                    arms.append((s, u, np.radians(gi.uniform(100, 145)), fore))
            else:  # crossed at the forearms / wrists in front (low X, chest-high X, overhead X)
                y = gi.uniform(-0.7, 0.9)
                for s in (1, -1):
                    u = unit(np.array([-s * gi.uniform(0.15, 0.55), y + gi.normal(0, 0.1), gi.uniform(0.45, 1.0)]))
                    arms.append((s, u, np.radians(gi.uniform(0, 50)), None))
        for s, u, flex, fore in arms:
            R1, E1 = arm_target(s, u, flex, g, fore)
            sh, el = ARM[s]
            for j, X1 in ((sh, R1), (el, E1)):
                X0 = Rot.from_rotvec(pose[i, jslice(j)])
                pose[i, jslice(j)] = Slerp([0, 1], Rot.concatenate([X0, X1]))(t[i]).as_rotvec()
    return pose, z["shape"][src].copy(), src, t


def through_torso(kp):
    pel = kp[:, [9, 10]].mean(1)
    a, b = pel, kp[:, 29]
    ab = b - a
    bad = np.zeros(len(kp), bool)
    for j in (7, 8, 21, 22):
        p = kp[:, j]
        s_ = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        bad |= np.linalg.norm(p - (a + s_[:, None] * ab), axis=1) < 0.11
    return bad


def main(scale=1.0):
    import smplx
    from prep_amass_bank import MODELS
    g = np.random.default_rng(11)
    z = dict(np.load(SRC, allow_pickle=True))  # in memory: NpzFile re-reads an array on every access
    m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False,
                     flat_hand_mean=True).to("cuda")
    print("joints of the source bank ...", flush=True)
    kp0 = joints(z["pose"], z["shape"], m)
    up0 = Rot.from_rotvec(z["pose"][:, :3]).inv().apply([0, 1, 0])
    k0 = knee_angle(kp0)
    trunk = kp0[:, 29] - kp0[:, [9, 10]].mean(1)
    tilt = np.degrees(np.arccos(np.clip((trunk * up0).sum(1) / np.linalg.norm(trunk, axis=1), -1, 1)))
    gen = np.char.startswith(z["clip"].astype(str), "generated_")
    w_old = np.load(SRC.replace(".npz", "_posew.npy"))
    # base bodies: arm kinds draw from the pose-focused real mocap (any stance: standing, squats, bends, jogs);
    # knee raises from bodies standing / walking upright on straight-ish legs
    base_arm = np.where(gen, 0, w_old)
    base_leg = np.where(~gen & (tilt < 25) & (k0 > 150), 1.0, 0)
    rows = {}
    for kind, n in N.items():
        n = int(n * scale)
        pose, shape, src, t = make(kind, n, z, base_leg if kind == "knee_raise" else base_arm, g)
        kp = joints(pose, shape, m)
        bad = through_torso(kp) if kind != "knee_raise" else np.zeros(n, bool)
        keep = ~bad
        rows[kind] = dict(pose=pose[keep], shape=shape[keep], src=src[keep], t=t[keep], kp=kp[keep],
                          up=Rot.from_rotvec(pose[keep, :3]).inv().apply([0, 1, 0]))
        print(f"{kind:10s}: {n} made, {bad.mean():.1%} dropped (arm through the torso), {keep.sum()} kept", flush=True)
    # weights
    mult = np.where(tilt < UPRIGHT, np.where(k0 < 90, 4.0, np.where(k0 < 150, 3.0, 1.0)), 1.0)
    w0 = w_old * mult
    w0 = w0 / w0.sum() * (1 - TRANS_SHARE)
    parts_w = [w0]
    for kind, r in rows.items():
        parts_w.append(np.full(len(r["t"]), SHARE[kind] / len(r["t"])))
    w = np.concatenate(parts_w)
    allr = list(rows.items())
    clip = [z["clip"]] + [np.array([f"trans_{k.rstrip('_')}_{z['clip'][s_]}"[:87] for s_ in r["src"]]) for k, r in allr]
    np.savez(OUT, pose=np.concatenate([z["pose"]] + [r["pose"] for _, r in allr]),
             shape=np.concatenate([z["shape"]] + [r["shape"] for _, r in allr]),
             air=np.concatenate([z["air"]] + [z["air"][r["src"]] for _, r in allr]),
             clip=np.concatenate(clip), weight=np.concatenate([z["weight"]] + [np.full(len(r["t"]), z["weight"].mean()) for _, r in allr]))
    np.save(OUT.replace(".npz", "_posew.npy"), w)
    n0 = len(z["pose"])
    kinds = np.concatenate([np.full(n0, "")] + [np.full(len(r["t"]), k.rstrip("_")) for k, r in allr])
    np.savez(OUT.replace(".npz", "_meta.npz"), kind=kinds, t=np.concatenate([np.full(n0, -1.0, np.float32)] + [r["t"] for _, r in allr]),
             src=np.concatenate([np.arange(n0)] + [r["src"] for _, r in allr]))
    # share of draws per condition: before (pose-focus bank) and after
    kp = np.concatenate([kp0] + [r["kp"] for _, r in allr])
    up = np.concatenate([up0] + [r["up"] for _, r in allr])
    c = conditions(kp, up)
    c_old = {k: v[:n0] for k, v in c.items()}
    wo = w_old / w_old.sum()
    print(f"\n{len(w)} rows ({len(w) - n0} transition rows) -> {OUT}\nshare of SMPL-X draws, before -> after:")
    for k in ORDER:
        if k in c:
            print(f"  {k:22s} {wo[c_old[k]].sum():6.1%} -> {w[c[k]].sum():6.1%}")
    tt = np.concatenate([r["t"] for _, r in allr])
    print("transition t (0 = source pose, 1 = target) per fifth:", np.round(np.histogram(tt, 5, (0, 1))[0] / len(tt), 3))


def reweight():
    """new sampling weights for the existing bank (SHARE / UPRIGHT changed), poses unchanged"""
    import smplx
    from prep_amass_bank import MODELS
    z = dict(np.load(SRC, allow_pickle=True))
    meta = np.load(OUT.replace(".npz", "_meta.npz"))
    m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False,
                     flat_hand_mean=True).to("cuda")
    kp0 = joints(z["pose"], z["shape"], m)
    up0 = Rot.from_rotvec(z["pose"][:, :3]).inv().apply([0, 1, 0])
    k0 = knee_angle(kp0)
    trunk = kp0[:, 29] - kp0[:, [9, 10]].mean(1)
    tilt = np.degrees(np.arccos(np.clip((trunk * up0).sum(1) / np.linalg.norm(trunk, axis=1), -1, 1)))
    w_old = np.load(SRC.replace(".npz", "_posew.npy"))
    mult = np.where(tilt < UPRIGHT, np.where(k0 < 90, 4.0, np.where(k0 < 150, 3.0, 1.0)), 1.0)
    w0 = w_old * mult
    w0 = w0 / w0.sum() * (1 - TRANS_SHARE)
    w = np.zeros(len(meta["kind"]))
    w[:len(w0)] = w0
    for kind, sh in SHARE.items():
        sel = meta["kind"] == kind.rstrip("_")
        w[sel] = sh / sel.sum()
    np.save(OUT.replace(".npz", "_posew.npy"), w)
    lying = tilt >= UPRIGHT
    print(f"weights -> {OUT.replace('.npz', '_posew.npy')}: mocap rows {w0.sum():.0%}, " +
          ", ".join(f"{k.rstrip('_')} {v:.0%}" for k, v in SHARE.items()) +
          f"; bent-knee mocap draws lying/crawling {w0[lying & (k0 < 150)].sum() / w0[k0 < 150].sum():.0%} "
          f"(before {w_old[lying & (k0 < 150)].sum() / w_old[k0 < 150].sum():.0%} of the old bent-knee draws)", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "reweight":
    reweight()
elif __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
