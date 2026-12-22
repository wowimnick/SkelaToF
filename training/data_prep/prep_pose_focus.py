"""Target-pose sampling weights for the simulator's motion-capture pose banks (POSE_FOCUS=1 in depth_sim / sx_people).

Starts from the leg-coverage weights (prep_leg_weights.py) and draws these poses more often, over their WHOLE range
(going down, at the bottom, coming up; not only the extreme), at every body rotation (people are placed with a
uniform random yaw, so facing away / sideways comes for free):
  toe touch / deep forward bend (torso > 70 deg from upright, hands low)    x8
  partial forward bend (torso 30-70 deg)                                    x3
  squat or half squat with an arm held out (front, side, any direction)     x3
  pointing: a straight arm raised away from the body                        x3, across the body x7.5
  jogging / running phases: upright, thighs apart front-to-back             x3
Writes side files (the banks and their other weights are not changed):
  real_data/cmu_mocap/bank_posew.npy, <KJT_DATA>\\amass_bank_posew.npy
usage: python prep_pose_focus.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os

import numpy as np
import torch

import prep_leg_weights as L


def categories(kp, up):
    """kp (N, 30, 3) body-model joints, up (N, 3) gravity up in that frame -> dict of (N,) bool"""
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    h = lambda j: (kp[:, j] * up).sum(1)  # height along gravity
    hor = lambda v: v - (v * up).sum(1, keepdims=True) * up
    pel = kp[:, [9, 10]].mean(1)
    trunk = kp[:, 29] - pel
    bend = np.degrees(np.arccos(np.clip((trunk * up).sum(1) / np.linalg.norm(trunk, axis=1), -1, 1)))
    leg = (np.linalg.norm(kp[:, 9] - kp[:, 11], axis=1) + np.linalg.norm(kp[:, 11] - kp[:, 13], axis=1))
    ank = np.minimum(h(13), h(14))
    pel_h = (pel * up).sum(1) - ank  # pelvis height above the lower ankle
    wr_low = np.minimum(h(21), h(22)) - ank
    out = {}
    out["toe touch"] = (bend > 70) & (wr_low < 0.45 * leg)
    out["bend 30-70"] = (bend > 30) & (bend <= 70)
    squat = (bend < 65) & (pel_h < 0.75 * leg)
    half = (bend < 65) & (pel_h >= 0.75 * leg) & (pel_h < 0.88 * leg)
    arm_out, point, cross = np.zeros(len(kp), bool), np.zeros(len(kp), bool), np.zeros(len(kp), bool)
    side = kp[:, 9] - kp[:, 10]  # body left
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    for sh, el, wr, sgn in ((5, 7, 22, 1), (6, 8, 21, -1)):
        la = np.linalg.norm(kp[:, sh] - kp[:, el], axis=1) + np.linalg.norm(kp[:, el] - kp[:, wr], axis=1)
        d = kp[:, wr] - kp[:, sh]
        arm_out |= (np.linalg.norm(hor(d), axis=1) > 0.6 * la) & (np.abs(h(wr) - h(sh)) < 0.35)
        a, b = kp[:, sh] - kp[:, el], kp[:, wr] - kp[:, el]
        elbow = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1)))
        p = (elbow > 150) & (np.linalg.norm(d, axis=1) > 0.85 * la) & ((h(wr) - (pel * up).sum(1)) > 0.15)
        point |= p
        cross |= p & (sgn * ((kp[:, wr] - pel) * side).sum(1) < -0.10)  # wrist on the other side of the body
    out["squat + arm out"] = (squat | half) & arm_out
    out["squat"] = squat | half
    out["pointing"] = point
    out["pointing across body"] = cross
    fwd = np.cross(side, up)  # body forward (horizontal)
    th = lambda hp, kn: np.degrees(np.arctan2(((kp[:, kn] - kp[:, hp]) * fwd).sum(1), -((kp[:, kn] - kp[:, hp]) * up).sum(1)))
    tl, tr = th(9, 11), th(10, 12)
    out["jog phases"] = (bend < 30) & (pel_h > 0.8 * leg) & (np.abs(tl - tr) > 25) & (np.maximum(tl, tr) < 100)
    return out


BOOST = {"toe touch": 8, "bend 30-70": 3, "squat": 1.0, "squat + arm out": 3, "pointing": 3, "pointing across body": 2.5,
         "jog phases": 3}  # multiplied where they overlap: across-body pointing = 7.5


def focus(w, cats, name):
    m = np.ones(len(w))
    for k, b in BOOST.items():
        m *= np.where(cats[k], b, 1.0)
    wn = w * m
    wn /= wn.sum()
    w = w / w.sum()
    print(f"{name}: {len(w)} poses | share of draws, leg-focused -> pose-focused:")
    for k in BOOST:
        print(f"  {k:22s} {cats[k].mean():6.1%} of poses: {w[cats[k]].sum():6.1%} -> {wn[cats[k]].sum():6.1%}")
    return wn


def main():
    from scipy.spatial.transform import Rotation
    body_kp, = L._from_mocap_prep("body_kp")
    if os.path.exists(L.CMU_BANK):
        b = np.load(L.CMU_BANK)
        kp = body_kp(b["pose"], b["shape"])
        up = Rotation.from_rotvec(b["pose"][:, 3:6]).inv().apply([0, 1, 0])
        w = np.load(L.CMU_BANK.replace("bank.npz", "bank_legw.npy"))
        np.save(L.CMU_BANK.replace("bank.npz", "bank_posew.npy"), focus(w, categories(kp, up), "CMU"))
    if os.path.exists(L.AMASS_BANK):
        from sx_people import SX_TO_OURS
        import smplx
        from prep_amass_bank import MODELS
        z = np.load(L.AMASS_BANK, allow_pickle=True)
        m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False,
                         flat_hand_mean=True).to("cuda")
        out = []
        with torch.no_grad():
            for i in range(0, len(z["pose"]), 4096):
                p = torch.tensor(z["pose"][i:i + 4096], device="cuda")
                k = len(p)
                zz = lambda c: torch.zeros(k, c, device="cuda")
                o = m(global_orient=zz(3), body_pose=p[:, 3:66], betas=torch.tensor(z["shape"][i:i + 4096], device="cuda"),
                      left_hand_pose=zz(45), right_hand_pose=zz(45), jaw_pose=zz(3), leye_pose=zz(3), reye_pose=zz(3),
                      expression=zz(10))
                out.append(o.joints[:, SX_TO_OURS].cpu().numpy())
        kp = np.concatenate(out)
        up = Rotation.from_rotvec(z["pose"][:, :3]).inv().apply([0, 1, 0])
        w = np.load(L.AMASS_BANK.replace(".npz", "_legw.npy"))
        np.save(L.AMASS_BANK.replace(".npz", "_posew.npy"), focus(w, categories(kp, up), "AMASS"))


if __name__ == "__main__":
    main()
