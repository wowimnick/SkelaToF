"""Generated pointing poses for the SMPL-X (AMASS) people: real AMASS bodies (any stance: standing, squatting, bending,
jogging) with one arm re-posed into a straight point, either in a random direction or ACROSS the body (wrist on the
other side of the torso; from behind the camera then sees only the hand past the far side). Mocap has almost none of
the across-body kind (0.1% of AMASS poses).

Writes <KJT_DATA>\\amass_bank_aug.npz = the AMASS bank + N generated rows (clip "generated_point_*"), and its pose-
focus weights <KJT_DATA>\\amass_bank_aug_posew.npy (generated rows get ~12% of draws). The original bank is not
changed. sx_people uses the augmented bank when AMASS_BANK_FILE points to it.
usage: python prep_point_bank.py [N=30000]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

import prep_leg_weights as L
from prep_pose_focus import BOOST, categories, focus

OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_bank_aug.npz")
GEN_SHARE = 0.12
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 16, 17, 18, 19, 20, 21  # SMPL-X joint ids


def jslice(j):
    return slice(3 + (j - 1) * 3, 3 + j * 3)  # pose[:, :3] = tilt / global, then body_pose


def joints(z_pose, z_shape, m):
    from sx_people import SX_TO_OURS
    out = []
    with torch.no_grad():
        for i in range(0, len(z_pose), 4096):
            p = torch.tensor(z_pose[i:i + 4096], device="cuda")
            k = len(p)
            zz = lambda c: torch.zeros(k, c, device="cuda")
            o = m(global_orient=zz(3), body_pose=p[:, 3:66], betas=torch.tensor(z_shape[i:i + 4096], device="cuda"),
                  left_hand_pose=zz(45), right_hand_pose=zz(45), jaw_pose=zz(3), leye_pose=zz(3), reye_pose=zz(3),
                  expression=zz(10))
            out.append(o.joints[:, SX_TO_OURS].cpu().numpy())
    return np.concatenate(out)


def main(n):
    import smplx
    from prep_amass_bank import MODELS
    rng = np.random.default_rng(5)
    z = np.load(L.AMASS_BANK, allow_pickle=True)
    m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False,
                     flat_hand_mean=True).to("cuda")
    src = rng.integers(0, len(z["pose"]), n)
    pose, shape = z["pose"][src].copy(), z["shape"][src].copy()
    left = rng.random(n) < 0.5
    across = rng.random(n) < 0.5
    for i in range(n):
        s = 1.0 if left[i] else -1.0  # rest arm direction: +x (left arm) / -x (right arm); SMPL-X: y up, z forward
        if across[i]:  # towards the other side of the body, in front, from low to above the head
            t = np.array([-s * rng.uniform(0.4, 1.0), rng.uniform(-0.4, 0.7), rng.uniform(0.2, 1.0)])
        else:  # any direction away from the body (front, side, up, a little back)
            t = np.array([s * rng.uniform(-0.2, 1.0), rng.uniform(-0.5, 0.9), rng.uniform(-0.4, 1.0)])
        t /= np.linalg.norm(t)
        r0 = np.array([s, 0.0, 0.0])
        ax = np.cross(r0, t)
        ang = np.arccos(np.clip(r0 @ t, -1, 1))
        R = Rot.from_rotvec(ax / max(np.linalg.norm(ax), 1e-8) * ang) * Rot.from_rotvec(r0 * rng.uniform(-0.6, 0.6))
        sh, el, wr = (L_SH, L_EL, L_WR) if left[i] else (R_SH, R_EL, R_WR)
        pose[i, jslice(sh)] = R.as_rotvec()
        pose[i, jslice(el)] = Rot.from_euler("y", -s * rng.uniform(0, 0.25)).as_rotvec()  # nearly straight elbow
        pose[i, jslice(wr)] = rng.normal(0, 0.15, 3)
    kp = joints(pose, shape, m)
    up = Rot.from_rotvec(pose[:, :3]).inv().apply([0, 1, 0])
    c = categories(kp, up)
    print(f"generated {n}: detected as pointing {c['pointing'].mean():.0%}, across the body "
          f"{c['pointing across body'][across].mean():.0%} of the across-body rows, overlap with squats "
          f"{c['squat'].mean():.0%}, bends {c['bend 30-70'].mean() + c['toe touch'].mean():.0%}", flush=True)
    keep = c["pointing"] | (across & c["pointing across body"])
    pose, shape, src, across = pose[keep], shape[keep], src[keep], across[keep]
    clip = np.array([f"generated_point_{'across' if a else 'any'}_{z['clip'][s_]}"[:87] for a, s_ in zip(across, src)])
    aug = dict(pose=np.concatenate([z["pose"], pose]), shape=np.concatenate([z["shape"], shape]),
               air=np.concatenate([z["air"], z["air"][src]]), clip=np.concatenate([z["clip"], clip]),
               weight=np.concatenate([z["weight"], np.full(len(pose), z["weight"].mean())]))
    np.savez(OUT, **aug)
    # weights: the original bank's pose-focus weights, the generated rows sharing GEN_SHARE of all draws
    w0 = np.load(L.AMASS_BANK.replace(".npz", "_posew.npy"))
    w = np.concatenate([w0 / w0.sum() * (1 - GEN_SHARE), np.full(len(pose), GEN_SHARE / len(pose))])
    np.save(OUT.replace(".npz", "_posew.npy"), w)
    kp_all_c = {k: np.concatenate([np.zeros(len(w0), bool), v[keep]]) for k, v in c.items()}
    print(f"kept {len(pose)} generated rows -> {OUT}; across-body pointing now "
          f"{w[kp_all_c['pointing across body']].sum():.1%} of AMASS draws, any pointing (generated) "
          f"{w[kp_all_c['pointing']].sum():.1%}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30000)
