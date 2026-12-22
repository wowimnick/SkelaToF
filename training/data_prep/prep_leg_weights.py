"""Leg-coverage sampling weights for the simulator's motion-capture pose banks (LEG_FOCUS=1 in depth_sim / sx_people).

The banks' own weights group poses by all four limbs, so a rare arm pose counts as much as a rare leg pose. Here only
the legs matter: every pose is described by its leg layout in the body frame (thigh, shin and foot directions of both
legs, plus which way gravity points, so lying / tilted bodies differ from upright ones), the layouts are grouped
(k-means), and rare groups are drawn much more often (weight ~ 1 / size^0.75, up to 10x the average). High knees
(a knee at or above about hip height) get another 2x.

Writes side files next to the banks (the banks themselves are not changed):
  real_data/cmu_mocap/bank_legw.npy          (CMU fitted to MHR, used with MOCAP_P)
  <KJT_DATA>\\amass_bank_legw.npy          (AMASS SMPL-X, used with SX_P)
usage: python prep_leg_weights.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import ast
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMU_BANK = os.path.join(HERE, "..", "real_data", "cmu_mocap", "bank.npz")
AMASS_BANK = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_bank.npz")
GROUPS = 600
POWER = 0.75
CAP = 10.0
HIGH_KNEE = 2.0


def _from_mocap_prep(*names):
    """functions from prep_mocap_bank.py without running that script"""
    src = open(os.path.join(HERE, "prep_mocap_bank.py"), encoding="utf-8").read()
    mod = ast.Module(body=[n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names],
                     type_ignores=[])
    ns = dict(np=np, torch=torch)
    exec(compile(mod, "prep_mocap_bank", "exec"), ns)
    return [ns[n] for n in names]


def leg_features(kp, up):
    """kp (N, 30, 3) body-model joints (y up when upright), up (N, 3) gravity-up in that frame -> (N, 21), high-knee"""
    pel = kp[:, [9, 10]].mean(1)
    x = kp[:, 9] - kp[:, 10]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = kp[:, 29] - pel
    y -= (y * x).sum(1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    z = np.cross(x, y)
    R = np.stack([x, y, z], 1)  # rows: body axes
    F = []
    for a, b in ((9, 11), (10, 12), (11, 13), (12, 14), (13, 15), (14, 18)):
        v = kp[:, b] - kp[:, a]
        v /= np.linalg.norm(v, axis=1, keepdims=True).clip(1e-6)
        F.append(np.einsum("nij,nj->ni", R, v))
    F.append(0.5 * np.einsum("nij,nj->ni", R, up))
    # high knee: knee at least as high as ~15 cm below its hip, measured along gravity
    kh = np.stack([((kp[:, k] - kp[:, h]) * up).sum(1) for h, k in ((9, 11), (10, 12))], 1)
    hk = (kh > -0.15).any(1)
    return np.concatenate(F, 1).astype(np.float32), hk


def weights(feat, hk, kmeans):
    lab = kmeans(feat, k=min(GROUPS, len(feat) // 20))
    size = np.bincount(lab)[lab]
    w = 1 / size ** POWER
    w = np.minimum(w / w.mean(), CAP)
    w = w * np.where(hk, HIGH_KNEE, 1.0)
    return w / w.sum(), lab


def main():
    from scipy.spatial.transform import Rotation
    body_kp, kmeans = _from_mocap_prep("body_kp", "kmeans")
    # CMU fitted to MHR: pose[3:6] = tilt against gravity (y up), joints computed with the tilt removed (body frame)
    if os.path.exists(CMU_BANK):
        b = np.load(CMU_BANK)
        kp = body_kp(b["pose"], b["shape"])
        up = Rotation.from_rotvec(b["pose"][:, 3:6]).inv().apply([0, 1, 0])
        f, hk = leg_features(kp, up)
        w, lab = weights(f, hk, kmeans)
        np.save(os.path.join(os.path.dirname(CMU_BANK), "bank_legw.npy"), w)
        report("CMU", b["weight"], w, f, hk, lab)
    # AMASS SMPL-X: pose[:3] = tilt (y up)
    if os.path.exists(AMASS_BANK):
        from sx_people import SX_TO_OURS
        import smplx
        from prep_amass_bank import MODELS
        z = np.load(AMASS_BANK, allow_pickle=True)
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
        f, hk = leg_features(kp, up)
        w, lab = weights(f, hk, kmeans)
        np.save(AMASS_BANK.replace(".npz", "_legw.npy"), w)
        report("AMASS", z["weight"], w, f, hk, lab)


def report(name, w_old, w_new, f, hk, lab):
    w_old = w_old / w_old.sum()
    knee = np.degrees(np.arccos(np.clip(-f[:, 1], -1, 1)))  # left thigh vs body-down (0 = hanging straight)
    bent = knee > 45
    print(f"{name}: {len(w_new)} poses, {lab.max() + 1} leg-layout groups | share of draws, old -> leg-focused: "
          f"high knees {w_old[hk].sum():.1%} -> {w_new[hk].sum():.1%}, thigh raised > 45 deg "
          f"{w_old[bent].sum():.1%} -> {w_new[bent].sum():.1%}; draws covering the 100 rarest leg groups "
          f"{w_old[np.isin(lab, np.argsort(np.bincount(lab))[:100])].sum():.1%} -> "
          f"{w_new[np.isin(lab, np.argsort(np.bincount(lab))[:100])].sum():.1%}", flush=True)


if __name__ == "__main__":
    main()
