"""AMASS (SMPL-X neutral, personal / non-commercial use) -> continuous 30 fps sequences of our 30 joints, for training
the temporal network (temporal.py). -> <KJT_DATA>\\amass_seq30.npz

  J (N, 30, 3) float16 metres, y up, floor at y = 0 (3rd percentile of the clip's lowest foot point), all clips
  concatenated; start (C,), length (C,), clip (C,) names
Hands, jaw, eyes flat (not tracked). CMU is included here (sequences, not poses: no duplicate problem).

usage: python prep_amass_seq.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os

import numpy as np
import torch

from prep_amass_bank import MODELS, ROOT
from sx_people import SX_TO_OURS

OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_seq30.npz")
FPS = 30


def main():
    import smplx
    dev = "cuda"
    m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False, flat_hand_mean=True).to(dev)
    files = sorted(f for f in glob.glob(os.path.join(ROOT, "**", "*.npz"), recursive=True)
                   if not f.endswith("shape.npz") and "neutral_stagei" not in f)
    J, start, length, clip = [], [], [], []
    n_all = 0
    for n, f in enumerate(files):
        try:
            z = np.load(f, allow_pickle=True)
            if "poses" not in z.files:
                continue
            fps = float(z["mocap_frame_rate"])
            step = fps / FPS
            T = len(z["poses"])
            idx = np.round(np.arange(0, T - 0.5, step)).astype(int)
            if len(idx) < 60:  # shorter than 2 s
                continue
            poses = torch.tensor(z["poses"][idx], dtype=torch.float32, device=dev)
            trans = torch.tensor(z["trans"][idx], dtype=torch.float32, device=dev)
            betas = torch.tensor(np.asarray(z["betas"], np.float32)[:16], device=dev)[None]
        except Exception:
            continue
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 2048):
                p, k = poses[i:i + 2048], min(2048, len(idx) - i)
                zz = lambda c: torch.zeros(k, c, device=dev)
                o = m(global_orient=p[:, :3], body_pose=p[:, 3:66], betas=betas.expand(k, -1), transl=trans[i:i + 2048],
                      left_hand_pose=zz(45), right_hand_pose=zz(45), jaw_pose=zz(3), leye_pose=zz(3), reye_pose=zz(3),
                      expression=zz(10))
                out.append(o.joints[:, SX_TO_OURS].cpu().numpy())
        j = np.concatenate(out)  # z up
        j = np.stack([j[..., 0], j[..., 2], -j[..., 1]], -1)  # -> y up (x, z horizontal)
        low = j[:, [13, 14, 15, 16, 17, 18, 19, 20], 1].min(1)
        j[..., 1] -= np.percentile(low, 3)
        J.append(j.astype(np.float16))
        start.append(n_all)
        length.append(len(j))
        clip.append(os.path.relpath(f, ROOT).replace("\\", "/"))
        n_all += len(j)
        if n % 500 == 0:
            print(f"{n}/{len(files)} files, {n_all} frames ({n_all / FPS / 3600:.1f} h)", flush=True)
    np.savez(OUT, J=np.concatenate(J), start=np.array(start), length=np.array(length), clip=np.array(clip))
    print(f"{len(clip)} clips, {n_all} frames ({n_all / FPS / 3600:.1f} h) -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
