"""Find the hard poses in the training pose bank, for oversampling in the simulator (depth_sim.HARD_P).

Hard = crouching/squatting (pelvis below half a leg length above the feet), kneeling (a knee near the floor), bending
forward (torso > 45 deg from vertical), chair-height sitting (pelvis 0.5-0.85 leg lengths, knee bent < 120 deg) and
hands above the head. Together ~25% of the bank; the rest is mostly upright standing.

usage: python prep_hard_poses.py [device]       writes data/full/v2/hard_idx_train.npy
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth_sim import BANK_ROOT, BODY, DepthSim

dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
torch.set_grad_enabled(False)
sim = DepthSim("train", device=dev, seed=0)
K = []
for i in range(0, len(sim.pose), 500):
    _, kp, _ = sim.body(sim.pose[i:i + 500], sim.shape[i:i + 500])
    K.append(kp[:, BODY].float().cpu().numpy())
K = np.concatenate(K)
pel = (K[:, 9] + K[:, 10]) / 2
foot = np.minimum(K[:, 13, 1], K[:, 14, 1])
leg = np.linalg.norm(K[:, 9] - K[:, 11], axis=1) + np.linalg.norm(K[:, 11] - K[:, 13], axis=1)
ph = (pel[:, 1] - foot) / leg
tor = K[:, 29] - pel
tilt = np.degrees(np.arccos(np.clip(tor[:, 1] / np.linalg.norm(tor, axis=1), -1, 1)))


def ang(a, b, c):
    u, v = K[:, a] - K[:, b], K[:, c] - K[:, b]
    return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))


knee = np.minimum(ang(9, 11, 13), ang(10, 12, 14))
kneel = np.minimum(K[:, 11, 1], K[:, 12, 1]) - foot < 0.12
cats = dict(crouch=(ph < 0.5) & ~kneel, kneel=kneel, bend=tilt > 45, sit=(ph > 0.5) & (ph <= 0.85) & (knee < 120),
            arms_up=np.maximum(K[:, 21, 1], K[:, 22, 1]) > K[:, 0, 1] + 0.1)
# rarer categories weigh more: an index appears once per category it belongs to, crouch/kneel/bend 4x
idx = np.concatenate([np.repeat(np.nonzero(v)[0], 4 if k in ("crouch", "kneel", "bend") else 1) for k, v in cats.items()])
np.save(os.path.join(BANK_ROOT, "hard_idx_train.npy"), idx.astype(np.int64))
print({k: int(v.sum()) for k, v in cats.items()}, "->", len(idx), "entries in hard_idx_train.npy")
