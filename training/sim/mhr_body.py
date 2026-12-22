"""MHR body model on its own: (pose 204, shape 45) -> mesh vertices and the 70 keypoints.

Buffers (faces, keypoint mapping) come from model.ckpt once and are cached in mhr_buffers.pt.
Units: metres, same frame as the stored kp3d labels.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(HERE, "..")
MHR_PATH = os.path.join(ROOT, "checkpoints", "sam-3d-body-dinov3", "assets", "mhr_model.pt")
CACHE = os.path.join(HERE, "mhr_buffers.pt")


def _buffers():
    if not os.path.exists(CACHE):
        sd = torch.load(os.path.join(ROOT, "model.ckpt"), map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        torch.save({k: sd["head_pose." + k] for k in ("faces", "keypoint_mapping")}, CACHE)
    return torch.load(CACHE)


class MHRBody:
    CHUNK = 32

    def __init__(self, device="cuda"):
        self.dev = device
        self.mhr = torch.jit.load(MHR_PATH, map_location=device).eval()
        b = _buffers()
        self.faces = b["faces"].to(device)
        self.kmap = b["keypoint_mapping"].to(device).float()

    @torch.no_grad()
    def __call__(self, pose, shape):
        """pose (B, 204), shape (B, 45). Returns verts (B, V, 3), kp70 (B, 70, 3), joints (B, 127, 3), metres."""
        pose = torch.as_tensor(pose, device=self.dev).float().reshape(-1, 204)
        shape = torch.as_tensor(shape, device=self.dev).float().reshape(-1, 45)
        # TorchScript re-specialises on every new batch size (slow), so always run fixed-size chunks.
        n, C = len(pose), self.CHUNK
        pad = (-n) % C
        pose = torch.cat([pose, pose.new_zeros(pad, 204)])
        shape = torch.cat([shape, shape.new_zeros(pad, 45)])
        expr = torch.zeros(C, 72, device=self.dev)
        vs, ss = [], []
        for i in range(0, len(pose), C):
            v, s = self.mhr(shape[i:i + C], pose[i:i + C], expr)
            vs.append(v)
            ss.append(s)
        verts, joints = torch.cat(vs)[:n] / 100, torch.cat(ss)[:n, :, :3] / 100
        kp = torch.einsum("kn,bnc->bkc", self.kmap, torch.cat([verts, joints], 1))
        return verts, kp[:, :70], joints
