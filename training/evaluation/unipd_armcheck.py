r"""Per-arm check of the UNIPD suit labels against the depth image (the Xsens suit's arms can drift: a forearm that
droops or ends short of the real wrist, while the whole-body fit still passes).

For each frame the depth points near the person are explained by the suit body as capsules (torso, head, upper arms,
forearms, hands = a 0.18 m stub past the wrist, thighs, shins); every point goes to the capsule it is closest to.
An arm FAILS when either
  unexplained:  depth points assigned to that arm lie > 7 cm outside its capsules over an area > 60 cm^2 (real arm or
                hand where the suit has none: short / drooping / wrongly angled forearm), or
  missing:      > 40% of the points sampled along the suit's forearm + hand have no depth surface within 8 cm and are not
                hidden behind something nearer (suit arm in empty space).
Floor points (below the lower ankle) and points > 0.22 m from the arm are not counted.

-> <UNIPD_TRAIN_DIR>/armok.npy (N, 2) bool, [left, right], same order as UnipdSet; real_unipd masks elbow + wrist of a
   failing arm when ARM_CHECK=1 (the frame's other joints are kept).
usage: python unipd_armcheck.py [dir]   (also: test <file.pt> for the test set)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import sys

import numpy as np
import torch

from model_depth import CX, CY, FX, FY, H, W

# capsules: (joint a, joint b, radius, extend b past a->b by m, owner) owner 0 = body, 1 = left arm, 2 = right arm
CAPS = [((9, 10), 29, 0.15, 0, 0), (29, 0, 0.11, 0, 0), (5, 6, 0.09, 0, 0), (9, 10, 0.10, 0, 0),
        (5, 7, 0.06, 0, 1), (7, 22, 0.05, 0, 1), (22, 22, 0.06, 0.18, 1),
        (6, 8, 0.06, 0, 2), (8, 21, 0.05, 0, 2), (21, 21, 0.06, 0.18, 2),
        (9, 11, 0.09, 0, 0), (11, 13, 0.07, 0, 0), (10, 12, 0.09, 0, 0), (12, 14, 0.07, 0, 0)]
UNEXPL_M, UNEXPL_AREA, MISS_M, MISS_FRAC, REGION = 0.07, 0.006, 0.10, 0.4, 0.22
ST = 2


def _seg(P, a, b):
    """P (B, n, 3), a / b (B, 3) -> distance (B, n)"""
    ab = b - a
    t = (((P - a[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-9)[:, None]).clamp(0, 1)
    return (P - (a[:, None] + t[..., None] * ab[:, None])).norm(dim=-1)


def check(D, K):
    """D (B, H, W) metres on the model grid, K (B, 30, 3) suit joints (camera) -> ok (B, 2) bool, stats dict"""
    dev = D.device
    vv, uu = torch.meshgrid(torch.arange(0, H, ST, device=dev).float(), torch.arange(0, W, ST, device=dev).float(), indexing="ij")
    rx, ry = ((uu - CX) / FX).flatten(), ((vv - CY) / FY).flatten()
    d = D[:, ::ST, ::ST].flatten(1)
    P = torch.stack([rx[None] * d, ry[None] * d, d], -1)
    B = len(D)
    up = K[:, 29] - K[:, [9, 10]].mean(1)
    up = up / up.norm(dim=-1, keepdim=True)
    floor = torch.minimum((K[:, 13] * up).sum(-1), (K[:, 14] * up).sum(-1)) - 0.03
    valid = (d > 0) & ((P * up[:, None]).sum(-1) > floor[:, None])
    dist, owner = [], []
    for a, b, r, ext, o in CAPS:
        A = K[:, list(a)].mean(1) if isinstance(a, tuple) else K[:, a]
        Bj = K[:, b]
        if ext:  # hand: from the wrist along the forearm
            el = K[:, 7] if b == 22 else K[:, 8]
            v = Bj - el
            A, Bj = Bj, Bj + v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6) * ext
        dist.append(_seg(P, A, Bj) - r)
        owner.append(o)
    dist = torch.stack(dist, -1)  # (B, n, caps)
    best, arg = dist.min(-1)
    own = torch.tensor(owner, device=dev)[arg]
    area = (d * ST / FX) ** 2  # m^2 per sampled pixel
    ok = torch.ones(B, 2, dtype=torch.bool, device=dev)
    st = {}
    for s, (el, wr) in enumerate(((7, 22), (8, 21))):
        arm_d = torch.stack([dist[..., i] for i, o in enumerate(owner) if o == s + 1], -1).min(-1).values
        near = valid & (own == s + 1) & (arm_d < REGION)
        un = (near & (best > UNEXPL_M)).float() * area
        un_area = un.sum(1)
        # missing: samples along forearm + hand stub
        e, w = K[:, el], K[:, wr]
        v = (w - e) / (w - e).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        a_ = torch.linspace(0.15, 1.0, 6, device=dev)
        S = torch.cat([e[:, None] + (w - e)[:, None] * a_[None, :, None], w[:, None] + v[:, None] * torch.tensor([0.06, 0.12], device=dev)[None, :, None]], 1)
        u = (S[..., 0] / S[..., 2] * FX + CX).round().long().clamp(0, W - 1)
        q = (S[..., 1] / S[..., 2] * FY + CY).round().long().clamp(0, H - 1)
        bi = torch.arange(B, device=dev)[:, None]
        hit, front = torch.zeros(S.shape[:2], dtype=torch.bool, device=dev), torch.zeros(S.shape[:2], dtype=torch.bool, device=dev)
        for du in (-6, -3, 0, 3, 6):
            for dv in (-6, -3, 0, 3, 6):
                z = D[bi, (q + dv).clamp(0, H - 1), (u + du).clamp(0, W - 1)]
                hit |= (z > 0) & ((z - S[..., 2]).abs() < MISS_M)
                front |= (z > 0) & (z < S[..., 2] - 0.10)
        miss = (~hit & ~front).float().mean(1)
        ok[:, s] = (un_area <= UNEXPL_AREA) & (miss <= MISS_FRAC)
        st[f"unexpl_{s}"], st[f"miss_{s}"] = un_area, miss
    return ok, st


def run_train(out_dir):
    G, MM = [], []
    for mf in sorted(glob.glob(os.path.join(out_dir, "meta_*.npz"))):
        z = np.load(mf)
        n = int(z["n"])
        if not n:
            continue
        G.append(z["g30"][:n])
        MM.append(np.memmap(mf.replace("meta_", "depth_").replace(".npz", ".u16"), np.uint16, "r", shape=(n, H, W)))
    kp = np.concatenate(G)
    ok = np.zeros((len(kp), 2), bool)
    un = np.zeros((len(kp), 2), np.float32)
    mi = np.zeros((len(kp), 2), np.float32)
    off = 0
    with torch.no_grad():
        for mm in MM:
            for s in range(0, len(mm), 48):
                D = torch.from_numpy(np.asarray(mm[s:s + 48]).astype(np.float32) / 1000).cuda()
                K = torch.from_numpy(kp[off + s:off + s + len(D)]).cuda()
                o, st = check(D, K)
                sl = slice(off + s, off + s + len(D))
                ok[sl] = o.cpu().numpy()
                un[sl] = torch.stack([st["unexpl_0"], st["unexpl_1"]], 1).cpu().numpy()
                mi[sl] = torch.stack([st["miss_0"], st["miss_1"]], 1).cpu().numpy()
            off += len(mm)
            print(f"{off}/{len(kp)} frames, arms failing so far {1 - ok[:off].mean():.1%}", flush=True)
    np.save(os.path.join(out_dir, "armok.npy"), ok)
    np.savez(os.path.join(out_dir, "armcheck_stats.npz"), unexpl=un, miss=mi)
    print(f"arms failing: left {1 - ok[:, 0].mean():.1%}, right {1 - ok[:, 1].mean():.1%}; frames with a failing arm "
          f"{(~ok).any(1).mean():.1%} -> {os.path.join(out_dir, 'armok.npy')}")


if __name__ == "__main__":
    run_train(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("UNIPD_TRAIN_DIR", (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_train_v2")))
