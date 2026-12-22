"""Check and correct the Xsens-suit-to-camera alignment of extracted UNIPD takes (<KJT_DATA>\\unipd\\*.npz).

The suit skeleton is turned into a capsule body (torso, limbs, head with typical thicknesses). The person's real depth
points (above the floor, near the suit) should lie on that body's surface. Per take and camera one correction is fitted
over many frames: a shift (x, y, z) and a turn about the vertical axis, minimising a robust point-to-surface distance
(robust, so chairs / tripods near the person do not pull it). Scores: median |distance| (mm) before and after.

-> <KJT_DATA>\\unipd\\_align.json  {file: {before_mm, after_mm, shift_m, yaw_deg, frames}}
usage: python unipd_align.py [glob=*] [frames=12]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import json
import os
import sys

import numpy as np
import torch

DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
# capsules between Xsens segment origins (index pairs) and radii (m)
CAPS = [(0, 1, .13), (1, 2, .13), (2, 3, .13), (3, 4, .13), (4, 5, .06), (5, 6, .06),
        (4, 7, .06), (7, 8, .06), (8, 9, .05), (9, 10, .042), (4, 11, .06), (11, 12, .06), (12, 13, .05), (13, 14, .042),
        (0, 15, .09), (15, 16, .075), (16, 17, .05), (17, 18, .04), (0, 19, .09), (19, 20, .075), (20, 21, .05), (21, 22, .04)]


def caps_points(S):
    """S (F, 23, 3) world -> segment ends A, B (F, C, 3) incl. a head capsule above the neck->head direction."""
    a = torch.stack([S[:, i] for i, _, _ in CAPS], 1)
    b = torch.stack([S[:, j] for _, j, _ in CAPS], 1)
    hd = S[:, 6] - S[:, 5]
    hd = hd / hd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    a = torch.cat([a, S[:, 6:7]], 1)
    b = torch.cat([b, (S[:, 6] + 0.17 * hd)[:, None]], 1)
    r = torch.tensor([c[2] for c in CAPS] + [0.10])
    return a, b, r


def surf_dist(P, a, b, r):
    """P (F, N, 3) points, capsules a, b (F, C, 3), r (C,) -> signed distance to the nearest capsule surface (F, N)."""
    ab = b - a
    t = ((P[:, :, None] - a[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(-1)[:, None].clamp(min=1e-9)
    q = a[:, None] + t.clamp(0, 1)[..., None] * ab[:, None]
    return ((P[:, :, None] - q).norm(dim=-1) - r).min(-1).values


def person_points(z, idx, n=2500, seed=0):
    """depth pixels -> world points above the floor within 1.6 m (horizontally) of the suit pelvis"""
    g = np.random.default_rng(seed)
    K, T = z["K"], z["T_world_cam"]
    out = []
    for i in idx:
        D = z["depth"][i].astype(np.float32) / 1000
        v, u = np.nonzero((D > 0.3) & (D < 6.5))
        d = D[v, u]
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1)
        pw = pc @ T[:3, :3].T + T[:3, 3]
        pel = z["suit"][i, 0, 0]
        keep = (pw[:, 2] > 0.04) & (np.linalg.norm(pw[:, :2] - pel[:2], axis=1) < 1.6) & (pw[:, 2] < 2.3)
        pw = pw[keep]
        if len(pw) < 200:
            return None
        out.append(pw[g.choice(len(pw), n, replace=len(pw) < n)])
    return np.stack(out)


def fit(S, P, iters=150):
    """S (F, 23, 3) suit world, P (F, N, 3) person points -> (shift, yaw, before, after) with robust trimmed loss."""
    S = torch.tensor(S, dtype=torch.float32)
    P = torch.tensor(P, dtype=torch.float32)
    piv = S[:, 0].mean(0)

    def apply(t, yaw):
        c, s = torch.cos(yaw), torch.sin(yaw)
        R = torch.stack([torch.stack([c, -s, torch.zeros(())]), torch.stack([s, c, torch.zeros(())]),
                         torch.tensor([0., 0., 1.])])
        return (S - piv) @ R.T + piv + t

    def score(t, yaw):
        a, b, r = caps_points(apply(t, yaw))
        d = surf_dist(P, a, b, r).abs()
        k = int(d.shape[1] * 0.7)  # the closest 70% of points: the person, not furniture near them
        return d.sort(1).values[:, :k].mean(), d.median()

    with torch.no_grad():
        before = float(score(torch.zeros(3), torch.zeros(()))[1])
        best = (1e9, torch.zeros(3))
        for dx in np.arange(-0.6, 0.61, 0.15):  # coarse search over horizontal shifts first (avoids local minima)
            for dy in np.arange(-0.6, 0.61, 0.15):
                t = torch.tensor([dx, dy, 0.0], dtype=torch.float32)
                l = float(score(t, torch.zeros(()))[0])
                if l < best[0]:
                    best = (l, t)
    t = best[1].clone().requires_grad_(True)
    yaw = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([t, yaw], lr=0.01)
    for _ in range(iters):
        opt.zero_grad()
        l = score(t, yaw)[0]
        l.backward()
        opt.step()
    with torch.no_grad():
        after = float(score(t, yaw)[1])
    return t.detach().numpy(), float(np.degrees(yaw.item())), before, after


def main(pat, nf):
    torch.set_num_threads(4)
    out_path = os.path.join(DIR, "_align.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    files = sorted(glob.glob(os.path.join(DIR, f"{pat}.npz")))
    for k, f in enumerate(files):
        name = os.path.basename(f)
        if name in res:
            continue
        z = np.load(f)
        ok = np.flatnonzero(np.isfinite(z["suit"][:, 0]).all((1, 2)))
        if len(ok) < 4:
            continue
        idx = ok[np.linspace(0, len(ok) - 1, min(nf, len(ok))).astype(int)]
        P = person_points(z, idx)
        if P is None:
            res[name] = dict(error="too few points")
            continue
        t, yaw, b, a = fit(z["suit"][idx, 0], P)
        res[name] = dict(before_mm=round(b * 1000, 1), after_mm=round(a * 1000, 1), shift_m=[round(float(v), 3) for v in t],
                         yaw_deg=round(yaw, 1), frames=int(len(idx)))
        if k % 25 == 0:
            json.dump(res, open(out_path, "w"), indent=0)
            print(f"{k}/{len(files)} {name}: {res[name]}", flush=True)
    json.dump(res, open(out_path, "w"), indent=0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "*", int(sys.argv[2]) if len(sys.argv) > 2 else 12)
