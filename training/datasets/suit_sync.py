"""Is the suit-vs-camera misfit a timing problem? For a take with the full 60 Hz suit file, fit position + turn at a
range of time offsets and report a TWO-SIDED fit: person points -> suit body surface AND visible suit body surface ->
person points (catches a limb floating in empty space). Also silhouette overlap (IoU)."""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys

import cv2
import numpy as np
import torch

import unipd_io as U
from unipd_align import CAPS, caps_points

DATA = _os.path.join(_bootstrap.ROOT, "..", "real_data", "unipd_bpe")


def suit_at(X, t):
    """linear interpolation of the 60 Hz suit at times t"""
    i = np.clip(np.searchsorted(X["t"], t), 1, len(X["t"]) - 1)
    w = ((t - X["t"][i - 1]) / (X["t"][i] - X["t"][i - 1]))[:, None, None]
    return X["pos"][i - 1] * (1 - w) + X["pos"][i] * w


def surface_samples(a, b, r, cam, n_along=8, n_around=10):
    """points on capsule surfaces (F, M, 3) and whether each faces the camera (F, M)"""
    F, C, _ = a.shape
    s = torch.linspace(0, 1, n_along)
    ax = b - a
    u = ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    tmp = torch.tensor([0., 0., 1.]).expand_as(u)
    v1 = torch.cross(u, tmp, dim=-1)
    bad = v1.norm(dim=-1, keepdim=True) < 1e-3
    v1 = torch.where(bad, torch.cross(u, torch.tensor([1., 0., 0.]).expand_as(u), dim=-1), v1)
    v1 = v1 / v1.norm(dim=-1, keepdim=True)
    v2 = torch.cross(u, v1, dim=-1)
    ang = torch.linspace(0, 2 * np.pi, n_around + 1)[:-1]
    nrm = torch.cos(ang)[None, None, :, None] * v1[:, :, None] + torch.sin(ang)[None, None, :, None] * v2[:, :, None]
    ctr = a[:, :, None] + s[None, None, :, None] * ax[:, :, None]  # F, C, A, 3
    P = ctr[:, :, :, None] + r[None, :, None, None, None] * nrm[:, :, None]  # F, C, A, R, 3
    N = nrm[:, :, None].expand_as(P)
    P, N = P.reshape(F, -1, 3), N.reshape(F, -1, 3)
    facing = ((cam[None, None] - P) * N).sum(-1) > 0
    return P, facing


def two_sided(S, Pts, cam):
    a, b, r = caps_points(S)
    from unipd_align import surf_dist
    d1 = surf_dist(Pts, a, b, r).abs()
    k = int(d1.shape[1] * 0.7)
    d1 = d1.sort(1).values[:, :k]
    Q, fac = surface_samples(a, b, r, cam)
    d2 = torch.cdist(Q, Pts).min(-1).values
    d2 = torch.where(fac, d2, torch.zeros_like(d2))
    return d1.mean() + d2.sum() / fac.sum().clamp(min=1), d1.mean(), d2.sum() / fac.sum().clamp(min=1)


def main(take, cam="k01"):
    sb = take.split("_")[0]
    B = U.read_bag(f"{DATA}/{sb}/{cam}/{take}.bag", cam=cam, every=15)
    X = U.read_mvnx(f"{DATA}/{sb}/xsens/{take}.mvnx")
    K, T = B["K"], B["T_world_cam"]
    camw = torch.tensor(T[:3, 3], dtype=torch.float32)
    bg = None
    g = np.random.default_rng(0)
    pts = []
    S0 = suit_at(X, B["t"])
    for i, D in enumerate(B["depth"]):
        D = D.astype(np.float32) / 1000
        v, u = np.nonzero((D > 0.3) & (D < 6.5))
        d = D[v, u]
        pw = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], 1) @ T[:3, :3].T + T[:3, 3]
        keep = (pw[:, 2] > 0.05) & (np.linalg.norm(pw[:, :2] - S0[i, 0, :2], axis=1) < 1.6) & (pw[:, 2] < 2.3)
        pw = pw[keep]
        pts.append(pw[g.choice(len(pw), 700, replace=len(pw) < 700)])
    P = torch.tensor(np.stack(pts), dtype=torch.float32)
    rows = []
    for dt in np.arange(-0.264, 0.265, 0.066):
        S = torch.tensor(suit_at(X, B["t"] + dt), dtype=torch.float32)
        piv = S[:, 0].mean(0)
        t = torch.zeros(3, requires_grad=True)
        yaw = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([t, yaw], lr=0.01)

        def moved():
            c, s = torch.cos(yaw), torch.sin(yaw)
            Rm = torch.stack([torch.stack([c, -s, torch.zeros(())]), torch.stack([s, c, torch.zeros(())]), torch.tensor([0., 0., 1.])])
            return (S - piv) @ Rm.T + piv + t
        for _ in range(60):
            opt.zero_grad()
            l = two_sided(moved(), P, camw)[0]
            l.backward()
            opt.step()
        with torch.no_grad():
            tot, d1, d2 = two_sided(moved(), P, camw)
        print(f"  {take} {dt * 1000:+.0f} ms: {float(tot) * 1000:.0f} mm", flush=True)
        rows.append((dt, float(tot) * 1000, float(d1) * 1000, float(d2) * 1000, t.detach().numpy().round(2), float(np.degrees(yaw.item()))))
    best = min(rows, key=lambda r: r[1])
    zero = min(rows, key=lambda r: abs(r[0]))
    print(f"{take}: at 0 ms fit {zero[1]:.0f} mm (points->body {zero[2]:.0f}, body->points {zero[3]:.0f}) | best at {best[0] * 1000:+.0f} ms: "
          f"{best[1]:.0f} mm ({best[2]:.0f} / {best[3]:.0f}), shift {best[4]}, turn {best[5]:.1f}")
    print("   offset ms: " + " ".join(f"{r[0] * 1000:+.0f}:{r[1]:.0f}" for r in rows[::2]))


if __name__ == "__main__":
    torch.set_num_threads(4)
    for tk in sys.argv[1:]:
        main(tk)
