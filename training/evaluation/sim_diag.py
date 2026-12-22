"""Same diagnostics as unipd_diag.py on SIMULATED frames shaped like the real test: one person, 2.8-4.2 m, depth +
background, IR blanked (as on the real data). Exact labels, so this is the model's in-simulator accuracy under the
same scoring. -> videos/sim_diag_s<step>.npz (readable by unipd_analyze.py; no Azure)

usage: python sim_diag.py <checkpoint> [frames=400] [ir=0]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

import numpy as np
import torch

import viewer_export as ve
from depth_sim import DepthSim
from unipd_eval import OURS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(ck, n, ir):
    torch.set_grad_enabled(False)
    m, step = ve.load(ck)
    m = m.cuda().half().eval()
    sim = DepthSim("val", device="cuda", seed=0)
    pitch_deg = os.environ.get("PITCH")  # e.g. 33: camera 1.93 m up, looking down this many degrees (the real k01)
    if pitch_deg:
        import math
        from depth_sim import rot_x
        orig = DepthSim.sample_scene

        def fixed_view(self_=sim):
            sc = orig(sim)
            if sc is not None:
                sc["cam"] = np.array([0, float(os.environ.get("CAM_H", 1.93)), 0], np.float32)
                sc["Rwc"] = (rot_x(math.radians(float(pitch_deg))) @ np.diag([1, -1, 1])).astype(np.float32)
            return sc
        sim.sample_scene = fixed_view
    keys = ["take", "frame", "fused", "reg", "vis", "w", "uv", "G", "zs_true", "az", "found", "az_found"]
    C = {k: [] for k in keys}
    i = 0
    while len(C["G"]) < n:
        i += 1
        sim.rng = np.random.default_rng(50_000 + i)
        sim.n_people = 1
        x, tg = sim.batch(1, bg_p=1.0)[:2]  # (sample_scene may be the fixed-view wrapper above)
        sim.n_people = None
        t = tg[0]
        if len(t["root"]) != 1 or not (2.8 < float(t["root"][0, 2]) < 4.2) or bool(t["ign"][0]):
            continue
        k2 = t["kp2d"][0, :, :2].cpu().numpy()
        if not ((k2 > 0.02) & (k2 < 0.98)).all():  # whole person in view (as in the real takes)
            continue
        if not ir:
            x[:, 2] = 0
        G30 = t["abs3d"][0].cpu().numpy()
        G = G30[OURS]
        D = x[0, 0].float().cpu().numpy() * 6.0
        from model_depth import CX, CY, FX, FY, H, W
        u = np.clip((G[:, 0] / G[:, 2] * FX + CX).round().astype(int), 2, W - 3)
        v = np.clip((G[:, 1] / G[:, 2] * FY + CY).round().astype(int), 2, H - 3)
        zs = []
        for uu, vv in zip(u, v):
            w_ = D[vv - 2:vv + 3, uu - 2:uu + 3]
            w_ = w_[w_ > 0]
            zs.append(np.median(w_) if len(w_) else 0.0)
        o = m(x.cuda().half())
        sc = o["score"][0].float().sigmoid()
        keep = torch.nonzero(sc > 0.5).flatten()
        found = False
        F, Rg = np.full((30, 3), np.nan), np.full((30, 3), np.nan)
        V, Wt, UV = np.full(30, np.nan), np.full(30, np.nan), np.full((30, 2), np.nan)
        if len(keep):
            A = o["abs3d"][0, keep].float().cpu().numpy()
            dd = np.linalg.norm(A[:, [9, 10]].mean(1) - G[:2].mean(0), axis=1)
            q = int(np.argmin(dd))
            if dd[q] < 0.6:
                qi = int(keep[q])
                found = True
                F, Rg = o["abs3d"][0, qi].float().cpu().numpy(), o["abs3d_reg"][0, qi].float().cpu().numpy()
                V, Wt = o["vis"][0, qi].float().cpu().numpy(), o["w_sensor"][0, qi].float().cpu().numpy()
                UV = o["kp2d"][0, qi].float().cpu().numpy()
        for kk, val in zip(keys, ["sim_x1", i, F, Rg, V, Wt, UV, G, np.array(zs), np.full((12, 3), np.nan), found, False]):
            C[kk].append(val)
    out = os.path.join(HERE, "videos", f"sim_diag_ir{ir}{'_pitch' + pitch_deg if pitch_deg else ''}_s{step}.npz")
    np.savez(out, **{k: np.array(v) for k, v in C.items()})
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 400, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
