"""Sensor model check: real Azure Kinect (HA4M) vs simulator v2 (current training) vs v3 (SIM_V3), same measurements.

Sim: N fixed scenes from the validation simulator, each rendered T times with fresh sensor noise (people and camera
still), so frame-to-frame statistics are measurable like on the real fixed camera.
Measured: per-pixel depth noise (frame-to-frame std of static pixels after removing each frame's overall offset; and
the deviation from a 5x5 median on surfaces, which also catches spatial smoothness), share of pixels dropping out per
frame on surfaces that are normally measured, missing pixels inside the lit area, missing / noise on people,
"speckle" (isolated missing pixels: a dropout whose 8 neighbours are all valid, as a share of all dropouts).
-> table, previews/sim_v3_check.txt, previews/sim_v3_check.jpg (same scene: v2 | v3, real frame below)

usage: python sim_v3_check.py [scenes=6] [frames=12]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

import cv2
import numpy as np
import torch

import depth_sim
from depth_sim import DepthSim
from model_depth import H, W
import real_ha4m
from sim_vs_real import person_mask

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resid_std(D, mask):
    """std (mm) of depth minus its 5x5 median on interior surface pixels (|r| < 30 mm: no edges)."""
    Dm = cv2.medianBlur((D * 1000).astype(np.float32), 5)
    ok = mask & (D > 0) & (cv2.erode((D > 0).astype(np.uint8), np.ones((5, 5))) > 0)
    r = (D * 1000 - Dm)[ok]
    r = r[np.abs(r) < 30]
    return float(r.std()) if len(r) > 200 else np.nan


def speckle(D, lit):
    z = (D == 0) & lit
    nb = cv2.filter2D((D > 0).astype(np.float32), -1, np.ones((3, 3), np.float32)) - (D > 0)
    return float((z & (nb >= 7.5)).sum() / max(z.sum(), 1) * 100)


def stack_stats(S, people_masks):
    """S (T, H, W) metres. people_masks: list over frames of (body, sil) for each person -> dict of metrics."""
    valid = S > 0
    vfrac = valid.mean(0)
    lit = vfrac > 0.05
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(valid, S, np.nan), 0)
    static = vfrac > 0.9
    pm = np.zeros((H, W), bool)
    for fr in people_masks:
        for body, sil in fr:
            pm |= cv2.dilate(sil.astype(np.uint8), np.ones((9, 9))) > 0
    static &= ~pm
    dev = np.where(valid & static[None], S - med[None], np.nan)
    with np.errstate(all="ignore"):
        off = np.nanmedian(dev.reshape(len(S), -1), 1)  # each frame's overall offset (systematic error, sim only)
        tsd = np.nanstd(dev - off[:, None, None], 0)
    surf = (vfrac > 0.3) & lit & ~pm
    out = dict(
        temporal_noise_mm=float(np.nanmedian(tsd[static & (med > 1.5) & (med < 4.5)]) * 1000),
        surface_resid_mm=float(np.nanmean([resid_std(S[t], lit & ~pm) for t in range(len(S))])),
        drop_per_frame_pct=float((1 - vfrac[surf]).mean() * 100),
        missing_in_lit_pct=float((~valid[:, lit]).mean() * 100),
        speckle_pct=float(np.nanmean([speckle(S[t], lit) for t in range(len(S))])),
    )
    bm, br, bw = [], [], []
    for t, fr in enumerate(people_masks):
        for body, sil in fr:
            bm.append((S[t][sil] == 0).mean() * 100)
            bw.append(sil.sum())
            br.append(resid_std(S[t], cv2.erode(body.astype(np.uint8), np.ones((5, 5))) > 0))
    out["body_missing_pct"] = float(np.average(bm, weights=bw)) if bm else np.nan
    out["body_resid_mm"] = float(np.nanmean(br)) if br else np.nan
    return out


def real_stats(max_seq=7, per_seq=40):
    rs = real_ha4m.RealSet(os.path.join(HERE, "..", "real_data", "ha4m"), "cpu")
    seqs = {}
    for i, it in enumerate(rs.items):
        seqs.setdefault(it[4], []).append(i)
    res, ex = [], None
    for seq, idx in list(seqs.items())[:max_seq]:
        S, pms = [], []
        for i in idx[::2][:per_seq]:
            D, IR, sk = rs.load(i)
            S.append(D)
            fr = []
            if sk is not None:
                body, sil, box, z = person_mask(D, sk[0][real_ha4m.SDK_TO_OURS])
                if body.sum() > 400:
                    fr.append((body, sil))
            pms.append(fr)
        res.append(stack_stats(np.stack(S), pms))
        ex = ex if ex is not None else S[len(S) // 2]
    return {k: float(np.nanmean([r[k] for r in res])) for k in res[0]}, ex


def sim_stats(v3, n_scenes, T):
    depth_sim.SIM_V3 = v3
    sim = DepthSim("val", device="cuda", seed=0)
    res, ex = [], None
    for s in range(n_scenes):
        sim.rng = np.random.default_rng(700 + s)
        sc = DepthSim.sample_scene(sim)
        sim.sample_scene = lambda sc=sc: sc
        S, pms = [], []
        for t in range(T):
            sim.gen.manual_seed(10_000 * s + t)
            sim.ir_rng = np.random.default_rng(t)
            sim.rng = np.random.default_rng(900 + t)
            x, targets = sim.batch(1, bg_p=0.0)[:2]
            D = x[0, 0].float().cpu().numpy() * 6.0
            S.append(D)
            fr = []
            for j in targets[0]["abs3d"].cpu().numpy():
                body, sil, box, z = person_mask(D, j)
                if body.sum() > 400:
                    fr.append((body, sil))
            pms.append(fr)
        del sim.sample_scene
        res.append(stack_stats(np.stack(S), pms))
        if s == 1:
            ex = S[0]
    return {k: float(np.nanmean([r[k] for r in res])) for k in res[0]}, ex


def main():
    torch.set_grad_enabled(False)
    n_sc = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    real, ex_r = real_stats()
    v2, ex2 = sim_stats(0, n_sc, T) if not os.environ.get("SKIP_V2") else ({k: np.nan for k in real}, ex_r)
    v3, ex3 = sim_stats(1, n_sc, T)
    names = dict(temporal_noise_mm="frame-to-frame depth noise, static, 1.5-4.5 m (mm)",
                 surface_resid_mm="depth roughness on surfaces (mm)",
                 drop_per_frame_pct="pixels dropping out per frame (%)",
                 missing_in_lit_pct="missing pixels inside the lit area (%)",
                 speckle_pct="isolated single-pixel holes (% of holes)",
                 body_missing_pct="missing depth on people (%)",
                 body_resid_mm="depth roughness on people (mm)")
    lines = [f"{'':52s}{'REAL':>9s}{'sim v2':>9s}{'sim v3':>9s}"]
    for k, n in names.items():
        lines.append(f"{n:52s}{real[k]:9.1f}{v2[k]:9.1f}{v3[k]:9.1f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(HERE, "previews", "sim_v3_check.txt"), "w").write(txt + "\n")
    col = lambda D: np.where((D > 0)[..., None], cv2.applyColorMap((np.clip((D - 0.5) / 5.5, 0, 1) * 255).astype(np.uint8),
                                                                     cv2.COLORMAP_TURBO), 0).astype(np.uint8)
    top = np.concatenate([col(ex2), col(ex3)], 1)
    bot = np.concatenate([col(ex_r), np.zeros((H, W, 3), np.uint8)], 1)
    img = np.concatenate([top, bot], 0)
    for (x, y), t in (((6, 22), "SIM v2 (current training)"), ((W + 6, 22), "SIM v3 (fixed sensor)"),
                      ((6, H + 22), "REAL Azure Kinect (HA4M)")):
        cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(HERE, "previews", "sim_v3_check.jpg"), cv2.resize(img, (W, H)), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("-> previews/sim_v3_check.txt, previews/sim_v3_check.jpg")


if __name__ == "__main__":
    main()
