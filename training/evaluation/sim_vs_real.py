"""How different is the simulated sensor from a real Azure Kinect? Same measurements on both, CPU only.

REAL: HA4M held-out recordings (Azure Kinect NFOV unbinned, raw depth + IR, one person, SDK skeleton gives the person's
      position), undistorted and resampled to the model's pinhole camera exactly as in training (real_ha4m.RealSet).
SIM:  the saved simulated mocap clips (real_data/cmu_mocap/videos/*_raw.npz: noisy depth + raw IR as the simulator
      writes them, true joints).

Measured, per depth range where possible:
  background: random depth noise (frame-to-frame std of static pixels), share of missing pixels, IR brightness
  people: share of missing pixels on the body, IR brightness on the body, depth noise across the body surface
          (deviation from a smoothed surface), "flying pixels" at the body outline (depth between body and background)
-> printed table + previews/sim_vs_real.jpg (side by side, depth and IR on the same colour scales)

usage: python sim_vs_real.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os

import cv2
import numpy as np

from model_depth import FX, FY, CX, CY, H, W
import real_ha4m

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RD = os.path.join(HERE, "..", "real_data")
BINS = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 6.0)]


def project(j):
    z = np.clip(j[:, 2], 0.1, None)
    return np.stack([j[:, 0] / z * FX + CX, j[:, 1] / z * FY + CY], 1)


def person_mask(D, joints):
    """Body pixels: inside the joints' (padded) 2D box and within 0.45 m of the joints' depth range; also the box."""
    uv = project(joints)
    ok = (joints[:, 2] > 0.3)
    uv, zz = uv[ok], joints[ok, 2]
    pad = 0.12 * max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1])) + 6
    x0, x1 = int(max(uv[:, 0].min() - pad, 0)), int(min(uv[:, 0].max() + pad, W))
    y0, y1 = int(max(uv[:, 1].min() - pad, 0)), int(min(uv[:, 1].max() + pad, H))
    box = np.zeros((H, W), bool)
    box[y0:y1, x0:x1] = True
    near = (D > zz.min() - 0.45) & (D < zz.max() + 0.45)
    body = box & near
    # the body's own silhouette (filled), to count missing pixels inside it
    sil = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool) & box
    return body, sil, box, float(np.median(zz))


def flying(D, body, box):
    """Outline pixels whose depth is neither body nor background: >8 cm from both the nearest and the farthest
    valid depth in their 5x5 neighbourhood, where that neighbourhood spans > 30 cm."""
    Dn = np.where(D > 0, D, np.nan)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    P = np.pad(Dn, 2, constant_values=np.nan)
    win = sw(P, (5, 5)).reshape(H, W, 25)
    with np.errstate(all="ignore"):
        lo, hi = np.nanmin(win, 2), np.nanmax(win, 2)
    edge = (hi - lo > 0.3) & box & (D > 0)
    fly = edge & (D - lo > 0.08) & (hi - D > 0.08)
    outline = box & (cv2.dilate(body.astype(np.uint8), np.ones((3, 3))) > 0) & ~(cv2.erode(body.astype(np.uint8), np.ones((3, 3))) > 0)
    return int(fly.sum()), int(outline.sum())


def surface_noise(D, body):
    """Body depth minus a 7x7 median of itself (removes the body's shape, keeps the per-pixel noise), robust std (mm)."""
    Dm = cv2.medianBlur((D * 1000).astype(np.float32), 5)
    inner = cv2.erode(body.astype(np.uint8), np.ones((7, 7))) > 0
    r = (D * 1000 - Dm)[inner & (D > 0)]
    return 1.4826 * np.median(np.abs(r - np.median(r))) if len(r) > 50 else np.nan


class Acc:
    def __init__(self):
        self.d = {}

    def add(self, k, v, w=1):
        if v is not None and np.isfinite(v):
            self.d.setdefault(k, []).append((v, w))

    def get(self, k):
        a = self.d.get(k)
        if not a:
            return np.nan
        v, w = np.array(a).T
        return float((v * w).sum() / w.sum())


def background_stats(stack, acc, tag):
    """stack (T, H, W) depth in m of a fixed camera; static pixels = valid in most frames and barely moving."""
    valid = stack > 0
    vfrac = valid.mean(0)
    fov = vfrac > 0.05  # inside the illuminated area at all
    with np.errstate(all="ignore"):
        S = np.where(valid, stack, np.nan)
        med, sd = np.nanmedian(S, 0), np.nanstd(S, 0)
    static = (vfrac > 0.8) & (sd < 0.03)  # people moving through are excluded
    for lo, hi in BINS:
        b = (med >= lo) & (med < hi)
        if (b & static).sum() > 300:
            acc.add(f"{tag} bg noise {lo}-{hi}", float(np.median(sd[b & static]) * 1000))
        bf = b & fov & (vfrac > 0.3)  # surfaces at that distance that are mostly measured: how often a pixel drops
        if bf.sum() > 300:
            acc.add(f"{tag} bg flicker {lo}-{hi}", float(1 - vfrac[bf].mean()) * 100)
    acc.add(f"{tag} fov missing", float((~valid[:, fov]).mean() * 100))


def main():
    acc = Acc()
    ex = {}
    # ---------------- REAL (HA4M held-out recordings)
    rs = real_ha4m.RealSet(os.path.join(RD, "ha4m"), "cpu")
    seqs = {}
    for i, it in enumerate(rs.items):
        seqs.setdefault(it[4], []).append(i)
    for seq, idx in seqs.items():
        stack, irs = [], []
        for i in idx[::2][:60]:
            D, IR, sk = rs.load(i)
            stack.append(D)
            irs.append(IR)
            if sk is None:
                continue
            j3, conf = sk
            j = j3[real_ha4m.SDK_TO_OURS]
            body, sil, box, z = person_mask(D, j)
            if body.sum() < 400:
                continue
            bn = [k for k, (lo, hi) in enumerate(BINS) if lo <= z < hi][0]
            acc.add(f"real body missing {bn}", float((D[sil] == 0).mean() * 100), sil.sum())
            acc.add(f"real body IR {bn}", float(np.median(IR[body & (D > 0)])))
            acc.add(f"real body noise {bn}", surface_noise(D, body))
            f, o = flying(D, body, box)
            acc.add(f"real flying {bn}", f / max(o, 1) * 100, o)
            acc.add("real body depth", z)
            if "real" not in ex or abs(z - 2.6) < abs(ex["real"][3] - 2.6):
                ex["real"] = (D, IR, j, z, seq)
        S = np.stack(stack)
        background_stats(S, acc, "real")
        I = np.stack(irs).astype(np.float32)
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(S > 0, S, np.nan), 0)
        for k, (lo, hi) in enumerate(BINS):
            b = (med >= lo) & (med < hi)
            if b.sum() > 300:
                acc.add(f"real bg IR {k}", float(np.median(I[:, b])))
    # ---------------- SIM (saved mocap clips)
    for f in sorted(glob.glob(os.path.join(RD, "cmu_mocap", "videos", "*_raw.npz"))):
        if f.endswith("_ours_raw.npz"):
            continue
        z_ = np.load(f, allow_pickle=True)
        Dall, Iall, gts = z_["depth"].astype(np.float32) / 1000, z_["ir"].astype(np.float32), z_["gt"]
        Dall[(Dall < 0.5) | (Dall > 6.0)] = 0
        T = len(Dall)
        for t in range(0, T, 6):
            D, IR = Dall[t], Iall[t]
            for j in gts[t]:
                j = np.asarray(j, np.float64)
                body, sil, box, z = person_mask(D, j)
                if body.sum() < 400 or not (0.5 <= z < 6.0):
                    continue
                bn = [k for k, (lo, hi) in enumerate(BINS) if lo <= z < hi][0]
                acc.add(f"sim body missing {bn}", float((D[sil] == 0).mean() * 100), sil.sum())
                acc.add(f"sim body IR {bn}", float(np.median(IR[body & (D > 0)])))
                acc.add(f"sim body noise {bn}", surface_noise(D, body))
                fl, o = flying(D, body, box)
                acc.add(f"sim flying {bn}", fl / max(o, 1) * 100, o)
                acc.add("sim body depth", z)
                if "sim" not in ex or abs(z - 2.6) < abs(ex["sim"][3] - 2.6):
                    ex["sim"] = (D, IR, j, z, os.path.basename(f)[:-8])
        S = Dall[::2][:60]
        background_stats(S, acc, "sim")
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(S > 0, S, np.nan), 0)
        for k, (lo, hi) in enumerate(BINS):
            b = (med >= lo) & (med < hi)
            if b.sum() > 300:
                acc.add(f"sim bg IR {k}", float(np.median(Iall[::2][:60][:, b])))
    # ---------------- table
    out = []
    p = out.append
    p(f"{'':44s}{'REAL Azure':>12s}{'SIM':>10s}")
    for k, (lo, hi) in enumerate(BINS):
        r = [acc.get(f"real body missing {k}"), acc.get(f"sim body missing {k}"), acc.get(f"real body IR {k}"),
             acc.get(f"sim body IR {k}"), acc.get(f"real body noise {k}"), acc.get(f"sim body noise {k}"),
             acc.get(f"real flying {k}"), acc.get(f"sim flying {k}")]
        if all(np.isnan(v) for v in r):
            continue
        p(f"PEOPLE at {lo}-{hi} m")
        p(f"  {'missing depth on the body (%)':42s}{r[0]:12.1f}{r[1]:10.1f}")
        p(f"  {'IR brightness on the body (median)':42s}{r[2]:12.0f}{r[3]:10.0f}")
        p(f"  {'depth noise on the body surface (mm)':42s}{r[4]:12.1f}{r[5]:10.1f}")
        p(f"  {'flying pixels at the outline (% of outline)':42s}{r[6]:12.1f}{r[7]:10.1f}")
    for k, (lo, hi) in enumerate(BINS):
        r = [acc.get(f"real bg noise {lo}-{hi}"), acc.get(f"sim bg noise {lo}-{hi}"), acc.get(f"real bg flicker {lo}-{hi}"),
             acc.get(f"sim bg flicker {lo}-{hi}"), acc.get(f"real bg IR {k}"), acc.get(f"sim bg IR {k}")]
        if all(np.isnan(v) for v in r):
            continue
        p(f"ROOM SURFACES at {lo}-{hi} m")
        p(f"  {'frame-to-frame depth noise (mm)':42s}{r[0]:12.1f}{r[1]:10.1f}")
        p(f"  {'pixels dropping out per frame (%)':42s}{r[2]:12.1f}{r[3]:10.1f}")
        p(f"  {'IR brightness (median)':42s}{r[4]:12.0f}{r[5]:10.0f}")
    p(f"missing pixels inside the lit area (%)       {acc.get('real fov missing'):12.1f}{acc.get('sim fov missing'):10.1f}")
    p(f"typical person distance (m)                  {acc.get('real body depth'):12.1f}{acc.get('sim body depth'):10.1f}")
    txt = "\n".join(out)
    print(txt)
    open(os.path.join(HERE, "previews", "sim_vs_real.txt"), "w").write(txt + "\n")
    # ---------------- side-by-side picture: depth (same scale) and IR (same log scale), person crop + full frame
    tiles = []
    for key in ("real", "sim"):
        D, IR, j, z, name = ex[key]
        dimg = cv2.applyColorMap((np.clip((D - 0.5) / 5.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        dimg[D == 0] = 0
        li = np.log1p(IR.astype(np.float32)) / np.log1p(3000)
        iimg = cv2.cvtColor((np.clip(li, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        uv = project(j)
        cx, cy = np.median(uv, 0).astype(int)
        hh = int(np.clip(max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1])) * 0.75 + 30, 80, 280))
        row = []
        for img in (dimg, iimg):
            pad = cv2.copyMakeBorder(img, hh, hh, hh, hh, cv2.BORDER_CONSTANT)
            crop = cv2.resize(pad[cy:cy + 2 * hh, cx:cx + 2 * hh], (380, 380), interpolation=cv2.INTER_NEAREST)
            full = cv2.resize(img, (380, int(380 * H / W)))
            row += [full, crop]
        t = np.concatenate([np.concatenate([row[0], np.zeros((380 - row[0].shape[0], 380, 3), np.uint8)], 0), row[1],
                            np.concatenate([row[2], np.zeros((380 - row[2].shape[0], 380, 3), np.uint8)], 0), row[3]], 1)
        lab = (f"REAL Azure Kinect (HA4M {name}), person at {z:.1f} m" if key == "real"
               else f"SIMULATED ({name}), person at {z:.1f} m")
        cv2.rectangle(t, (0, 0), (t.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(t, lab + "   |   depth: full frame, close-up   |   IR: full frame, close-up", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(t)
    cv2.imwrite(os.path.join(HERE, "previews", "sim_vs_real.jpg"), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("-> previews/sim_vs_real.jpg, previews/sim_vs_real.txt")


if __name__ == "__main__":
    main()
