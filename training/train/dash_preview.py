"""Dashboard preview: the SAME six frames every update, so progress is visible on fixed examples.

  1 simulated room (everyday)        2 mid-air jump (held-out legs test)     3 BEDLAM people in a simulated room
  4 people in a REAL empty room      5 REAL UNIPD (Azure Kinect, suit truth) 6 REAL HA4M (Azure SDK skeleton as reference)

Per tile: depth (colour = distance) with truth (green) and model (red); model joints coloured by their error
(green < 50 mm, yellow < 100 mm, red >= 100 mm, after aligning the pelvis); side view (depth vs height) of both;
IR inset; caption with the mean error. -> dash/preview.jpg
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os

import cv2
import numpy as np
import torch

from model_depth import CX, CY, FX, FY, H, W

BONES = [(0, 29), (29, 5), (29, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13),
         (10, 12), (12, 14), (13, 17), (13, 15), (14, 20), (14, 18)]
U12 = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]
B12 = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11), (0, 6), (1, 7)]
TW, TH = 480, 432


def build_set(tr, va, legset, utest, rt, rt_idx, dev, seed=None):
    """-> list of dict(name, x (1, 3, H, W) cpu half, truth: list of (J, 3) arrays, layout 30 or 12, ref_name).
    seed None: the original fixed frames; an int: new frames of the same six kinds (fresh examples every update)."""
    out = []
    rg = np.random.default_rng(seed) if seed is not None else None
    sd = lambda base: base if seed is None else int(rg.integers(1 << 30))

    def sim_frame(name, force, seed, sim):
        sim.force = force
        sim.rng = np.random.default_rng(seed)
        sim.gen.manual_seed(seed)
        for _ in range(20):
            x, t = sim.batch(1, bg_p=0.85)[:2]
            if len(t[0]["abs3d"]):
                break
        sim.force = None
        return dict(name=name, x=x.half().cpu(), truth=[j for j in t[0]["abs3d"].cpu().numpy()], layout=30, ref="truth")
    out.append(sim_frame("SIM room", None, sd(4242), va))
    if legset is not None:
        air = legset["tags"]["air"]
        i = int(np.argmax(np.where(air < 1.0, air, 0))) if rg is None else int(rg.choice(np.flatnonzero(air > 0.15)))
        out.append(dict(name=f"JUMP {air[i]:.2f} m up", x=legset["x"][i:i + 1].half(),
                        truth=[legset["targets"][i]["abs3d"][0].numpy()], layout=30, ref="truth"))
    out.append(sim_frame("BEDLAM people", "sprite", sd(77), tr))
    out.append(sim_frame("REAL room + sim people", "realbg", sd(91), tr))
    if utest is not None:
        i = len(utest["depth"]) // 3 if rg is None else int(rg.integers(len(utest["depth"])))
        x = torch.zeros(1, 3, H, W)
        x[0, 0] = utest["depth"][i].float()
        out.append(dict(name="REAL UNIPD (suit truth)", x=x.half(), truth=[utest["truth"][i].numpy()], layout=12, ref="suit"))
    if rt is not None and rt_idx:
        from real_io import model_input
        for k in (rt_idx[len(rt_idx) // 2:] if rg is None else list(rg.permutation(rt_idx))):
            D, IR, sk = rt.load(k)
            t = rt.target(sk, False) if sk is not None else None
            if t is None:
                continue
            m3 = t["m3d"][0].cpu().numpy() > 0
            J = t["abs3d"][0].cpu().numpy().copy()
            J[~m3] = np.nan  # only the joints the Kinect SDK labels reliably
            out.append(dict(name="REAL HA4M (Azure as ref.)", x=model_input(D[None], IR[None]).half(),
                            truth=[J], layout=30, ref="Azure"))
            break
    return out


def _col(d):
    img = cv2.applyColorMap((np.clip((d - 0.5) / 5.5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[d <= 0] = 0
    return (img * 0.75).astype(np.uint8)


def _uv(J):
    z = np.clip(J[:, 2], 0.1, None)
    return np.stack([J[:, 0] / z * FX + CX, J[:, 1] / z * FY + CY], 1)


def _draw(img, J, bones, color, w=2):
    uv = _uv(J)
    for a, b in bones:
        if np.isfinite(uv[[a, b]]).all():
            cv2.line(img, tuple(int(c) for c in uv[a]), tuple(int(c) for c in uv[b]), color, w, cv2.LINE_AA)
    return uv


@torch.no_grad()
def write(m, items, path, step, dev, thr=0.5):
    was = m.training
    m.eval()
    tiles = []
    for it in items:
        x = it["x"].to(dev).float()
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(x)
        sc = o["score"][0].float().sigmoid()
        keep = torch.nonzero(sc > thr).flatten()
        P = [o["abs3d"][0, q].float().cpu().numpy() for q in keep]
        d = x[0, 0].cpu().numpy() * 6
        img = _col(d)
        side = np.full((H, 220, 3), 22, np.uint8)  # side view: depth 0.5-6.5 m across, height up the screen
        # camera y points DOWN, so screen row grows with y: head (small y) at the top, feet at the bottom
        sv = lambda J: np.stack([((J[:, 2] - 0.5) / 6.0 * 220), H / 2 + (J[:, 1] - np.nanmean(J[:, 1])) * 160], 1)
        errs = []
        for T in it["truth"]:
            bones = BONES if it["layout"] == 30 else B12
            _draw(img, T, bones, (90, 230, 90), 2)
            s_ = sv(T)
            for a, b in bones:
                if np.isfinite(s_[[a, b]]).all():
                    cv2.line(side, tuple(int(c) for c in s_[a]), tuple(int(c) for c in s_[b]), (90, 230, 90), 2, cv2.LINE_AA)
            # nearest prediction by pelvis
            best = None
            for Pj in P:
                Pm = Pj[U12] if it["layout"] == 12 else Pj
                ok_ = np.isfinite(T).all(1)  # match on the centre of the joints the reference has
                dd = np.linalg.norm(Pm[ok_].mean(0) - T[ok_].mean(0))
                if dd < 0.6 and (best is None or dd < best[0]):
                    best = (dd, Pm)
            if best is None:
                continue
            Pm = best[1]
            pel = (lambda J: J[:2].mean(0)) if it["layout"] == 12 else (lambda J: J[[9, 10]].mean(0))
            e = np.linalg.norm((Pm - pel(Pm)) - (T - pel(T)), axis=1) * 1000
            if np.isnan(pel(T)).any():  # reference without hips (HA4M): align on the reliably labelled joints
                ok_ = np.isfinite(T).all(1)
                e = np.full(len(T), np.nan)
                e[ok_] = np.linalg.norm((Pm[ok_] - Pm[ok_].mean(0)) - (T[ok_] - T[ok_].mean(0)), axis=1) * 1000
            errs.append(float(np.nanmean(e)))
            uv = _draw(img, Pm, bones, (70, 70, 255), 2)
            for k in range(len(uv)):
                if not np.isfinite(e[k]):
                    continue
                c = (60, 220, 60) if e[k] < 50 else (40, 210, 230) if e[k] < 100 else (50, 50, 240)
                cv2.circle(img, (int(uv[k, 0]), int(uv[k, 1])), 4, c, -1, cv2.LINE_AA)
            s_ = sv(Pm)
            for a, b in bones:
                if np.isfinite(s_[[a, b]]).all():
                    cv2.line(side, tuple(int(c) for c in s_[a]), tuple(int(c) for c in s_[b]), (70, 70, 255), 2, cv2.LINE_AA)
        # predictions without a matching truth (false people / unlabelled): red, thin
        for Pj in P:
            if it["layout"] == 30 and not any(np.nan_to_num(np.linalg.norm(Pj[[9, 10]].mean(0) - T[[9, 10]].mean(0)), nan=0.0) < 0.6 for T in it["truth"]):
                _draw(img, Pj, BONES, (70, 70, 255), 1)
        ir = x[0, 2].cpu().numpy()
        if ir.any():
            irv = cv2.cvtColor((np.clip(ir * 1.6 - 0.35, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            irv = cv2.resize(irv, (W // 4, H // 4))
            img[H - H // 4:, W - W // 4:] = irv
        tile = cv2.resize(np.concatenate([img, side], 1), (TW, int(TW * H / (W + 220))), interpolation=cv2.INTER_AREA)
        bar = np.zeros((24, TW, 3), np.uint8)
        cap = f"{it['name']}: " + (f"{np.mean(errs):.0f} mm vs {it['ref']}" if errs else "no match") + f", {len(P)} found / {len(it['truth'])}"
        cv2.putText(bar, cap, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([bar, tile], 0))
    if was:
        m.train()
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)], 0)
    cv2.imwrite(path + ".tmp.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    os.replace(path + ".tmp.jpg", path)
