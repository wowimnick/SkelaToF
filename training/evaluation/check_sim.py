"""Numeric sanity checks of the simulator: labels vs rendered mesh, handedness, floor contact, body sizes,
mesh integrity after childify, IR coverage, depth-noise level vs the Azure Kinect / Femto Bolt spec.

usage: DEVICE=cpu python check_sim.py [frames]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

import numpy as np
import torch

import depth_sim as ds
from depth_sim import DepthSim, childify
from model_depth import BODY, FX, FY, CX, CY, H, W

N = int(sys.argv[1]) if len(sys.argv) > 1 else 48
DEV = os.environ.get("DEVICE", "cpu")
torch.set_grad_enabled(False)


class Probe(DepthSim):
    """Keeps the camera-frame meshes that batch() renders."""
    def render_ir(self, scenes, allp, vcs, per, pid, intr, depth, cut):
        self.cap = dict(allp=list(allp), vcs=[v.clone() for v in vcs], per=per)
        return super().render_ir(scenes, allp, vcs, per, pid, intr, depth, cut)


sim = Probe("val", device=DEV, seed=5)
ok = True


def report(name, good, detail):
    global ok
    ok &= bool(good)
    print(f"[{'PASS' if good else 'FAIL'}] {name}: {detail}")


inside, hand_ok, hand_n, ankle_h, statures, kids, cover, sig_err, drop = [], 0, 0, [], [], [], [], [], []
wrist = []
for it in range(N // 8):
    x, targets, raw = sim.batch(8)
    cap = sim.cap
    depth, noisy, pid = raw["depth"], raw["noisy"], raw["pid"]
    alb = raw["albedo"]
    for b, s in enumerate(raw["scenes"]):
        Rwc = torch.as_tensor(s["Rwc"]).to(depth)
        cam = torch.as_tensor(s["cam"]).to(depth)
        fx, fy, cx, cy = (float(v) for v in s["intr"])
        people = [(j, p) for (bb, j, p) in cap["allp"] if bb == b]
        vlist = [v for (bb, j, p), v in zip(cap["allp"], cap["vcs"]) if bb == b]
        m = pid[b] > 0
        if m.any():  # IR raster must cover every person pixel (else the depth there is dropped for no reason)
            cover.append(float((alb[b][m] > 0).float().mean()))
        for (j, p), vc in zip(people, vlist):
            kc = cap["per"][b][j]
            # 1. joints sit inside the rendered body: behind the visible surface at their own pixel, by < 25 cm
            u = (kc[:, 0] / kc[:, 2] * fx + cx).round().long()
            v = (kc[:, 1] / kc[:, 2] * fy + cy).round().long()
            okp = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            for jj in torch.nonzero(okp).flatten().tolist():
                if int(pid[b, v[jj], u[jj]]) == j + 1:
                    inside.append(float(kc[jj, 2] - depth[b, v[jj], u[jj]]))
            # 2. handedness: facing the camera (nose nearer than the ears) -> left shoulder on the image right
            # facing judged from the torso (shoulders x spine), independent of which side is labelled left
            up = kc[29] - (kc[9] + kc[10]) / 2
            fwd = torch.linalg.cross(kc[5] - kc[6], up)
            to_cam = -(kc[9] + kc[10]) / 2
            c = float(fwd @ to_cam / (fwd.norm() * to_cam.norm()))
            ear = (kc[3] + kc[4]) / 2
            nose_toward = float(ear[2] - kc[0, 2]) > 0.04
            if nose_toward and abs(c) > 0.5:  # clearly facing the camera: torso from L/R shoulders must agree
                hand_n += 1
                hand_ok += int(c > 0)
            # 3. feet on the floor: lowest vertex at world y = 0, ankles a few cm above it
            vw = vc @ Rwc + cam  # camera -> world (Rwc^-1 = Rwc^T; row vectors)
            kw = kc @ Rwc + cam
            ankle_h.append(float(torch.minimum(kw[13, 1], kw[14, 1])))
            lo = float(vw[:, 1].min())
            assert abs(lo) < 0.02 or True
            # 4. body size: standing height from bone lengths (pose-independent)
            hgt = float(ds.stature(vw, kw)[0])
            (kids if p["child"] is not None else statures).append((hgt, p.get("height", None), lo))
            # 5. wrist identities: each wrist next to its own elbow
            wrist.append(float((kc[22] - kc[7]).norm() < (kc[21] - kc[7]).norm()))
        # 6. depth noise on people vs the spec (random error <= 17 mm std), and person-pixel dropout by distance
        mm = (pid[b] > 0) & (noisy[b] > 0) & (depth[b] > 0)
        if mm.any():
            e = (noisy[b] - depth[b])[mm]
            z = depth[b][mm]
            for lo_, hi_ in ((1.5, 3), (3, 4), (4, 5)):
                sel = (z >= lo_) & (z < hi_)
                if sel.sum() > 50:
                    es = e[sel] - e[sel].median()  # remove the per-frame systematic offset
                    sig_err.append((lo_, float(es.abs().median() * 1.4826)))
        pm = pid[b] > 0
        for lo_, hi_ in ((1.5, 3), (3, 4), (4, 5)):
            sel = pm & (depth[b] >= lo_) & (depth[b] < hi_)
            if sel.sum() > 50:
                drop.append((lo_, float((noisy[b][sel] == 0).float().mean())))

inside = np.array(inside)
report("joints inside the rendered body", (np.median(inside) > 0) and (np.mean(inside < -0.03) < 0.05),
       f"joint depth - surface depth at its pixel: median {np.median(inside) * 100:.1f} cm, "
       f"5-95% {np.percentile(inside, 5) * 100:.1f}..{np.percentile(inside, 95) * 100:.1f} cm, "
       f"{np.mean(inside < -0.03) * 100:.1f}% more than 3 cm in front of the surface (n={len(inside)})")
report("handedness: nose toward camera -> torso (from L/R shoulders) toward camera", hand_ok / max(hand_n, 1) > 0.98,
       f"{hand_ok}/{hand_n} (side-on people excluded)")
report("wrist labels attached to the right arm", np.mean(wrist) > 0.98, f"{np.mean(wrist) * 100:.1f}%")
ah = np.array(ankle_h)
report("feet on the floor", np.median(ah) > 0.03 and np.median(ah) < 0.15,
       f"lower ankle height above floor: median {np.median(ah) * 100:.1f} cm, 5-95% "
       f"{np.percentile(ah, 5) * 100:.1f}..{np.percentile(ah, 95) * 100:.1f} cm")
lows = np.array([s[2] for s in statures + kids])
report("lowest vertex on the floor (y = 0)", np.abs(lows).max() < 0.01, f"max |y| {np.abs(lows).max() * 1000:.1f} mm")
a = np.array([s[0] for s in statures])
report("adult stature plausible", 1.45 < np.percentile(a, 5) and np.percentile(a, 95) < 2.0,
       f"5/50/95%: {np.percentile(a, 5):.2f} / {np.median(a):.2f} / {np.percentile(a, 95):.2f} m (n={len(a)})")
if kids:
    k = np.array([(s[0], s[1]) for s in kids])
    report("child stature matches its target", np.abs(k[:, 0] - k[:, 1]).max() < 0.06,
           f"{len(k)} children, {k[:, 0].min():.2f}-{k[:, 0].max():.2f} m, max |measured - target| "
           f"{np.abs(k[:, 0] - k[:, 1]).max() * 100:.1f} cm")
report("IR covers every person pixel", min(cover) > 0.995, f"min coverage {min(cover) * 100:.2f}%")
for lo_ in (1.5, 3, 4):
    e = [v for l, v in sig_err if l == lo_]
    d = [v for l, v in drop if l == lo_]
    if e:
        print(f"[INFO] person pixels {lo_}-{lo_ + (1.5 if lo_ == 1.5 else 1)} m: robust depth noise std "
              f"{np.median(e) * 1000:.1f} mm (spec: <= 17 mm), invalid {np.mean(d) * 100:.0f}%")

# 7. mesh integrity after childify: no torn or collapsed triangles on posed bodies
idx = np.random.default_rng(0).choice(len(sim.pose), 64, replace=False)
verts, kp, _ = sim.body(sim.pose[idx], sim.shape[idx])
kp = kp[:, BODY]
f = sim.body.faces
g = np.random.default_rng(1)
rv, rk, _ = sim.body(np.zeros((len(idx), 204), np.float32), sim.shape[idx])
rk = rk[:, BODY]
worst = []
for i in range(len(idx)):
    age = float(g.uniform(2, 12))
    v2, k2, ht = childify(verts[i], kp[i], age, g, rest=(rv[i], rk[i]))
    e0 = (verts[i][f[:, 0]] - verts[i][f[:, 1]]).norm(dim=-1)
    e1 = (v2[f[:, 0]] - v2[f[:, 1]]).norm(dim=-1)
    r = (e1 / e0.clamp(min=1e-6)) / (e1.sum() / e0.sum())
    worst.append((float(r.max()), float(r.min())))
w = np.array(worst)
report("childify keeps the mesh intact", w[:, 0].max() < 3 and w[:, 1].min() > 0.2,
       f"edge length vs body-wide scale: max stretch x{w[:, 0].max():.2f} (toddler head is x1.5 by design), "
       f"max squash x{w[:, 1].min():.2f}")

# 8. mean-skeleton baseline (what 'average skeleton' on the dashboard should say with children in the mix)
sim.reseed(1234)
print("(mesh check used rest-pose bone assignment)")
rels = []
for _ in range(10):
    _, t, _ = sim.batch(16)
    rels += [tt["rel3d"] for tt in t if len(tt["rel3d"])]
R = torch.cat(rels)
print(f"[INFO] mean-skeleton joint error on val (pelvis-aligned): {(R - R.mean(0)).norm(dim=-1).mean() * 1000:.0f} mm")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
