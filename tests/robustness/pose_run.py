"""Pose test: simulated (mocap poses in simulated rooms, camera at chest height) and real (EgoBody) examples of each
pose category, each fed through the full engine (frame model -> floor -> tracker -> temporal net) with 30 frames of
history, at 3 noise levels. Scores the last 10 frames against the true joints.
usage: python pose_run.py sim|real        -> <KJT_TEST_OUT>/pose_test/<sim|real>_results.json + crops/
"""
import os as _os
import copy, json, os, sys, time
import numpy as np, cv2, torch

import fp_test as T  # engine with its own data folder (LOCALAPPDATA redirected), ArrSource

KE = T.KE
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
sys.path.insert(0, D); import _bootstrap  # noqa: E401,E402,F401

from model_depth import CX, CY, FX, FY, H, W  # noqa: E402
import poses as PZ  # noqa: E402

OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\pose_test")
os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
U12 = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]
K_MODEL = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], float)
NOISE = {0: "as recorded", 1: "medium extra noise", 2: "heavy extra noise"}
BONES = [(29, 0), (5, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13), (10, 12),
         (12, 14), (29, 5), (29, 6)]


def add_noise(d, level, rng):
    """extra sensor noise on top of the recording: depth noise growing with distance, dropouts, flying pixels"""
    if level == 0:
        return d
    sig, drop, fly = {1: (6.0, 0.03, 0.002), 2: (15.0, 0.10, 0.005)}[level]
    d = d.astype(np.float32)
    m = d > 0
    d = d + rng.normal(0, 1, d.shape).astype(np.float32) * sig * (d / 1000.0) ** 1.5
    d[rng.random(d.shape) < drop] = 0
    f = (rng.random(d.shape) < fly) & m
    d[f] = rng.uniform(500, 6000, int(f.sum()))
    d[~m] = 0
    return np.clip(d, 0, 65535).astype(np.uint16)


def rigid(A, B):
    """B rotated + moved onto A (best fit)"""
    ma, mb = A.mean(0), B.mean(0)
    u, _, vt = np.linalg.svd((B - mb).T @ (A - ma))
    dd = np.ones(3)
    dd[2] = np.sign(np.linalg.det(u @ vt))
    return (B - mb) @ (u @ np.diag(dd) @ vt) + ma


def run_seq(eng, depth, ir, G, others=()):
    """depth (n, H, W) u16 on the model grid, ir (n, H, W) or None, G (30, 3) true joints of the scored person in the
    camera frame (others: true pelvises of other people in view). -> per-frame scores of the last 10 frames + last
    frame's output joints in the camera frame"""
    clip = dict(name="pose", depth=depth, ir=ir, K=K_MODEL, dist=None, fps=30.0, truth=1 + len(others), bg=None)
    eng.cfg = copy.deepcopy(KE.DEFAULT_CONFIG)
    eng.cfg["recordings_dirs"] = []
    src = T.ArrSource(clip)
    eng.open_source(src)
    eng.bg = None
    cap = {}
    eng.send_udp = lambda people, idx: cap.__setitem__("p", people)
    eng.cfg["output"]["enabled"] = True
    pinned = torch.empty((1024 * 1024,), dtype=torch.int16).pin_memory()
    gp = G[[9, 10]].mean(0)
    rows, last = [], None
    for i in range(src.n):
        d, irr = src.frame(i)
        cap.clear()
        t = time.perf_counter()
        eng.process(d, irr, i, pinned, t, t, t)
        if i < src.n - 10:
            continue
        _, _, Ru, tu = eng.world()
        outs = [(p["P"] - tu) @ Ru for p in cap.get("p", [])]  # output frame -> camera frame (upright mounting)
        best, bd = None, 0.5
        for Q in outs:
            dd = np.linalg.norm(Q[[9, 10]].mean(0) - gp)
            if dd < bd:
                best, bd = Q, dd
        extra = max(0, len(outs) - (1 if best is not None else 0) - len(others))
        if best is None:
            rows.append(dict(found=False, extra=extra))
            last = (None, outs)
            continue
        e12 = float(np.linalg.norm(rigid(G[U12], best[U12]) - G[U12], axis=1).mean())
        Qa = best - best[[9, 10]].mean(0) + gp  # pelvis-aligned: orientation errors count
        ej = np.linalg.norm(Qa[U12] - G[U12], axis=1)
        rows.append(dict(found=True, extra=extra, err12=e12, err_pel=float(ej.mean()), worst=float(ej.max()),
                         worst_joint=int(U12[int(ej.argmax())])))
        last = (best, outs)
    return rows, last


def crop(depth, G, Q, outs, title, sub):
    """crop around the person: true joints green, the output joints red (other output people orange)"""
    img = cv2.applyColorMap(np.clip(depth.astype(np.float32) / 6000 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE)
    proj = lambda P: np.stack([P[:, 0] / np.clip(P[:, 2], 0.1, None) * FX + CX, P[:, 1] / np.clip(P[:, 2], 0.1, None) * FY + CY], -1)
    g2 = proj(G)

    def draw(P2, col, th):
        P2 = P2.astype(int)
        for a, b in BONES:
            cv2.line(img, tuple(P2[a]), tuple(P2[b]), col, th, cv2.LINE_AA)

    draw(g2, (60, 220, 60), 3)
    for o in outs:
        if Q is None or o is not Q:
            draw(proj(o), (0, 150, 255), 2)
    if Q is not None:
        draw(proj(Q), (40, 40, 255), 2)
    lo, hi = g2.min(0), g2.max(0)
    c, s = (lo + hi) / 2, max(hi - lo) * 0.65 + 30
    x0, y0 = int(max(0, c[0] - s * 0.75)), int(max(0, c[1] - s))
    x1, y1 = int(min(W, c[0] + s * 0.75)), int(min(H, c[1] + s))
    t = cv2.resize(img[y0:y1, x0:x1], (180, 240))
    cv2.rectangle(t, (0, 0), (180, 30), (0, 0, 0), -1)
    cv2.putText(t, title, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(t, sub, (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def summarize(rows):
    f = [r for r in rows if r["found"]]
    return dict(found=len(f) / len(rows), extra=float(np.mean([r["extra"] for r in rows])),
                err12=float(np.mean([r["err12"] for r in f])) if f else None,
                err_pel=float(np.mean([r["err_pel"] for r in f])) if f else None,
                worst=float(np.mean([r["worst"] for r in f])) if f else None)


# ------------------------------------------------------------------------------------------------------------------
def sim_examples(done=()):
    """yields (category, n, depth (31,H,W) u16, ir, G) - one static person per scene, camera at chest height"""
    import depth_sim
    from depth_sim import DepthSim
    from mhr_body import MHRBody
    picks = json.load(open(os.path.join(OUT, "sim_picks.json")))["picks"]
    cm = np.load(os.path.join(D, "..", "real_data", "cmu_mocap", "bank.npz"))
    gb = np.load(os.path.join(D, "..", "real_data", "gen_bank.npz"))
    sim = DepthSim.__new__(DepthSim)
    sim.dev = "cuda"
    sim.pose = np.concatenate([cm["pose"], gb["pose"]]).astype(np.float32)
    sim.shape = np.concatenate([cm["shape"], gb["shape"]]).astype(np.float32)
    sim.air = np.concatenate([cm["air"], gb["air"]]).astype(np.float32)
    sim.gen_lo = None
    sim.body = MHRBody("cuda")
    sim.rng = np.random.default_rng(11)
    sim.gen = torch.Generator(device="cuda"); sim.gen.manual_seed(5)
    sim.ir_rng = np.random.default_rng(12)
    sim.ir_gen = torch.Generator(device="cuda"); sim.ir_gen.manual_seed(6)
    sim.n_people, sim.force = 1, None
    depth_sim.CAM_WIDE = 0
    orig = sim.sample_scene
    g = np.random.default_rng(21)

    def render(sc, n):
        sim.sample_scene = lambda: copy.deepcopy(sc)
        ds, irs, G = [], [], None
        for _ in range(0, n, 8):
            x, t, raw = sim.batch(min(8, n - len(ds)), bg_p=0.0)
            for b in range(len(raw["noisy"])):
                ds.append((raw["noisy"][b].clamp(0, 65.535) * 1000).round().cpu().numpy().astype(np.uint16))
                irs.append(raw["ir"][b].clamp(0, 65535).round().cpu().numpy().astype(np.uint16))
            if G is None and len(t[0]["abs3d"]):
                G = t[0]["abs3d"][0].float().cpu().numpy() if torch.is_tensor(t[0]["abs3d"]) else np.asarray(t[0]["abs3d"][0])
        sim.sample_scene = orig
        torch.cuda.empty_cache()
        return np.stack(ds), np.stack(irs), G

    for c in PZ.CATS:
        if c in done:
            continue
        for n, idx in enumerate(picks.get(c, [])):
            for _ in range(200):
                sc = orig()
                h = float(sc["cam"][1])
                if not (1.1 <= h <= 1.7) or not sc["people"]:
                    continue
                p = sc["people"][0]
                dist = float(np.hypot(p["x"] - sc["cam"][0], p["z"] - sc["cam"][2]))
                if not (2.0 <= dist <= 3.8):
                    continue
                p.update(idx=int(idx), child=None, sx=False, scale=1.0, inflate=0.01)
                sc["people"] = [p]
                _, _, G = render(sc, 1)
                if G is None:
                    continue
                if G[5, 0] < G[6, 0]:  # facing away: the person's left shoulder must be on the image's right
                    p["yaw"] += np.pi
                p["yaw"] += float(g.uniform(-0.25, 0.25) if c == "point_at_camera" else g.uniform(-0.6, 0.6))
                dd, ii, G = render(sc, 31)
                if G is None:
                    continue
                g2 = np.stack([G[:, 0] / G[:, 2] * FX + CX, G[:, 1] / G[:, 2] * FY + CY], -1)
                if g2[:, 0].min() < 15 or g2[:, 0].max() > W - 15 or g2[:, 1].min() < 15 or g2[:, 1].max() > H - 15:
                    continue  # partly outside the view
                yield c, n, dd, ii, G, (), dict(cam_h=round(h, 2), dist=round(dist, 2))
                break


def real_examples(done=()):
    from egobody_set import EgoData
    picks = json.load(open(os.path.join(OUT, "real_picks.json")))
    data = {}
    for c in PZ.CATS:
        if c in done:
            continue
        for n, pk in enumerate(picks.get(c, [])):
            if pk["split"] not in data:
                data[pk["split"]] = EgoData((pk["split"],))
            E = data[pk["split"]]
            dd = np.stack([E.depth_mm(j) for j in pk["hist"]])
            i, k = pk["i"], pk["k"]
            G = E.m["J"][i][k].astype(np.float64)
            others = [E.m["J"][i][q][[9, 10]].mean(0) for q in range(int(E.m["n"][i])) if q != k]
            yield c, n, dd, None, G, others, dict(split=pk["split"], rec=pk["rec"], view=pk["view"], frame=pk["frame"])


def main(kind):
    eng = KE.Engine(port=47993)
    assert eng.frame_model is not None, eng.license_error
    rng = np.random.default_rng(9)
    rf = os.path.join(OUT, f"{kind}_results.json")
    res = json.load(open(rf)) if os.path.exists(rf) else []
    done = {r["cat"] for r in res}
    gen = sim_examples(done) if kind == "sim" else real_examples(done)
    t0 = time.time()
    for c, n, dd, ii, G, others, meta in gen:
        for lv in NOISE:
            dn = np.stack([add_noise(x, lv, rng) for x in dd])
            rows, (Q, outs) = run_seq(eng, dn, ii, G, others)
            s = summarize(rows)
            res.append(dict(kind=kind, cat=c, n=n, noise=lv, **s, meta=meta,
                            worst_joint=[r.get("worst_joint") for r in rows if r["found"]]))
            sub = ("missed" if Q is None else f"err {s['err_pel'] * 100:.0f} cm") + (f"  +{s['extra']:.0f} extra" if s["extra"] >= 0.5 else "")
            tag = f"{'SIM' if kind == 'sim' else 'REAL' + ('' if meta.get('split') == 'test' else '*')} {NOISE[lv]}"
            cv2.imwrite(os.path.join(OUT, "crops", f"{kind}_{c}_{n}_{lv}.png"), crop(dn[-1], G, Q, outs, tag, sub))
        parts = [NOISE[r["noise"]] + ": " + ("missed" if r["err_pel"] is None else "%.0f cm" % (r["err_pel"] * 100))
                 for r in res[-3:]]
        print(f"{kind} {c} #{n}: " + ", ".join(parts) + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        json.dump(res, open(os.path.join(OUT, f"{kind}_results.json"), "w"))
    os._exit(0)


if __name__ == "__main__" and sys.argv[1] in ("sim", "real"):
    main(sys.argv[1])


def unipd_squats():
    """real squats (UNIPD held-out subjects, squat takes): the 5 deepest moments of each take, tracker output only
    (no frame-matched true skeleton). Deepest = the person's highest pixel lowest in the image."""
    import glob as _g
    eng = KE.Engine(port=47994)
    bg = np.array(T.npy("unipd_empty_0", "bg")).astype(np.float32)
    rng = np.random.default_rng(9)
    n = 0
    for f in sorted(_g.glob(os.path.join(T.REC, "unipd_*squat*.kjrec"))):
        c = T.kjrec(f, 1)
        d = np.asarray(c["depth"]).astype(np.float32)
        fg = (d > 0) & (bg > 0) & (d < bg - 150)
        rows = fg.sum(2) > 12  # rows with a real chunk of person (not stray pixels)
        top = np.array([np.argmax(r) if r.any() else 0 for r in rows])
        order = np.argsort(-top)  # lowest head first
        chosen = []
        for i in order:
            if i >= 30 and all(abs(i - j) > 20 for j in chosen):
                chosen.append(int(i))
            if len(chosen) == 5:
                break
        for i in chosen:
            for lv in NOISE:
                seq = np.stack([add_noise(np.asarray(c["depth"][j]), lv, rng) for j in range(i - 30, i + 1)])
                clip = dict(c, depth=seq, ir=None, bg=None, name="unipd")
                eng.cfg = copy.deepcopy(KE.DEFAULT_CONFIG)
                eng.cfg["recordings_dirs"] = []
                src = T.ArrSource(clip)
                eng.open_source(src)
                eng.bg = None
                cap = {}
                eng.send_udp = lambda people, idx: cap.__setitem__("p", people)
                eng.cfg["output"]["enabled"] = True
                pinned = torch.empty((1024 * 1024,), dtype=torch.int16).pin_memory()
                for k in range(src.n):
                    dd, _ = src.frame(k)
                    cap.clear()
                    t = time.perf_counter()
                    eng.process(dd, None, k, pinned, t, t, t)
                _, _, Ru, tu = eng.world()
                outs = [(p["P"] - tu) @ Ru for p in cap.get("p", [])]
                # the frame on the model grid (undistorted) for drawing
                dm = eng.remap(torch.from_numpy(seq[-1].astype(np.int32)).cuda()).cpu().numpy()
                img2 = crop_out(dm, outs, f"REAL (UNIPD) {NOISE[lv]}", ("output only" if outs else "MISSED") + (f"  +{len(outs) - 1} extra" if len(outs) > 1 else ""))
                cv2.imwrite(os.path.join(OUT, "crops", f"real_squat_{n}_{lv}.png"), img2)
            print("unipd squat", n, os.path.basename(f), i, flush=True)
            n += 1


def crop_out(depth, outs, title, sub):
    img = cv2.applyColorMap(np.clip(depth.astype(np.float32) / 6000 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE)
    proj = lambda P: np.stack([P[:, 0] / np.clip(P[:, 2], 0.1, None) * FX + CX, P[:, 1] / np.clip(P[:, 2], 0.1, None) * FY + CY], -1)
    for k, o in enumerate(outs):
        P2 = proj(o).astype(int)
        for a, b in BONES:
            cv2.line(img, tuple(P2[a]), tuple(P2[b]), (40, 40, 255) if k == 0 else (0, 150, 255), 2, cv2.LINE_AA)
    if outs:
        g2 = proj(outs[0])
        lo, hi = g2.min(0), g2.max(0)
    else:
        lo, hi = np.array([W * 0.3, H * 0.2]), np.array([W * 0.7, H * 0.9])
    c, s = (lo + hi) / 2, max(hi - lo) * 0.65 + 30
    x0, y0 = int(max(0, c[0] - s * 0.75)), int(max(0, c[1] - s))
    x1, y1 = int(min(W, c[0] + s * 0.75)), int(min(H, c[1] + s))
    t = cv2.resize(img[y0:y1, x0:x1], (180, 240))
    cv2.rectangle(t, (0, 0), (180, 30), (0, 0, 0), -1)
    cv2.putText(t, title, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(t, sub, (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return t


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "unipd":
    unipd_squats()
    os._exit(0)
