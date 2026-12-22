"""Real UNIPD clips in the 3D viewer (Azure Kinect depth, Xsens suit truth, Azure SDK skeleton), re-run with the current
model every checkpoint so the viewer shows our progress against Azure on the same frames.

build():  python viewer_real.py  -> <KJT_DATA>\\unipd_viewer.pt (10 accepted takes of the held-out test person, one
          per motion, 50 frames each at 5 fps; corrected suit skeleton; frames failing the per-frame truth check are
          shown but not scored)
write(m, step): clips/real_unipd_<take>.json + the real_unipd entries of viewer_extra.json (called from train_depth.py)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import sys
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_viewer.pt")
MOTIONS = ["bend", "squat", "jump", "jog", "throw", "wave", "cross_arms", "t_pose", "n_pose", "walk"]


def build():
    from real_ha4m import SDK_TO_OURS
    from unipd_eval import XS, XS_TO_OURS, to_model
    from unipd_frames import good_frame, truth
    chk = json.load(open(os.path.join(DIR, "_check.json")))
    takes = []
    for mo in MOTIONS:
        cands = sorted((c["after_mm"], k) for k, c in chk.items()
                       if c.get("accept") and k.startswith(("sbj01_", "sbj02_")) and k.split("__")[0][6:].rstrip("0123456789") == mo)
        if not cands:
            print(mo, ": no accepted take yet")
            continue
        name = cands[0][1]  # best-aligned take of this motion
        z = np.load(os.path.join(DIR, name))
        c = chk[name]
        D, G30, G12, AZ30, good = [], [], [], [], []
        for i in range(len(z["t"])):
            if not np.isfinite(z["suit"][i, 0]).all():
                continue
            G = truth(z, c, i)
            D.append(torch.from_numpy(to_model(z["depth"][i], z["K"])).half())
            G30.append(G[XS_TO_OURS].astype(np.float32))
            G12.append(G[XS].astype(np.float32))
            g = G[XS][:2].mean(0)
            az = [J[SDK_TO_OURS] for J in z["azure"][i]
                  if np.isfinite(J).all() and np.linalg.norm(J[[18, 22]].mean(0) - g) < 0.6]
            AZ30.append(az[0].astype(np.float32) if az else np.full((30, 3), np.nan, np.float32))
            good.append(good_frame(z, c, i, XS))
        z.close()
        takes.append(dict(name=name[:-4], depth=torch.stack(D), g30=np.stack(G30), g12=np.stack(G12), az=np.stack(AZ30),
                          good=np.array(good), fps=float(1 / np.median(np.diff(np.load(os.path.join(DIR, name))["t"])))))
        print(f"{name[:-4]}: {len(D)} frames, {np.mean(good):.0%} pass the truth check", flush=True)
    torch.save(takes, OUT)
    print(len(takes), "takes ->", OUT)


BAGS = os.path.join(HERE, "..", "real_data", "unipd_bpe")
FULL_TAKES = ["sbj01_bend1", "sbj01_jog1", "sbj01_squat1", "sbj01_squat3", "sbj01_walk2",
              "sbj02_bend1", "sbj02_bend3", "sbj02_jog1", "sbj02_jog3", "sbj02_jump1"]  # camera k01, suit check accepted


def build_full(every=2, max_s=12.0):
    """Viewer clips from the full-rate local recordings (30 fps, every=2 -> 15 fps), takes accepted by the suit check;
    corrected suit skeleton, per-frame truth check. -> OUT"""
    import unipd_io as U
    from real_ha4m import SDK_TO_OURS
    from unipd_eval import XS, XS_TO_OURS, to_model
    from unipd_frames import good_frame, truth
    chk = json.load(open(os.path.join(DIR, "_check.json")))
    takes = []
    for name in FULL_TAKES:
        c = chk.get(f"{name}__k01.npz", {})
        if not c.get("accept"):
            print(name, ": not accepted, skipped")
            continue
        sbj = name.split("_")[0]
        B = U.read_bag(os.path.join(BAGS, sbj, "k01", name + ".bag"), every=every)
        X = U.read_mvnx(os.path.join(BAGS, sbj, "xsens", name + ".mvnx"))
        n = min(len(B["t"]), int(max_s * 30 / every))
        suit = np.full((n, 1, 23, 3), np.nan, np.float32)
        for i in range(n):
            k = int(np.argmin(np.abs(X["t"] - B["t"][i])))
            if abs(X["t"][k] - B["t"][i]) < 0.02:
                suit[i, 0] = X["pos"][k]
        z = dict(depth=B["depth"][:n], K=B["K"], T_world_cam=B["T_world_cam"], suit=suit)
        D, G30, G12, AZ30, good = [], [], [], [], []
        for i in range(n):
            if not np.isfinite(suit[i, 0]).all():
                continue
            G = truth(z, c, i)
            D.append(torch.from_numpy(to_model(z["depth"][i], z["K"])).half())
            G30.append(G[XS_TO_OURS].astype(np.float32))
            G12.append(G[XS].astype(np.float32))
            ai = int(np.argmin(np.abs(B["t_azure"] - B["t"][i])))
            az = [J[SDK_TO_OURS] for J in B["azure"][ai].values()
                  if abs(B["t_azure"][ai] - B["t"][i]) < 0.04 and np.isfinite(J).all()
                  and np.linalg.norm(J[[18, 22]].mean(0) - G[XS][:2].mean(0)) < 0.6]
            AZ30.append(az[0].astype(np.float32) if az else np.full((30, 3), np.nan, np.float32))
            good.append(good_frame(z, c, i, XS))
        takes.append(dict(name=name + "__k01", depth=torch.stack(D), g30=np.stack(G30), g12=np.stack(G12),
                          az=np.stack(AZ30), good=np.array(good), fps=30.0 / every))
        print(f"{name}: {len(D)} frames at {30 / every:.0f} fps, {np.mean(good):.0%} pass the truth check", flush=True)
    torch.save(takes, OUT)
    print(len(takes), "takes ->", OUT)


def load():
    return torch.load(OUT, weights_only=False) if os.path.exists(OUT) else None


@torch.no_grad()
def write(m, takes, step, dev="cuda", prefix="real_unipd_", label="Real"):
    import viewer_export as ve
    from model_depth import H, W, ZMAX_IN
    from unipd_eval import OURS, rigid
    was = m.training
    m.eval()
    entries = []
    for tk in takes:
        D = tk["depth"].float()
        x = torch.zeros(len(D), 3, H, W)
        x[:, 0] = D / ZMAX_IN
        preds = []
        for i in range(0, len(x), 8):
            with torch.autocast("cuda", dtype=torch.float16):
                o = m(x[i:i + 8].to(dev))
            sc = o["score"].float().sigmoid()
            for b in range(len(sc)):
                keep = torch.nonzero(sc[b] > 0.5).flatten()
                preds.append(([o["abs3d"][b, q].float().cpu().numpy() for q in keep],
                              [(o["vis"][b, q] > 0.5).int().cpu().tolist() for q in keep]))
        frames, eo, ea = [], [], []
        for i, (P, V) in enumerate(preds):
            g12 = tk["g12"][i]
            d = [np.linalg.norm(p[[9, 10]].mean(0) - g12[:2].mean(0)) for p in P]
            q = int(np.argmin(d)) if d and min(d) < 0.6 else None
            e_o = float(np.linalg.norm(rigid(g12, P[q][OURS]) - g12, axis=1).mean() * 1000) if q is not None else None
            a = tk["az"][i]
            e_a = float(np.linalg.norm(rigid(g12, a[OURS]) - g12, axis=1).mean() * 1000) if np.isfinite(a).all() else None
            if tk["good"][i]:
                if e_o is not None:
                    eo.append(e_o)
                if e_a is not None:
                    ea.append(e_a)
            d_ = D[i].numpy()
            pts, ir, n = ve.cloud(d_, np.full_like(d_, 0.55))
            frames.append(dict(
                name=f"{tk['name']} frame {i}" + ("" if tk["good"][i] else " (truth unreliable here, not scored)"),
                n=n, pts=pts, ir=ir, gt_label="Xsens suit", gt=[dict(j=ve.skel(tk["g30"][i]), child=False)],
                pred=[dict(j=ve.skel(p), vis=v, score=1.0) for p, v in zip(P, V)],
                az=[dict(j=ve.skel(a))] if np.isfinite(a).all() else [],
                err_note="12 joints, rigid-aligned", err_mm=[round(e_o)] if e_o is not None else [],
                cmp11=[[None if e_o is None else round(e_o), None if e_a is None else round(e_a)]], cmp_n=12))
        f = f"clips/{prefix}{tk['name']}.json"
        with open(os.path.join(HERE, f + ".tmp"), "w") as fh:
            json.dump(dict(frames=frames, step=str(step)), fh)
        os.replace(os.path.join(HERE, f + ".tmp"), os.path.join(HERE, f))
        mo = tk["name"].split("__")[0] + ("" if tk["name"].endswith("k01") else " " + tk["name"].split("__")[1])
        entries.append(dict(name=f"{label} {mo} (step {step}): ours {np.mean(eo):.0f} mm, Azure {np.mean(ea):.0f} mm",
                            fps=tk["fps"], file=f, step=str(step), seq=f"{prefix}{tk['name']}", kind="real",
                            ours_mm=float(np.mean(eo)) if eo else None, azure_mm=float(np.mean(ea)) if ea else None))
    p = os.path.join(HERE, "viewer_extra.json")
    v = json.load(open(p)) if os.path.exists(p) else dict(clips=[])
    v["clips"] = [{k: x for k, x in c.items() if k not in ("ours_mm", "azure_mm")} for c in entries] + [
        c for c in v["clips"] if not c["file"].startswith(f"clips/{prefix}")]
    import time
    v["updated"] = time.time()
    with open(p + ".tmp", "w") as fh:
        json.dump(v, fh, indent=1)
    os.replace(p + ".tmp", p)
    if was:
        m.train()
    return entries


if __name__ == "__main__":
    build_full() if "--full" in sys.argv else build()
