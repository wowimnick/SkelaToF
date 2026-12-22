r"""All-frames real scoring of every new frame-model checkpoint (depth_last.pt, saved every 1000 steps), run beside
training on the CPU (no training restart, no GPU memory). -> dash/honest.json, shown on dashboard.html

Why: the real-world numbers in training only count frames whose suit truth passes the per-frame check; that check
fails most in fast motion and crossing legs, exactly where the model is weakest, so it flattered us (scored frames:
ours 48 vs Azure 63 mm; all frames: 64 vs 67; the skipped frames: 91 vs 75).

Clips: the 10 held-out subject 1-2 takes (15 fps, viewer_real) and the 10 held-out subject 3-4 takes (viewer_real34).
Every frame with suit data counts, for both models (Azure = the SDK skeletons recorded live, with real IR):
  err12      12 joints, per-frame rigid alignment (as before)            err12_scored: only the frames the check passes
  legs       knees + ankles after that same alignment
  wrong_foot share of frames with one foot >= 10 cm higher than the other (suit) where the model's higher foot is
             the other one (left / right mix-up or leg not lifted)
  missed     frames where the model finds nobody near the person
Per motion (jog, walk, jump, squat, bend, other) as well.
usage: python honest_eval.py   (loops; THREADS=6)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import re
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(HERE, "depth_last.pt")
OUT = os.path.join(HERE, "dash", "honest.json")
LEGS = [2, 3, 4, 5]  # knees, ankles in unipd_eval.OURS order
EVERY = 1  # every frame
DEV = "cuda"
EGO_DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\egobody_train")
EGO_EVERY = int(os.environ.get("EGO_EVERY", 2000))  # the EgoBody test takes several minutes: every 2000 steps


def motion(name):
    m = re.search(r"_(jog|walk|jump|squat|bend)", name)
    return m.group(1) if m else "other"


def frame_metrics(g12, P, lift):
    """g12 (12, 3) suit, P (30, 3) or None -> err12, legs, wrong_foot (nan if feet level)"""
    from unipd_eval import OURS, rigid
    if P is None:
        return np.nan, np.nan, np.nan, np.full(12, np.nan)
    p = P[OURS]
    d = np.linalg.norm(rigid(g12, p) - g12, axis=1) * 1000
    wf = np.nan
    if abs(lift) >= 0.10:  # suit: one ankle >= 10 cm higher (camera y points down: smaller y = higher)
        wf = float(np.sign(p[5, 1] - p[4, 1]) != np.sign(g12[5, 1] - g12[4, 1]))
    return d.mean(), d[LEGS].mean(), wf, d


def azure_rows(takes, every=EVERY):
    rows = []
    for tk in takes:
        for i in range(0, len(tk["g12"]), every):
            a = tk["az"][i]
            g = tk["g12"][i]
            A = a if np.isfinite(a).all() else None
            e, l, w, pj = frame_metrics(g, A, g[4, 1] - g[5, 1])
            rows.append((tk["name"], bool(tk["good"][i]), e, l, w, A is None, pj))
    return rows


@torch.no_grad()
def model_rows(m, takes, every=EVERY):
    from model_depth import H, W, ZMAX_IN
    rows = []
    for k, tk in enumerate(takes):
        idx = np.arange(0, len(tk["depth"]), every)
        D = tk["depth"][idx].float()
        for i0 in range(0, len(D), 8):
            x = torch.zeros(len(D[i0:i0 + 8]), 3, H, W)
            x[:, 0] = D[i0:i0 + 8] / ZMAX_IN
            with torch.autocast("cuda", dtype=torch.float16):
                o = m(x.to(DEV))
            o = {k: v.float().cpu() for k, v in o.items() if torch.is_tensor(v)}
            sc = o["score"].float().sigmoid()
            for b in range(len(sc)):
                i = int(idx[i0 + b])
                g = tk["g12"][i]
                P = None
                keep = torch.nonzero(sc[b] > 0.5).flatten()
                cand = [o["abs3d"][b, q].numpy() for q in keep]
                if cand:
                    best = min(cand, key=lambda p: np.linalg.norm(p[[9, 10]].mean(0) - g[:2].mean(0)))
                    if np.linalg.norm(best[[9, 10]].mean(0) - g[:2].mean(0)) < 0.6:
                        P = best
                e, l, w, pj = frame_metrics(g, P, g[4, 1] - g[5, 1])
                rows.append((tk["name"], bool(tk["good"][i]), e, l, w, P is None, pj))
        print(f"  {tk['name']}: {len(idx)} frames scored ({k + 1}/{len(takes)})", flush=True)
    return rows


def summarize(rows):
    R = np.array([r[1:6] for r in rows], float)
    PJ = np.array([r[6] for r in rows], float)
    names = [r[0] for r in rows]
    mot = np.array([motion(n) for n in names])
    def agg(mask):
        if not mask.any():
            return None
        return dict(err12=float(np.nanmean(R[mask, 1])), err12_scored=float(np.nanmean(R[mask & (R[:, 0] > 0), 1]))
                    if (mask & (R[:, 0] > 0)).any() else None, legs=float(np.nanmean(R[mask, 2])),
                    wrong_foot=float(np.nanmean(R[mask, 3])) if np.isfinite(R[mask, 3]).any() else None,
                    missed=float(R[mask, 4].mean()), n=int(mask.sum()),
                    joints=[None if not np.isfinite(PJ[mask, j]).any() else float(np.nanmean(PJ[mask, j])) for j in range(12)])
    out = {"all": agg(np.ones(len(R), bool))}
    for mo in ("jog", "walk", "jump", "squat", "bend", "other"):
        out[mo] = agg(mot == mo)
    return out


ANGLES = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_s12_test.pt")  # unipd_s12_test.py: subjects 1-2, every motion, all 5 cameras, 5 fps


@torch.no_grad()
def angle_rows(m, takes, azure=False):
    """rows (name, good, err12, legs, wrong_foot, missed, per-joint, motion, facing) for the multi-angle test; depth is
    read from the precomputed model-grid file (unipd_s12_test.py depth)"""
    from model_depth import H, W, ZMAX_IN
    f = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_s12_test_depth.u16")
    mm = None if azure else np.memmap(f, np.uint16, "r", shape=(os.path.getsize(f) // (2 * H * W), H, W))
    rows = []
    for tk in takes:
        for i0 in range(0, len(tk["idx"]), 8):
            sl = slice(i0, i0 + 8)
            if azure:
                P_list = [a if np.isfinite(a).all() else None for a in tk["az"][sl]]
            else:
                D = np.asarray(mm[tk["off"] + i0:tk["off"] + min(i0 + 8, len(tk["idx"]))], np.float32) / 1000
                x = torch.zeros(len(D), 3, H, W)
                x[:, 0] = torch.as_tensor(D, dtype=torch.float32) / ZMAX_IN
                with torch.autocast("cuda", dtype=torch.float16):
                    o = m(x.to(DEV))
                sc = o["score"].float().sigmoid().cpu()
                a3 = o["abs3d"].float().cpu()
                P_list = []
                for b in range(len(D)):
                    g = tk["g12"][i0 + b]
                    cand = [a3[b, q].numpy() for q in torch.nonzero(sc[b] > 0.5).flatten()]
                    P = None
                    if cand:
                        best = min(cand, key=lambda p: np.linalg.norm(p[[9, 10]].mean(0) - g[:2].mean(0)))
                        if np.linalg.norm(best[[9, 10]].mean(0) - g[:2].mean(0)) < 0.6:
                            P = best
                    P_list.append(P)
            for b, P in enumerate(P_list):
                g = tk["g12"][i0 + b]
                e, l, w, pj = frame_metrics(g, P, g[4, 1] - g[5, 1])
                rows.append((tk["name"], bool(tk["good"][i0 + b]), e, l, w, P is None, pj, tk["motion"],
                             str(tk["facing"][i0 + b])))
    return rows


def summarize_angles(rows):
    out = {"all": summarize([r[:7] for r in rows])["all"]}
    for mo in sorted({r[7] for r in rows}):
        out[mo] = summarize([r[:7] for r in rows if r[7] == mo])["all"]
    for f in ("toward", "side", "away"):
        sel = [r[:7] for r in rows if r[8] == f]
        out["facing " + f] = summarize(sel)["all"] if sel else None
        for mo in ("bend", "point", "squat", "jog"):
            sel = [r[:7] for r in rows if r[8] == f and r[7] == mo]
            if sel:
                out[f"{mo} facing {f}"] = summarize(sel)["all"]
    return out


SIM_SET = os.path.join(HERE, "data", "sim_joint_test.pt")
JOINT_NAMES = ["nose", "L eye", "R eye", "L ear", "R ear", "L shoulder", "R shoulder", "L elbow", "R elbow", "L hip",
               "R hip", "L knee", "R knee", "L ankle", "R ankle", "L big toe", "L small toe", "L heel", "R big toe",
               "R small toe", "R heel", "R wrist", "L wrist", "L olecranon", "R olecranon", "L cubital", "R cubital",
               "L acromion", "R acromion", "neck"]
SUIT_NAMES = ["L hip", "R hip", "L knee", "R knee", "L ankle", "R ankle", "L shoulder", "R shoulder", "L elbow",
              "R elbow", "L wrist", "R wrist"]


def sim_sets():
    """the legs test (96 frames: mid-air, raised, on the floor) + 96 fixed everyday held-out sim frames (made once)"""
    if not os.path.exists(SIM_SET):
        from depth_sim import DepthSim
        sim = DepthSim("val", device="cpu", seed=31)
        sim.reseed(31)
        xs, ts = [], []
        for _ in range(6):
            x, t = sim.batch(16)[:2]
            xs.append(x.half().cpu())
            ts += [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in tt.items()} for tt in t]
        torch.save(dict(x=torch.cat(xs), targets=ts), SIM_SET)
    out = {"everyday": torch.load(SIM_SET, weights_only=False)}
    lp = os.path.join(HERE, "data", "leg_test.pt")
    if os.path.exists(lp):
        out["legs test"] = torch.load(lp, weights_only=False)
    return out


@torch.no_grad()
def sim_joints(m, S):
    """per-joint error (mm, pelvis-aligned) over all people with truth; visible / hidden split"""
    E, V = [], []
    for i0 in range(0, len(S["x"]), 8):
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(S["x"][i0:i0 + 8].float().to(DEV))
        o = {k: v.float().cpu() for k, v in o.items() if torch.is_tensor(v)}
        sc = o["score"].float().sigmoid()
        for b in range(len(sc)):
            t = S["targets"][i0 + b]
            keep = torch.nonzero(sc[b] > 0.5).flatten()
            P = [o["abs3d"][b, q].numpy() for q in keep]
            ign = t["ign"].numpy() if "ign" in t else np.zeros(len(t["abs3d"]), bool)
            for k, G in enumerate(t["abs3d"].numpy()):
                if ign[k] or not P:
                    continue
                Q = min(P, key=lambda p: np.linalg.norm(p[[9, 10]].mean(0) - G[[9, 10]].mean(0)))
                if np.linalg.norm(Q[[9, 10]].mean(0) - G[[9, 10]].mean(0)) > 0.6:
                    continue
                E.append(np.linalg.norm((Q - Q[[9, 10]].mean(0)) - (G - G[[9, 10]].mean(0)), axis=1) * 1000)
                V.append(t["vis"][k].numpy() > 0)
    E, V = np.array(E), np.array(V)
    return dict(all=E.mean(0).tolist(), visible=[float(E[V[:, j], j].mean()) if V[:, j].any() else None for j in range(30)],
                hidden=[float(E[~V[:, j], j].mean()) if (~V[:, j]).any() else None for j in range(30)], people=len(E))


def score_once():
    """score depth_last.pt once and append to dash/honest.json (run as its own process: the GPU memory is fully
    released when it exits, so training never has to share the card between checkpoints)"""
    import viewer_real
    import viewer_real34
    from model_depth import OneStageDepth
    sets = {"subj12": viewer_real.load(), "subj34": torch.load(viewer_real34.OUT, weights_only=False)}
    res = json.load(open(OUT)) if os.path.exists(OUT) else dict(history=[])
    if "azure" not in res:
        res["azure"] = {k: summarize(azure_rows(v)) for k, v in sets.items()}
    res["joint_names"], res["suit_names"] = JOINT_NAMES, SUIT_NAMES
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    step = ck.get("step", 0) if isinstance(ck, dict) else 0
    if not step or step in [h["step"] for h in res["history"]]:
        return
    m = OneStageDepth().to(DEV).eval()
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    src_off = ck["src_off"][1].numpy() if isinstance(ck, dict) and "src_off" in ck else None
    del ck
    t0 = time.time()
    print(f"scoring checkpoint {step}...", flush=True)
    h = dict(step=step, **{k: summarize(model_rows(m, v)) for k, v in sets.items()})
    h["sim_joints"] = {k: sim_joints(m, v) for k, v in sim_sets().items()}
    if os.path.exists(ANGLES):  # multi-angle held-out test (subjects 1-2, all cameras, all motions)
        at = torch.load(ANGLES, weights_only=False)
        if "subj12_angles" not in res["azure"]:
            res["azure"]["subj12_angles"] = summarize_angles(angle_rows(None, at, azure=True))
        h["subj12_angles"] = summarize_angles(angle_rows(m, at))
        a_, z_ = h["subj12_angles"], res["azure"]["subj12_angles"]
        print("multi-angle test (subj 1-2, all cameras): " + " | ".join(
            f"{k} {a_[k]['err12']:.0f}/{z_[k]['err12']:.0f}" for k in ("all", "facing toward", "facing side", "facing away",
                                                                       "bend", "point", "squat", "jog")
            if a_.get(k) and z_.get(k)) + " mm (ours/Azure)", flush=True)
    if os.path.isdir(EGO_DIR) and (step % EGO_EVERY == 0 or step == int(os.environ.get("STEPS", 0))):
        import egobody_set  # held-out EgoBody people (2 per frame, all cameras, every frame)
        te = time.time()
        h["egobody_test"] = egobody_set.evaluate(m, ("test",), src_off=src_off, log=lambda *a, **k: None)
        e = h["egobody_test"]
        print(f"EgoBody held-out people ({e['frames']} frames, {time.time() - te:.0f} s): found {e['found']:.1%}, "
              f"false {e['false_per_frame']:.3f}/frame, err12 {e['err12']:.0f} mm, pelvis position {e['pelvis_pos']:.0f} mm",
              flush=True)
    res["history"].append(h)
    res["updated"] = time.time()
    with open(OUT + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(OUT + ".tmp", OUT)
    a, z = h["subj12"]["all"], res["azure"]["subj12"]["all"]
    j, zj = h["subj12"]["jog"], res["azure"]["subj12"]["jog"]
    print(f"step {step} ({time.time() - t0:.0f} s): subj 1-2 all frames ours {a['err12']:.0f} / Azure "
          f"{z['err12']:.0f} mm, wrong foot {a['wrong_foot']:.0%} / {z['wrong_foot']:.0%} | jog "
          f"{j['err12']:.0f} / {zj['err12']:.0f} mm, wrong foot {j['wrong_foot']:.0%} / {zj['wrong_foot']:.0%}",
          flush=True)


def main():
    """watch depth_last.pt; score each new checkpoint in a separate process (no GPU memory held in between)"""
    import subprocess
    import sys as _s
    last = None
    while True:
        mt = os.path.getmtime(CKPT) if os.path.exists(CKPT) else None
        if mt and mt != last:
            time.sleep(10)  # let the save finish
            subprocess.run([_s.executable, "-u", os.path.abspath(__file__), "once"], check=False)
            last = mt
        time.sleep(30)


if __name__ == "__main__":
    import sys
    score_once() if sys.argv[1:2] == ["once"] else main()
