r"""Real UNIPD training frames (real Azure Kinect depth, Xsens suit truth, clock offset fixed by unipd_sync.py) for
train_depth.py. Subjects 1 and 2 are never used here (real-world test set and viewer clips).

build():  python real_unipd.py build  -> <KJT_DATA>\unipd_train\{depth.u16, meta.npz}
  every frame of every take-camera whose re-timed suit check fits <= TAKE_MM, kept when the per-frame truth check
  passes (all 12 test joints on the person in depth, and the body-vs-depth fit <= unipd_frames.FIT_MM).
  depth.u16: (N, H, W) uint16 mm on the model's pixel grid (memory-mapped while training, ~0.74 MB per frame)
  meta.npz:  g30 (N, 30, 3) camera-frame suit skeleton in our joint slots, take/cam/subject per frame

UnipdSet(dev).batch(n, rng) -> (x (n, 3, H, W), targets) in the RealSet format (target["real"] = True): only the 12
joints the suit defines like ours (hips, knees, ankles, shoulders, elbows, wrists) are supervised; no IR (UNIPD has
no IR stream), no background channel.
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

from model_depth import CX, CY, FLIP, FX, FY, H, W

OUT = os.environ.get("UNIPD_TRAIN_DIR", (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_train"))
TAKE_MM = 80.0  # take-level fit (the per-frame checks below are the real filter)
# Per frame: the whole-body fit to the depth points must be <= FRAME_FIT_MM, and each of the 12 suit joints is
# supervised only if it lies on the person in depth (unipd_frames.joint_ok); frames with < MIN_JOINTS such joints are
# dropped. (Dropping every frame with one bad joint, as the test set does, kept only 4% of high-knee frames.)
FRAME_FIT_MM = 85.0
MIN_JOINTS = 8
SUPERVISED = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]  # unipd_eval.OURS


def build(shard=0, nshard=1):
    """shard / nshard: parallel builders, each writes depth_<shard>.u16 + meta_<shard>.npz (UnipdSet reads all)"""
    import torch
    if torch.cuda.is_available():
        torch.set_default_device("cuda")  # the body-vs-depth fit, ~5x faster than on the CPU
    from unipd_eval import XS, XS_TO_OURS, to_model
    from unipd_frames import fit_mm, joint_ok, truth
    from unipd_sync import DIR, OUT as SYNC, load
    os.makedirs(OUT, exist_ok=True)
    chk = json.load(open(os.path.join(SYNC, "_check.json")))
    names = sorted(k for k, v in chk.items() if v.get("after_mm", 1e9) <= TAKE_MM)
    print(len(names), "take-cameras fit <=", TAKE_MM, "mm; this builder:", len(names[shard::nshard]), flush=True)
    names = names[shard::nshard]
    path = os.path.join(OUT, f"depth_{shard}.u16")
    fh = open(path + ".tmp", "wb")  # raw frames appended one by one (no huge preallocation)
    G, TK, JM, FM, n = [], [], [], [], 0
    for k, name in enumerate(names):
        z = load(os.path.join(DIR, name))
        c = chk[name]
        for i in range(len(z["t"])):
            if not np.isfinite(z["suit"][i, 0]).all():
                continue
            S = truth(z, c, i)
            jok = joint_ok(z["depth"][i], z["K"], S[XS])  # per joint: on the person seen in depth
            if jok.sum() < MIN_JOINTS:
                continue
            fm = fit_mm(z, c, i)
            if fm > FRAME_FIT_MM:
                continue
            fh.write(np.round(to_model(z["depth"][i], z["K"]) * 1000).astype(np.uint16).tobytes())
            G.append(S[XS_TO_OURS].astype(np.float32))
            TK.append(name[:-4])
            JM.append(jok)
            FM.append(fm)
            n += 1
        if k % 25 == 0:
            print(f"{k}/{len(names)} take-cameras, {n} frames", flush=True)
    fh.close()
    os.replace(path + ".tmp", path)
    np.savez(os.path.join(OUT, f"meta_{shard}.npz"), g30=np.stack(G), take=np.array(TK), jmask=np.stack(JM), fit=np.array(FM), n=n)
    print(n, "frames ->", OUT, flush=True)


class UnipdSet:
    def __init__(self, dev, exclude=()):
        import glob
        G, TK, JM, self.mm, self.loc = [], [], [], [], []
        for mf in sorted(glob.glob(os.path.join(OUT, "meta_*.npz"))):
            meta = np.load(mf)
            n = int(meta["n"])
            if not n:
                continue
            sh = os.path.basename(mf)[5:-4]
            self.mm.append(np.memmap(os.path.join(OUT, f"depth_{sh}.u16"), np.uint16, "r", shape=(n, H, W)))
            self.loc += [(len(self.mm) - 1, j) for j in range(n)]
            G.append(meta["g30"][:n]), TK.append(meta["take"][:n]), JM.append(meta["jmask"][:n])
        self.g30, self.take, self.jmask = np.concatenate(G), np.concatenate(TK), np.concatenate(JM)
        self.n = len(self.g30)
        ak = os.path.join(OUT, "armok.npy")  # unipd_armcheck.py: per-arm suit-vs-depth check
        self.armok = np.load(ak) if int(os.environ.get("ARM_CHECK", 0)) and os.path.exists(ak) else None
        if self.armok is not None:
            print(f"UNIPD arm check: left arm unsupervised in {1 - self.armok[:, 0].mean():.1%} of frames, right "
                  f"{1 - self.armok[:, 1].mean():.1%} (elbow + wrist)", flush=True)
        self.idx = np.array([i for i in range(self.n) if not str(self.take[i]).startswith(tuple(exclude))])
        self.dev = dev
        self.seqs = sorted({str(t).split("__")[0] for t in self.take[self.idx]})
        self.cdf = np.cumsum(self.leg_weights()) if int(os.environ.get("LEG_FOCUS", 0)) else None

    def leg_weights(self):
        """LEG_FOCUS: takes with moving legs (jog, walk, run, jump, squat, bend, sit) x3, and frames spread over leg
        layouts (rare thigh / shin / foot layouts drawn more often, high knees x2), as prep_leg_weights.py"""
        import re
        from prep_leg_weights import _from_mocap_prep, leg_features, weights
        kp = self.g30[self.idx]
        up = kp[:, 29] - kp[:, [9, 10]].mean(1)
        up /= np.linalg.norm(up, axis=1, keepdims=True)  # people in UNIPD are upright
        f, hk = leg_features(kp.copy(), up)
        w, _ = weights(f, hk, _from_mocap_prep("kmeans")[0])
        mov = np.array([bool(re.search(r"_(jog|walk|run|jump|squat|bend|sit)\d", str(t))) for t in self.take[self.idx]])
        mw = os.environ.get("MOTION_W")  # e.g. "bend:4,point:4,squat:3,jog:4": per motion type instead of moving x3
        if mw:
            for kv in mw.split(","):
                k, v = kv.split(":")
                hit = np.array([bool(re.search(rf"_{k}\d", str(t))) for t in self.take[self.idx]])
                w = w * np.where(hit, float(v), 1.0)
            for kv in mw.split(","):
                k = kv.split(":")[0]
                hit = np.array([bool(re.search(rf"_{k}\d", str(t))) for t in self.take[self.idx]])
                print(f"  UNIPD {k}: {hit.mean():.0%} of frames -> {w[hit].sum() / w.sum():.0%} of draws", flush=True)
        else:
            w = w * np.where(mov, 3.0, 1.0)
        pw = os.environ.get("POSE_W")  # per-frame pose conditions (pose_conditions.py), e.g. "hand above shoulder:4,knee <90:4"
        if pw:
            from pose_conditions import conditions
            trunk = kp[:, 29] - kp[:, [9, 10]].mean(1)
            c = conditions(kp, trunk, cam=True)
            if getattr(self, "armok", None) is not None:  # arm conditions only from arms that passed the check
                good = self.armok[self.idx].all(1)
                for k in ("hand above shoulder", "pointing", "arm toward/away camera", "across body", "crossed arms"):
                    c[k] = c[k] & good
            mult = np.ones(len(w))
            for kv in pw.split(","):
                k, v = kv.rsplit(":", 1)
                mult *= np.where(c[k.strip()], float(v), 1.0)
            mult = np.minimum(mult, float(os.environ.get("POSE_W_CAP", 16)))
            w0 = w / w.sum()
            w = w * mult
            for kv in pw.split(","):
                k = kv.rsplit(":", 1)[0].strip()
                print(f"  UNIPD {k}: {c[k].mean():.1%} of frames, {w0[c[k]].sum():.1%} -> {w[c[k]].sum() / w.sum():.1%} of draws", flush=True)
        print(f"UNIPD leg focus: moving-leg takes {mov.mean():.0%} of frames -> {w[mov].sum() / w.sum():.0%} of draws, "
              f"high knees {hk.mean():.1%} -> {w[hk].sum() / w.sum():.1%}", flush=True)
        return w / w.sum()

    def __len__(self):
        return len(self.idx)

    def target(self, a, jm=None):
        m = np.zeros(len(a), np.float32)
        m[SUPERVISED] = 1 if jm is None else jm.astype(np.float32)
        z = np.clip(a[:, 2], 0.1, None)
        u, v = (a[:, 0] / z * FX + CX) / W, (a[:, 1] / z * FY + CY) / H
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (a[:, 2] > 0.1)
        if inside[SUPERVISED].sum() < 8:
            return None
        # box: the suit's segment origins sit inside the body; widen to the silhouette (head top ~0.15 m above the head
        # segment, ~0.1 m sideways, soles ~0.05 m below the ankles), as the simulator's boxes cover the whole body
        zc = float(np.median(a[inside, 2]))
        lo = np.array([u[inside].min() - 0.10 * FX / zc / W, v[inside].min() - 0.15 * FY / zc / H])
        hi = np.array([u[inside].max() + 0.10 * FX / zc / W, v[inside].max() + 0.05 * FY / zc / H])
        lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
        m = m * inside
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dev)
        root = (a[9] + a[10]) / 2
        return dict(box=t(np.concatenate([(lo + hi) / 2, hi - lo]))[None], kp2d=t(np.stack([u, v, m], -1))[None],
                    abs3d=t(a)[None], root=t(root)[None], rel3d=t(a - root)[None], vis=t(m)[None], m3d=t(m)[None],
                    child=t([0.0]), real=True)

    def batch(self, n, rng):
        from real_io import ZMAX_IN
        xs, ts = [], []
        while len(xs) < n:
            k = rng.integers(len(self.idx)) if self.cdf is None else min(int(np.searchsorted(self.cdf, rng.random())), len(self.idx) - 1)
            i = int(self.idx[k])
            s_, j_ = self.loc[i]
            D = self.mm[s_][j_].astype(np.float32) / 1000
            a = self.g30[i].copy()
            jm = np.zeros(len(a), bool)
            jm[SUPERVISED] = self.jmask[i]
            if self.armok is not None:  # arm that disagrees with the depth: elbow + wrist not supervised
                if not self.armok[i, 0]:
                    jm[[7, 22]] = False
                if not self.armok[i, 1]:
                    jm[[8, 21]] = False
            if rng.random() < 0.5:  # mirror (the model's principal point is the image centre)
                D = D[:, ::-1].copy()
                a[:, 0] *= -1
                a, jm = a[FLIP], jm[FLIP]
            t = self.target(a, jm[SUPERVISED])
            if t is None:
                continue
            x = torch.zeros(3, H, W)
            x[0] = torch.from_numpy(D) / ZMAX_IN
            xs.append(x)
            ts.append(t)
        return torch.stack(xs).to(self.dev), ts


if __name__ == "__main__":
    if sys.argv[1] == "build":  # python real_unipd.py build [shard nshard]
        build(*(int(a) for a in sys.argv[2:4]))
