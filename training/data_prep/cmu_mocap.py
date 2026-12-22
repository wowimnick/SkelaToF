"""CMU motion capture (ASF/AMC, mocap.cs.cmu.edu) -> MHR pose/shape sequences for the depth simulator.

1. Parse the subject's skeleton (.asf) and a motion (.amc), forward kinematics -> joint centres in metres (y up).
2. Fit MHR so its keypoints follow the mocap joints: one body shape per clip, per-frame pose (204 MHR params, global
   part 0:6 kept at 0) + our own per-frame global rotation and translation. Loss: weighted joint distance + a pose prior
   (z-score against the training pose bank) + frame-to-frame smoothness. Hip/neck/toe joints are defined differently
   by the CMU skeleton, so they get lower weight than knees/ankles/elbows/wrists/shoulders.

usage: python cmu_mocap.py CLIP[:start_s:dur_s] ...      e.g. 22_03 13_29:20:12
writes ../real_data/cmu_mocap/fit/<clip>.npz: pose (T, 204) with global axis-angle rotation in [3:6] (applied by the
renderer, not by MHR), trans (T, 3) m, shape (45,), err_mm (T,) per-frame mean joint error, fps.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import pickle
import sys
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
CMU = os.path.join(HERE, "..", "real_data", "cmu_mocap")
UNIT = 0.0254 / 0.45  # ASF length units -> metres
SRC_FPS, FPS = 120, int(os.environ.get("MOCAP_FPS", 15))
IT = float(os.environ.get("FIT_IT", 1.0))  # iteration multiplier (bulk fitting uses fewer)
DEV = os.environ.get("FIT_DEV", "cpu")  # "cuda" when the GPU is free

# MHR kp70 index <- CMU bone whose END is that joint, weight
CORR = [(5, "lclavicle", 1.0), (6, "rclavicle", 1.0), (7, "lhumerus", 1.0), (8, "rhumerus", 1.0),
        (62, "lradius", 1.0), (41, "rradius", 1.0), (9, "lhipjoint", 0.7), (10, "rhipjoint", 0.7),
        (11, "lfemur", 1.0), (12, "rfemur", 1.0), (13, "ltibia", 1.0), (14, "rtibia", 1.0),
        (15, "ltoes", 0.5), (18, "rtoes", 0.5), (69, "thorax", 0.3)]
EARS = ("upperneck", 0.3)  # mid-ear <- top of the upper neck


# ---------------------------------------------------------------- ASF / AMC
def parse_asf(path):
    L = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    bones, i = {}, 0
    while L[i] != ":bonedata":
        i += 1
    i += 1
    while not L[i].startswith(":hierarchy"):
        if L[i] == "begin":
            b = {"dof": []}
            i += 1
            while L[i] != "end":
                t = L[i].split()
                if t[0] == "name":
                    b["name"] = t[1]
                elif t[0] == "direction":
                    b["dir"] = np.array(t[1:4], float)
                elif t[0] == "length":
                    b["len"] = float(t[1]) * UNIT
                elif t[0] == "axis":
                    b["C"] = Rotation.from_euler("xyz", np.array(t[1:4], float), degrees=True).as_matrix()
                elif t[0] == "dof":
                    b["dof"] = t[1:]
                i += 1
            bones[b["name"]] = b
        i += 1
    i += 1  # hierarchy
    children = {}
    while L[i] != "end":
        if L[i] != "begin":
            t = L[i].split()
            children[t[0]] = t[1:]
        i += 1
    return bones, children


def parse_amc(path):
    frames, cur = [], None
    for l in open(path):
        l = l.strip()
        if not l or l[0] in "#:":
            continue
        if l.isdigit():
            cur = {}
            frames.append(cur)
        else:
            t = l.split()
            cur[t[0]] = np.array(t[1:], float)
    return frames


def fk(bones, children, frames):
    """Joint (bone end) positions, metres, dict name -> (T, 3); 'root' = root position."""
    T = len(frames)
    pos = {"root": np.stack([f["root"][:3] for f in frames]) * UNIT}
    rr = Rotation.from_euler("xyz", np.stack([f["root"][3:6] for f in frames]), degrees=True).as_matrix()
    mats = {"root": rr}
    stack = list(children.get("root", []))
    parent = {c: "root" for c in stack}
    while stack:
        n = stack.pop()
        b = bones[n]
        ang = np.zeros((T, 3))
        for k, d in enumerate(b["dof"]):
            ang[:, "xyz".index(d[1])] = [f.get(n, np.zeros(3))[k] for f in frames]
        R = Rotation.from_euler("xyz", ang, degrees=True).as_matrix()
        C = b["C"]
        mats[n] = mats[parent[n]] @ C @ R @ C.T
        pos[n] = pos[parent[n]] + b["len"] * (mats[n] @ b["dir"])
        for c in children.get(n, []):
            parent[c] = n
            stack.append(c)
    return pos


def load_clip(clip, start=0.0, dur=None):
    subj = clip.split("_")[0]
    bones, ch = parse_asf(os.path.join(CMU, subj + ".asf"))
    frames = parse_amc(os.path.join(CMU, clip + ".amc"))
    step = SRC_FPS // FPS
    a = int(start * SRC_FPS)
    b = len(frames) if dur is None else min(len(frames), a + int(dur * SRC_FPS))
    return fk(bones, ch, frames[a:b:step])


# ---------------------------------------------------------------- fitting
def kabsch(A, B):
    """R minimising |R A_i + t - B_i| (A, B (N, 3))."""
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def aa_to_mat(aa):
    th = aa.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    k = aa / th
    K = torch.zeros(*aa.shape[:-1], 3, 3, dtype=aa.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    th = th[..., None]
    return torch.eye(3) + th.sin() * K + (1 - th.cos()) * K @ K


class Fitter:
    C = 32

    def __init__(self):
        from mhr_body import MHRBody
        self.b = MHRBody(DEV)
        prior = os.path.join(CMU, "pose_prior.npz")  # bank statistics, cached (loading the bank costs ~2.5 GB)
        if not os.path.exists(prior):
            recs = []
            for f in sorted(glob.glob(os.path.join(HERE, "data", "full", "v2", "*.pkl"))):
                recs += pickle.load(open(f, "rb"))
            P = np.concatenate([r["pose"] for r in recs if not r["val"]]).astype(np.float32)
            S = np.concatenate([r["shape"] for r in recs if not r["val"]]).astype(np.float32)
            P[:, :6] = 0
            np.savez(prior, pm=P.mean(0), ps=np.maximum(P.std(0), 0.05), ss=np.maximum(S.std(0), 0.05))
            del recs, P, S
        pr = np.load(prior)
        self.pm, self.ps, self.ss = (torch.tensor(pr[k]).float() for k in ("pm", "ps", "ss"))
        self.idx = [k for k, _, _ in CORR]
        self.w = torch.tensor([w for _, _, w in CORR] + [EARS[1]])

    def kp(self, pose, shape):
        """pose (n<=C, 204), shape (45,) -> MHR kp70 (n, 70, 3) metres, MHR frame, padded to C internally."""
        n = len(pose)
        pose = torch.cat([pose, pose.new_zeros(self.C - n, 204)])
        sh = shape[None].expand(self.C, 45)
        v, s = self.b.mhr(sh, pose, torch.zeros(self.C, 72))
        kp = torch.einsum("kn,bnc->bkc", self.b.kmap, torch.cat([v, s[:, :, :3]], 1)) / 100
        return kp[:n, :70]

    def model_pts(self, kp):
        return torch.cat([kp[:, self.idx], ((kp[:, 3] + kp[:, 4]) / 2)[:, None]], 1)

    def loss(self, pose6, aa, tr, shape, tgt, R0, prev=None):
        pose = torch.cat([torch.zeros(len(pose6), 6), pose6], 1)
        m = self.model_pts(self.kp(pose, shape))
        R = aa_to_mat(aa) @ R0
        x = torch.einsum("tij,tnj->tni", R, m) + tr[:, None]
        e = ((x - tgt).norm(dim=-1) * self.w).sum(1) / self.w.sum()
        l = (((x - tgt) ** 2).sum(-1) * self.w).sum() / self.w.sum()
        l = l + 2e-6 * (((pose6 - self.pm[6:]) / self.ps[6:]) ** 2).sum() + 1e-4 * ((shape / self.ss) ** 2).sum()
        d = pose6[1:] - pose6[:-1]
        l = l + 2e-4 * (d ** 2).sum() + 1e-3 * ((aa[1:] - aa[:-1]) ** 2).sum()
        if prev is not None:
            l = l + 2e-4 * ((pose6[0] - prev) ** 2).sum()
        return l, e

    def targets(self, pos):
        return np.stack([pos[n] for _, n, _ in CORR] + [pos[EARS[0]]], 1).astype(np.float32)  # (T, 16, 3)

    def init_rot(self, tgt, shape):
        m = self.model_pts(self.kp(torch.cat([torch.zeros(1, 6), self.pm[None, 6:]], 1), shape))[0].cpu().numpy()
        torso = [0, 1, 6, 7, 14]  # shoulders, hips, neck
        R0, tr = [], []
        for t in tgt:
            R = kabsch(m[torso], t[torso])
            R0.append(R)
            tr.append(t[torso].mean(0) - R @ m[torso].mean(0))
        return torch.tensor(np.stack(R0), dtype=torch.float32), torch.tensor(np.stack(tr), dtype=torch.float32)

    def fit(self, pos, log=print):
        tgt_all = torch.tensor(self.targets(pos))
        T = len(tgt_all)
        # 1) shape + pose on up to 32 spread frames
        sel = np.linspace(0, T - 1, min(T, self.C)).round().astype(int)
        shape = torch.zeros(45, requires_grad=True)
        with torch.no_grad():
            R0, tr0 = self.init_rot(tgt_all[sel].cpu().numpy(), shape)
        p6 = self.pm[None, 6:].repeat(len(sel), 1).clone().requires_grad_(True)
        aa = torch.zeros(len(sel), 3, requires_grad=True)
        tr = tr0.clone().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [p6, aa], "lr": 0.04}, {"params": [tr], "lr": 0.01},
                                {"params": [shape], "lr": 0.03}])
        for it in range(int(250 * IT)):
            opt.zero_grad()
            l, e = self.loss(p6, aa, tr, shape, tgt_all[sel], R0)
            # no smoothness between spread frames
            l.backward()
            opt.step()
        log(f"  shape fit: mean joint error {float(e.mean()) * 1000:.0f} mm")
        shape = shape.detach()
        # 2) all frames in chunks, warm-started from the previous chunk
        P, A, TR, E = [], [], [], []
        prev = None
        for a in range(0, T, self.C):
            tg = tgt_all[a:a + self.C]
            n = len(tg)
            with torch.no_grad():
                R0c, trc = self.init_rot(tg.cpu().numpy(), shape)
            init = self.pm[6:] if prev is None else prev
            p6 = init[None].repeat(n, 1).clone().requires_grad_(True)
            aa = torch.zeros(n, 3, requires_grad=True)
            tr = trc.clone().requires_grad_(True)
            opt = torch.optim.Adam([{"params": [p6, aa], "lr": 0.04}, {"params": [tr], "lr": 0.01}])
            iters = int((220 if prev is None else 160) * IT)
            for it in range(iters):
                if it == int(iters * 0.7):
                    for gq in opt.param_groups:
                        gq["lr"] *= 0.3
                opt.zero_grad()
                l, e = self.loss(p6, aa, tr, shape, tg, R0c, prev)
                l.backward()
                opt.step()
            prev = p6[-1].detach()
            Rf = (aa_to_mat(aa.detach()) @ R0c).cpu().numpy()
            P.append(p6.detach().cpu().numpy())
            A.append(Rotation.from_matrix(Rf).as_rotvec())
            TR.append(tr.detach().cpu().numpy())
            E.append(e.detach().cpu().numpy())
            log(f"  frames {a}-{a + n - 1}: mean joint error {float(e.mean()) * 1000:.0f} mm")
        pose = np.zeros((T, 204), np.float32)
        pose[:, 6:] = np.concatenate(P)
        pose[:, 3:6] = np.concatenate(A)
        return dict(pose=pose, trans=np.concatenate(TR).astype(np.float32), shape=shape.cpu().numpy(),
                    err_mm=np.concatenate(E) * 1000, fps=FPS)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 6)))
    torch.set_default_device(DEV)
    out = os.path.join(CMU, "fit")
    os.makedirs(out, exist_ok=True)
    f = Fitter()
    for arg in sys.argv[1:]:
        clip, *rest = arg.split(":")
        if os.path.exists(os.path.join(out, clip + ".npz")) and os.environ.get("SKIP_DONE"):
            continue
        try:
            for ext in (".asf", ".amc"):  # bulk mode: fetch on demand
                fn = clip.split("_")[0] + ".asf" if ext == ".asf" else clip + ".amc"
                if not os.path.exists(os.path.join(CMU, fn)):
                    import urllib.request
                    urllib.request.urlretrieve(f"http://mocap.cs.cmu.edu/subjects/{clip.split('_')[0]}/{fn}",
                                               os.path.join(CMU, fn))
        except Exception as ex:
            print(f"{clip}: download failed ({ex})", flush=True)
            continue
        start, dur = (float(rest[0]), float(rest[1])) if rest else (0.0, None)
        t0 = time.time()
        try:
            pos = load_clip(clip, start, dur)
            if len(pos["root"]) < 4:
                continue
            print(f"{clip}: {len(pos['root'])} frames at {FPS} fps", flush=True)
            r = f.fit(pos, log=lambda s: print(s, flush=True))
        except Exception as ex:
            print(f"{clip}: failed ({type(ex).__name__}: {ex})", flush=True)
            continue
        r["joints"] = {k: v.astype(np.float32) for k, v in pos.items()}
        np.savez(os.path.join(out, clip + ".npz"), pose=r["pose"], trans=r["trans"], shape=r["shape"],
                 err_mm=r["err_mm"], fps=r["fps"], **{"j_" + k: v for k, v in r["joints"].items()})
        print(f"{clip}: done in {time.time() - t0:.0f} s, median joint error {np.median(r['err_mm']):.0f} mm",
              flush=True)
