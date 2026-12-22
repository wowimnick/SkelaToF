"""SMPL-X people for the depth simulator: AMASS motions (prep_amass_bank.py) on BEDLAM 2.0 clothed bodies.

Outfits: BEDLAM 2.0 graded outfits in A-pose (b2_clothing_graded_apose_obj: ~60 outfits x 8 sizes, each with its
SMPL-X body). Each garment vertex is skinned to its body with the skinning weights of the nearest body vertex and
"unposed" from the A-pose once (cache), then posed with the body's joint transforms (linear blend skinning, no cloth
physics: garments follow the body rigidly). Hair: a procedural volume on the scalp (+ optional ponytail / long hair).
Labels: SMPL-X joints mapped to our 30-joint layout (bedlam_labels.SX_TO_OURS); source id 1 in the targets so training
can learn the small joint-definition offsets between SMPL-X and MHR.

Canonical frame (as the MHR people in depth_sim): y up, person facing +z, pelvis near the origin, metres.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import re
import pickle

import numpy as np
import torch

ROOT = _os.environ.get("KJT_DATA", "kjt_data")
MODELS = os.path.join(ROOT, "models", "models_lockedhead")
OUTFITS = os.path.join(ROOT, "bedlam2", "assets")
CACHE = os.path.join(ROOT, "bedlam2", "outfits_skinned.pkl")
BANK = os.environ.get("AMASS_BANK_FILE", os.path.join(ROOT, "amass_bank.npz"))  # amass_bank_aug.npz: + generated pointing
SX_TO_OURS = [55, 57, 56, 59, 58, 16, 17, 18, 19, 1, 2, 4, 5, 7, 8, 60, 61, 62, 63, 64, 65, 21, 20, 18, 19, 18, 19, 16, 17, 12]
HEAD = 15


def read_obj(path):
    V, Fc = [], []
    for line in open(path, errors="ignore"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):  # fan-triangulate quads / polygons
                Fc.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(V, np.float32), np.asarray(Fc, np.int64)


class SXModel:
    """SMPL-X (neutral, locked head) with access to the joint transforms for garment skinning."""

    def __init__(self, dev):
        import smplx
        self.dev = dev
        self.m = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False,
                              flat_hand_mean=True).to(dev)
        self.faces = torch.as_tensor(self.m.faces.astype(np.int64), device=dev)

    @torch.no_grad()
    def forward(self, pose, betas):
        """pose (N, 165), betas (N, 16) -> verts (N, 10475, 3), joints (N, 127, 3), rel transforms A (N, 55, 4, 4)"""
        from smplx.lbs import batch_rodrigues, batch_rigid_transform, blend_shapes, vertices2joints
        m = self.m
        pose = torch.as_tensor(pose, device=self.dev, dtype=torch.float32)
        betas = torch.as_tensor(betas, device=self.dev, dtype=torch.float32)
        N = len(pose)
        z = lambda k: torch.zeros(N, k, device=self.dev)
        o = m(global_orient=pose[:, :3], body_pose=pose[:, 3:66], jaw_pose=pose[:, 66:69], leye_pose=pose[:, 69:72],
              reye_pose=pose[:, 72:75], left_hand_pose=pose[:, 75:120], right_hand_pose=pose[:, 120:165], betas=betas,
              expression=z(10))
        v_shaped = m.v_template + blend_shapes(betas, m.shapedirs)  # expression is zero
        J = vertices2joints(m.J_regressor, v_shaped)
        rot = batch_rodrigues(pose.reshape(-1, 3)).view(N, -1, 3, 3)
        _, A = batch_rigid_transform(rot, J, m.parents)
        return o.vertices, o.joints, A


class Outfits:
    """Skinned BEDLAM outfits. Each item: body betas (16), garment rest verts (Vg, 3), faces, weights (Vg, 55)."""

    def __init__(self, sx):
        self.sx = sx
        done = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else []
        self.items = done if getattr(self, "_complete", None) or os.path.exists(CACHE + ".complete") else self._build(done)

    @torch.no_grad()
    def _build(self, items=None):
        from smplx.lbs import batch_rodrigues, batch_rigid_transform, blend_shapes, vertices2joints
        m, dev = self.sx.m, self.sx.dev
        items = list(items or [])
        have = {it["name"] for it in items}
        for body_npz in sorted(glob.glob(os.path.join(OUTFITS, "**", "*_body.npz"), recursive=True)):
            garm = body_npz.replace("_body.npz", ".obj")
            if not os.path.exists(garm) or os.path.basename(garm)[:-4] in have:
                continue
            b = np.load(body_npz, allow_pickle=True)
            betas = np.zeros(16, np.float32)
            bb = np.asarray(b["betas"] if "betas" in b.files else b["shape"], np.float32).ravel()[:16]
            betas[:len(bb)] = bb
            pose = np.zeros(165, np.float32)
            for k in ("body_pose", "pose_body"):
                if k in b.files:
                    pose[3:66] = np.asarray(b[k], np.float32).ravel()[:63]
            if "fullpose" in b.files or "poses" in b.files:
                fp = np.asarray(b["fullpose" if "fullpose" in b.files else "poses"], np.float32).ravel()
                pose[:min(len(fp), 165)] = fp[:165]
            pose[:3] = 0
            Vg, Fg = read_obj(garm)
            if len(Vg) < 100:
                continue
            # A-pose body (from the parameters) and its joint transforms
            vb, _, A = self.sx.forward(pose[None], betas[None])
            vb, A = vb[0], A[0]
            Vg_t = torch.as_tensor(Vg, device=dev)
            # the obj may carry a global offset relative to the parameter body: align by the mean offset of the
            # body obj, if present
            body_obj = body_npz.replace(".npz", ".obj")
            if os.path.exists(body_obj):
                Vb_obj, _ = read_obj(body_obj)
                if len(Vb_obj) == len(vb):
                    Vg_t = Vg_t + (vb - torch.as_tensor(Vb_obj, device=dev)).mean(0)
            # skinning weights from the nearest body vertex
            nn_ = torch.cat([torch.cdist(Vg_t[c:c + 4096], vb).argmin(1) for c in range(0, len(Vg_t), 4096)])  # chunked
            W = m.lbs_weights[nn_]  # (Vg, 55)
            T = torch.einsum("vk,kij->vij", W, A)  # per-vertex A-pose transform
            vh = torch.cat([Vg_t, torch.ones(len(Vg_t), 1, device=dev)], 1)
            rest = torch.linalg.solve(T, vh[..., None])[:, :3, 0]  # unposed (rest pose) garment
            items.append(dict(name=os.path.basename(garm)[:-4], betas=betas, rest=rest.cpu().numpy(),
                              faces=Fg, w_idx=nn_.cpu().numpy().astype(np.int32)))
            if len(items) % 25 == 0:
                pickle.dump(items, open(CACHE, "wb"))  # progress survives a crash
                print(f"skinned {len(items)} outfits", flush=True)
        pickle.dump(items, open(CACHE, "wb"))
        open(CACHE + ".complete", "w").write(str(len(items)))
        return items

    @torch.no_grad()
    def pose(self, item, A):
        """garment verts for one person: A (55, 4, 4) joint transforms of that person's posed body"""
        W = self.sx.m.lbs_weights[torch.as_tensor(item["w_idx"], device=A.device).long()]
        T = torch.einsum("vk,kij->vij", W, A)
        r = torch.as_tensor(item["rest"], device=A.device)
        return torch.einsum("vij,vj->vi", T[:, :3, :3], r) + T[:, :3, 3]


class AmassBank:
    def __init__(self):
        z = np.load(BANK, allow_pickle=True)
        self.pose, self.shape, self.air = z["pose"], z["shape"], z["air"]
        self.clip = z["clip"]
        w = z["weight"]
        lw = BANK.replace(".npz", "_legw.npy")
        if int(os.environ.get("LEG_FOCUS", 0)) and os.path.exists(lw):  # leg-layout coverage (prep_leg_weights.py)
            w = np.load(lw)
        pw = BANK.replace(".npz", "_posew.npy")
        if int(os.environ.get("POSE_FOCUS", 0)) and os.path.exists(pw):  # target poses (prep_pose_focus.py / prep_point_bank.py)
            w = np.load(pw)
        w = w / w.sum()
        self.cdf = np.cumsum(w)
        # rows for trampoline jumpers: in the air, or from jump / hop / skip clips
        name = np.array([bool(re.search("jump|hop|skip", str(c), re.I)) for c in self.clip])
        self.jumpy = np.flatnonzero((self.air > 0.05) | name)

    def pick(self, g):
        return int(min(np.searchsorted(self.cdf, g.random() * self.cdf[-1]), len(self.cdf) - 1))


def hair_mesh(head_c, up, fwd, g, style):
    """Procedural hair volume (camera-independent, canonical frame): a cap over the scalp plus optional ponytail or
    long hair down the back. head_c: head centre (3,), up / fwd unit vectors. Returns verts (N, 3), faces (M, 3)."""
    side = np.cross(up, fwd)
    V, Fc = [], []

    def ellipsoid(c, ax, n=10, m=14):
        base = len(V)
        for i in range(n + 1):
            th = np.pi * i / n
            for j in range(m):
                ph = 2 * np.pi * j / m
                V.append(c + ax[0] * np.sin(th) * np.cos(ph) * side + ax[1] * np.cos(th) * up + ax[2] * np.sin(th) * np.sin(ph) * fwd)
        for i in range(n):
            for j in range(m):
                a, b = base + i * m + j, base + i * m + (j + 1) % m
                c2, d = base + (i + 1) * m + j, base + (i + 1) * m + (j + 1) % m
                Fc.extend([[a, c2, b], [b, c2, d]])
    vol = {"short": 0.012, "medium": 0.03, "long": 0.035, "ponytail": 0.02, "bun": 0.02}[style]
    r = 0.095 + vol
    ellipsoid(head_c + up * (0.02 + vol * 0.5) - fwd * 0.012, (r * 0.95, r * 0.9, r))  # cap (face side hidden by the face)
    if style == "long":
        ln = g.uniform(0.15, 0.35)
        ellipsoid(head_c - up * (ln / 2) - fwd * 0.07, (0.11, ln / 2 + 0.05, 0.05))
    elif style == "ponytail":
        ellipsoid(head_c - up * 0.08 - fwd * 0.13, (0.035, 0.11, 0.035))
    elif style == "bun":
        ellipsoid(head_c + up * 0.08 - fwd * 0.09, (0.05, 0.05, 0.05))
    return np.asarray(V, np.float32), np.asarray(Fc, np.int64)


class SXPeople:
    """Builds SMPL-X people (body + outfit + hair) in the canonical frame, with per-face 850 nm reflectance."""

    def __init__(self, dev):
        self.sx = SXModel(dev)
        self.outfits = Outfits(self.sx)
        self.bank = AmassBank()
        self.dev = dev

    @torch.no_grad()
    def make(self, g, row=None, outfit=None):
        """-> dict(verts (V, 3) canonical, faces (F, 3), face_albedo (F,), kp (30, 3), air, clip, height)"""
        dev = self.dev
        row = self.bank.pick(g) if row is None else row
        pose = self.bank.pose[row].copy()
        it = self.outfits.items[int(g.integers(len(self.outfits.items)))] if (outfit is None and self.outfits.items) else outfit
        betas = it["betas"] if it is not None else self.bank.shape[row]
        vb, J, A = self.sx.forward(pose[None], betas[None])
        vb, J, A = vb[0], J[0], A[0]
        parts_v, parts_f, parts_a = [vb], [self.sx.faces], []
        skin = g.uniform(0.35, 0.6)  # 850 nm: skin is bright
        parts_a.append(torch.full((len(self.sx.faces),), skin, device=dev))
        if it is not None:
            gv = self.outfits.pose(it, A)
            gf = torch.as_tensor(it["faces"], device=dev) + sum(len(v) for v in parts_v)
            parts_v.append(gv)
            parts_f.append(gf)
            cloth = float(np.clip(g.lognormal(np.log(0.35), 0.6), 0.03, 0.85))  # dark to bright fabric
            parts_a.append(torch.full((len(gf),), cloth, device=dev))
        style = g.choice(["short", "medium", "long", "ponytail", "bun", "none"], p=[0.3, 0.2, 0.2, 0.1, 0.05, 0.15])
        if style != "none":
            Jn = J.cpu().numpy()
            up = Jn[HEAD] - Jn[12]
            up /= np.linalg.norm(up) + 1e-9
            fwd = Jn[55] - Jn[HEAD]  # towards the nose
            fwd -= (fwd @ up) * up
            fwd /= np.linalg.norm(fwd) + 1e-9
            hv, hf = hair_mesh(Jn[HEAD] + up * 0.06, up, fwd, g, style)
            parts_f.append(torch.as_tensor(hf, device=dev) + sum(len(v) for v in parts_v))
            parts_v.append(torch.as_tensor(hv, device=dev))
            parts_a.append(torch.full((len(hf),), float(g.uniform(0.04, 0.3)), device=dev))  # hair: dark in IR
        V = torch.cat(parts_v)
        Fc = torch.cat(parts_f)
        kp = J[SX_TO_OURS]
        root = (kp[9] + kp[10]) / 2
        V, kp = V - root * torch.tensor([1.0, 0.0, 1.0], device=dev), kp - root * torch.tensor([1.0, 0.0, 1.0], device=dev)
        return dict(verts=V, faces=Fc, face_albedo=torch.cat(parts_a), kp=kp, air=float(self.bank.air[row]),
                    clip=str(self.bank.clip[row]), outfit=(it["name"] if it is not None else None), hair=style,
                    height=float((V[:, 1].max() - V[:, 1].min()).item()))
