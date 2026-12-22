"""Stage 1: train OneStageDepth on simulated ToF depth + active IR (depth_sim.py), evaluated on held-out poses.

usage:  python train_depth.py
env:    STEPS (default 40000), BS (16), LR_SCALE (1), SMOKE=n (n steps then exit), RESUME=ckpt.pt,
        EVAL_EVERY (2000), VAL_N (640 frames)
Writes: depth_last.pt, depth_best.pt, progress_depth.txt, train_depth.log (via redirect), train_depth_curves.png
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import math
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from depth_sim import DepthSim
from model_depth import CX, CY, FLIP, FX, FY, H, L_HIP, NJ, R_HIP, W, OneStageDepth

STEPS = int(os.environ.get("STEPS", 40000))
BS = int(os.environ.get("BS", 16))
LR = 4e-4 * float(os.environ.get("LR_SCALE", 1))
SMOKE = int(os.environ.get("SMOKE", 0))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 2000))
VAL_N = int(os.environ.get("VAL_N", 640))
LIVE_EVERY = int(os.environ.get("LIVE_EVERY", 100))
HM_W, HM_SIGMA = 100.0, 1.5
BONE_W = float(os.environ.get("BONE_W", 0))  # limb-length loss weight (0 = off)
LEG_W = float(os.environ.get("LEG_W", 1.0))  # 3D-joint loss weight of knees, ankles and feet (joints 11-20) vs the rest
JW = torch.ones(30, device="cuda")
JW[11:21] = LEG_W
ARM_W = float(os.environ.get("ARM_W", 1.0))  # 3D-joint loss weight of shoulders, elbows, wrists
JW[[5, 6, 7, 8, 21, 22]] = ARM_W
DIR_W = float(os.environ.get("DIR_W", 0))  # arm-direction loss: 1 - cos(upper arm / forearm direction, true direction)
BONE_ARM = float(os.environ.get("BONE_ARM", 1.0))  # share of that weight on the arm bones (forearms overshot at 1)
# 3D-joint loss weight for joints covered by something other than the person (furniture, another person) or outside
# the image: the model still predicts them, but is not pushed hard towards an average guess it has no evidence for
OCC_W = float(os.environ.get("OCC_W", 1.0))
BONE_A = [9, 10, 11, 12, 5, 6, 7, 8]  # hip, hip, knee, knee, shoulder, shoulder, elbow, elbow
BONE_B = [11, 12, 13, 14, 7, 8, 22, 21]  # knee, knee, ankle, ankle, elbow, elbow, L wrist, R wrist
REAL = os.environ.get("REAL", "")  # HA4M training frames (real Azure Kinect, Kinect SDK labels), see real_ha4m.py
UNIPD_TRAIN = int(os.environ.get("UNIPD_TRAIN", 0))  # real UNIPD frames with suit truth (real_unipd.py), subjects 3+
REAL_EVERY = int(os.environ.get("REAL_EVERY", 3))  # every REAL_EVERY-th step trains on a real batch
REAL_FRAC = float(os.environ.get("REAL_FRAC", 0))  # if set: this share of steps trains on a real batch (spread evenly)
EGO = int(os.environ.get("EGO", 0))  # real EgoBody frames (egobody_set.py, 2 people, SMPL-X fits) in the real batches
EGO_SHARE = float(os.environ.get("EGO_SHARE", 0.7))  # share of the real batches taken from EgoBody (rest: UNIPD)
REAL_W = float(os.environ.get("REAL_W", 0.5))  # weight of the real pose terms (SDK labels are themselves 20-60 mm off)
REAL_TEST = os.environ.get("REAL_TEST", os.path.join("..", "real_data", "ha4m"))  # held-out HA4M people
BG_P = float(os.environ.get("BG_P", 0.85))  # share of training frames with an empty-room background capture
dev = "cuda"


def to_xyxy(b):
    return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)


def hm_loss(pred, targets):
    B, J, h, w = pred.shape
    xs = torch.arange(w, device=dev).float()
    ys = torch.arange(h, device=dev).float()
    tgt = torch.zeros(B, J, h, w, device=dev)
    for b in range(B):
        k = targets[b]["kp2d"]
        if "ign" in targets[b]:
            k = k[~targets[b]["ign"]]  # ignored (barely visible) people: no heatmap target
        if len(k) == 0:
            continue
        vis = (k[..., 2] > 0)[..., None, None].float()
        px, py = k[..., 0] * w - 0.5, k[..., 1] * h - 0.5
        gx = torch.exp(-((xs[None, None] - px[..., None]) ** 2) / (2 * HM_SIGMA ** 2))
        gy = torch.exp(-((ys[None, None] - py[..., None]) ** 2) / (2 * HM_SIGMA ** 2))
        tgt[b] = (gy[..., :, None] * gx[..., None, :] * vis).amax(0)
    return HM_W * ((1 + 9 * tgt) * (pred.float() - tgt) ** 2).mean()


@torch.no_grad()
def match(o, t):
    n = len(t["box"])
    if n == 0:
        return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    vis = t["kp2d"][..., 2]
    c_cls = -o["score"].sigmoid()[:, None]
    c_box = torch.cdist(o["box"], t["box"], p=1)
    c_giou = -generalized_box_iou(to_xyxy(o["box"]), to_xyxy(t["box"]))
    d = (o["kp2d"][:, None] - t["kp2d"][None, ..., :2]).abs().sum(-1)
    c_kp = (d * vis[None]).sum(-1) / vis.sum(-1).clamp(min=1)[None]
    c_root = torch.cdist(o["root"], t["root"], p=1)
    C = c_cls + 5 * c_box + 2 * c_giou + 5 * c_kp + 0.5 * c_root
    qi, ti = linear_sum_assignment(torch.nan_to_num(C, nan=1e4).cpu().numpy())
    return torch.as_tensor(qi, device=dev), torch.as_tensor(ti, device=dev)


KEYS = ("box", "kp2d", "rel3d", "root", "abs3d", "pose", "shape")
# Joint-definition offsets between label sources (0: MHR, our definition; 1: SMPL-X people; 2: BEDLAM people), per
# joint in the body's own frame. Learned with the model; SMPL-X / BEDLAM labels are moved onto our definition before
# every loss term (3D, bone lengths, 2D heatmaps). Created in main(); None = no correction.
SRC_OFF = None


def body_frames(J):
    """J (N, 30, 3) -> (N, 3, 3) columns: x left->right hip, y pelvis->mid-shoulder (orthogonalised), z = x cross y"""
    x = F.normalize(J[:, 10] - J[:, 9], dim=-1)
    y = (J[:, 5] + J[:, 6]) / 2 - (J[:, 9] + J[:, 10]) / 2
    y = F.normalize(y - (y * x).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def correct_targets(targets):
    """Move SMPL-X / BEDLAM joint labels onto our joint definition with the learned offsets (new dicts)."""
    if SRC_OFF is None:
        return targets
    out = []
    for t in targets:
        if "src" not in t or not len(t["src"]) or not bool((t["src"] > 0).any()):
            out.append(t)
            continue
        t = dict(t)
        R = body_frames(t["abs3d"])
        d = torch.einsum("nij,nkj->nki", R, SRC_OFF[t["src"]])  # (N, 30, 3) world offsets
        d = d * (t["src"] > 0).float()[:, None, None]
        a = t["abs3d"] - d
        t["abs3d"] = a
        t["root"] = (a[:, L_HIP] + a[:, R_HIP]) / 2
        t["rel3d"] = a - t["root"][:, None]
        z = a[..., 2].detach().clamp(min=0.1)
        k2 = t["kp2d"].clone()
        k2[..., 0] = (a[..., 0].detach() / z * FX + CX) / W
        k2[..., 1] = (a[..., 1].detach() / z * FY + CY) / H
        t["kp2d"] = k2
        out.append(t)
    return out


def set_loss(out, targets, st):
    out = {k: v.float() for k, v in out.items()}
    B, Q = out["score"].shape
    lbl, sel = torch.zeros(B, Q, device=dev), []
    wsc = torch.ones(B, Q, device=dev)
    for b in range(B):
        qi, ti = match({k: v[b] for k, v in out.items()}, targets[b])
        if "ign" in targets[b] and len(ti):
            ig = targets[b]["ign"][ti]
            wsc[b, qi[ig]] = 0  # query on a barely visible person: neither rewarded nor penalised
            qi, ti = qi[~ig], ti[~ig]
        sel.append((qi, ti))
        lbl[b, qi] = 1
    n = max(int(lbl.sum().item()), 1)
    l_score = (F.binary_cross_entropy_with_logits(out["score"], lbl, reduction="none") * (0.2 + 0.8 * lbl) * wsc
               ).sum() / n
    if lbl.sum() == 0:
        return l_score, {}
    P = {k: torch.cat([out[k][b][qi] for b, (qi, ti) in enumerate(sel)]) for k in KEYS}
    T = {k: torch.cat([targets[b][k][ti] for b, (qi, ti) in enumerate(sel)]) for k in KEYS}
    l_box = (P["box"] - T["box"]).abs().sum() / n
    l_giou = (1 - torch.diag(generalized_box_iou(to_xyxy(P["box"]), to_xyxy(T["box"])))).sum() / n
    m2 = T["kp2d"][..., 2:]
    l_kp2 = (F.smooth_l1_loss(P["kp2d"], T["kp2d"][..., :2], beta=0.01, reduction="none") * m2).sum() / (
        2 * m2.sum().clamp(min=1))
    if OCC_W < 1 and all("occ" in targets[b] for b in range(B)):
        wj = 1 - (1 - OCC_W) * torch.cat([targets[b]["occ"][ti] for b, (qi, ti) in enumerate(sel)])
    else:
        wj = torch.ones(P["abs3d"].shape[:2], device=dev)
    wj = wj * JW  # LEG_W: knees, ankles, feet count more (normalised below, so only the balance between joints changes)
    wl = lambda a, t: (F.smooth_l1_loss(a, t, beta=0.05, reduction="none") * wj[..., None]).sum() / (
        3 * wj.sum()).clamp(min=1)
    l_rel = wl(P["rel3d"], T["rel3d"])
    l_root = F.smooth_l1_loss(P["root"], T["root"], beta=0.05)
    l_abs = wl(P["abs3d"], T["abs3d"])
    # limb lengths against the person's own true lengths (children included): thigh, shin, upper arm, forearm.
    # The joint losses alone left shins ~13% short (ankles pulled up near the floor) and straight limbs over-bent.
    bl = lambda x: (x[:, BONE_A] - x[:, BONE_B]).norm(dim=-1)
    bw = torch.tensor([1.0] * 4 + [BONE_ARM] * 4, device=dev)  # thighs, shins | upper arms, forearms
    l_bone = (F.smooth_l1_loss(bl(P["abs3d"]), bl(T["abs3d"]), beta=0.02, reduction="none") * bw).mean() / bw.mean() \
        if BONE_W else P["abs3d"].new_zeros(())
    if DIR_W:  # arms pointing the wrong way with the right length was the main remaining arm error
        AA, AB = [5, 6, 7, 8], [7, 8, 22, 21]
        dv = lambda x: F.normalize(x[:, AB] - x[:, AA], dim=-1)
        vm = (wj[:, AA] > 0) & (wj[:, AB] > 0)
        l_dir = ((1 - (dv(P["abs3d"]) * dv(T["abs3d"])).sum(-1)) * vm).sum() / vm.sum().clamp(min=1)
    else:
        l_dir = P["abs3d"].new_zeros(())
    pm, ps = st["pose"]
    sm, ss = st["shape"]
    hp = torch.cat([targets[b]["has_param"][ti] if "has_param" in targets[b] else torch.ones(len(ti), device=dev)
                    for b, (qi, ti) in enumerate(sel)])  # SMPL-X / BEDLAM people have no MHR parameters
    l_pose = (F.smooth_l1_loss(P["pose"][:, 6:], (T["pose"][:, 6:] - pm[6:]) / ps[6:], reduction="none").mean(1) * hp
              ).sum() / hp.sum().clamp(min=1)
    l_shape = (F.smooth_l1_loss(P["shape"], (T["shape"] - sm) / ss, reduction="none").mean(1) * hp).sum() / hp.sum().clamp(min=1)
    loss = l_score + 5 * l_box + 2 * l_giou + 10 * l_kp2 + 3 * l_rel + 2 * l_root + l_abs + 0.1 * (l_pose + l_shape) + BONE_W * l_bone + DIR_W * l_dir
    return loss, dict(rel=(P["rel3d"] - T["rel3d"]).norm(dim=-1).mean().item() * 1000,
                      root=(P["root"] - T["root"]).norm(dim=-1).mean().item() * 1000, sel=sel)


def real_set_loss(out, targets):
    """Real frames: detection (score, box) in full; 2D joints, 3D shape relative to the mid-shoulder and absolute 3D
    only for the joints the Kinect SDK labels reliably (target["m3d"]), weighted by REAL_W. No pose/shape terms."""
    out = {k: v.float() for k, v in out.items()}
    B, Q = out["score"].shape
    lbl, sel = torch.zeros(B, Q, device=dev), []
    for b in range(B):
        qi, ti = match({k: v[b] for k, v in out.items()}, targets[b])
        sel.append((qi, ti))
        lbl[b, qi] = 1
    n = max(int(lbl.sum().item()), 1)
    l_score = (F.binary_cross_entropy_with_logits(out["score"], lbl, reduction="none") * (0.2 + 0.8 * lbl)).sum() / n
    if lbl.sum() == 0:
        return l_score, {}
    keys = ("box", "kp2d", "abs3d", "m3d")
    P = {k: torch.cat([out[k][b][qi] for b, (qi, ti) in enumerate(sel)]) for k in keys if k in out}
    T = {k: torch.cat([targets[b][k][ti] for b, (qi, ti) in enumerate(sel)]) for k in keys}
    l_box = (P["box"] - T["box"]).abs().sum() / n
    l_giou = (1 - torch.diag(generalized_box_iou(to_xyxy(P["box"]), to_xyxy(T["box"])))).sum() / n
    m = (T["m3d"] * JW)[..., None]  # LEG_W also on the real frames
    nm = m.sum().clamp(min=1)
    l_kp2 = (F.smooth_l1_loss(P["kp2d"], T["kp2d"][..., :2], beta=0.01, reduction="none") * m).sum() / (2 * nm)
    ms = lambda a: a - a[:, [5, 6]].mean(1, keepdim=True)  # relative to mid-shoulder (both labelled the same way)
    l_rel = (F.smooth_l1_loss(ms(P["abs3d"]), ms(T["abs3d"]), beta=0.05, reduction="none") * m).sum() / (3 * nm)
    l_abs = (F.smooth_l1_loss(P["abs3d"], T["abs3d"], beta=0.05, reduction="none") * m).sum() / (3 * nm)
    loss = l_score + 5 * l_box + 2 * l_giou + REAL_W * (10 * l_kp2 + 3 * l_rel + l_abs)
    err = ((P["abs3d"] - T["abs3d"]).norm(dim=-1) * T["m3d"]).sum() / T["m3d"].sum().clamp(min=1)
    return loss, dict(real_err=err.item() * 1000, sel=sel)


@torch.no_grad()
def real_check(m, rs, idx):
    """Held-out real people (HA4M subjects never trained on): share of frames where the person is found, extra
    (false) people per frame, and mean distance from the Kinect SDK on the reliably labelled joints (mm)."""
    m.eval()
    found = extra = 0
    errs = []
    for i0 in range(0, len(idx), 8):
        xs, ts = [], []
        for i in idx[i0:i0 + 8]:
            D, IR, sk = rs.load(i)
            t = rs.target(sk, False) if sk is not None else None
            if t is None:
                continue
            xs.append(model_input_real(D, IR))
            ts.append(t)
        if not xs:
            continue
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(torch.stack(xs).to(dev))
        sc = o["score"].float().sigmoid()
        for b, t in enumerate(ts):
            keep = torch.nonzero(sc[b] > 0.5).flatten()
            if len(keep) == 0:
                continue
            a = o["abs3d"][b, keep].float()
            ref = t["abs3d"][0, [5, 6]].mean(0)
            d = (a[:, [5, 6]].mean(1) - ref).norm(dim=-1)
            j = int(d.argmin())
            if d[j] < 0.5:
                found += 1
                mm = t["m3d"][0]
                errs.append(float(((a[j] - t["abs3d"][0]).norm(dim=-1) * mm).sum() / mm.sum().clamp(min=1)))
                extra += len(keep) - 1
            else:
                extra += len(keep)
    m.train()
    n = max(len(idx), 1)
    return dict(ha4m_found=found / n, ha4m_extra=extra / n, ha4m_err=float(np.mean(errs)) * 1000 if errs else None)


def model_input_real(D, IR):
    import real_io
    return real_io.model_input(D[None], IR[None])[0]


HM_SIG = 1.0  # heatmap target width, in 4-pixel cells


def _kp_terms(head, feat, h, box, k):
    """Heatmap terms for one image (run under checkpointing, so the full-size maps are not kept for backward).
    Cross-entropy against a Gaussian (sigma HM_SIG cells) = logsumexp over the whole map minus the target-weighted
    logits, which only needs a 7x7 window at the true cell. Sub-cell term: probability-weighted mean of that window."""
    from model_depth import HH, HW, STRIDE, H as IH, W as IW
    lg = head.logits(feat, h, box).float()  # (n, J, HH, HW)
    lse = lg.flatten(2).logsumexp(-1)
    cx = (k[..., 0] * IW - 1.5) / STRIDE
    cy = (k[..., 1] * IH - 1.5) / STRIDE
    off = torch.arange(-3, 4, device=lg.device)
    iy, ix = cy.round().long(), cx.round().long()
    yy, xx = torch.broadcast_tensors(iy[..., None, None] + off[:, None], ix[..., None, None] + off[None, :])
    inb = (yy >= 0) & (yy < HH) & (xx >= 0) & (xx < HW)
    lw = lg.flatten(2).gather(-1, (yy.clamp(0, HH - 1) * HW + xx.clamp(0, HW - 1)).flatten(-2)).view_as(yy)
    g = torch.exp(-((yy - cy[..., None, None]) ** 2 + (xx - cx[..., None, None]) ** 2) / (2 * HM_SIG ** 2)) * inb
    g = g / g.sum((-1, -2), keepdim=True).clamp(min=1e-12)
    ce = lse - (g * lw).sum((-1, -2))
    w = torch.exp(lw - lse[..., None, None]) * inb
    w = w / w.sum((-1, -2), keepdim=True).clamp(min=1e-12)
    sub = ((w * xx).sum((-1, -2)) - cx).abs() + ((w * yy).sum((-1, -2)) - cy).abs()
    return ce, sub


def kp_loss(m, out, targets, sel, x):
    """New head, for the people matched to the last decoder layer: heatmap cross-entropy against a Gaussian at the
    true joint cell, sub-cell L1, visibility BCE, and depth-behind-surface L1 (the target is the true joint depth
    minus the same sensor readout used at inference)."""
    from torch.utils.checkpoint import checkpoint
    from model_depth import STRIDE, ZMAX_IN, readout
    feat, head = m.last_feat, m.kp
    ce = sub = bce = dl = 0.0
    nk = nv = 0
    for b, (qi, ti) in enumerate(sel):
        if len(qi) == 0:
            continue
        t = targets[b]
        k = t["kp2d"][ti]
        msk = k[..., 2] > 0
        c, s = checkpoint(_kp_terms, head, feat[b], out["h"][b][qi], out["box"][b][qi].detach(), k, use_reentrant=False)
        ce = ce + (c * msk).sum()
        sub = sub + (s * msk).sum()
        nk += int(msk.sum())
        n, J = k.shape[:2]
        vd = head.vd(out["h"][b][qi]).float().view(n, J, 2)
        vt = t["vis"][ti]
        bce = bce + (F.binary_cross_entropy_with_logits(vd[..., 0], vt, reduction="none") * msk).sum()
        z = t["abs3d"][ti][..., 2]
        zs, ok = readout(x[b, 0].float() * ZMAX_IN, k[..., 0], k[..., 1], z)
        dm = (vt > 0) & ok & msk
        dl = dl + ((vd[..., 1] - (z - zs)).abs() * dm).sum()
        nv += int(dm.sum())
    if nk == 0:
        return torch.zeros((), device=dev), {}
    l = ce / nk + 0.5 * sub / nk + bce / nk + 10 * dl / max(nv, 1)
    return l, dict(hm_ce=float(ce.detach() / nk), sub_px=float(sub.detach() / nk) * STRIDE)


U_OURS = [9, 10, 11, 12, 13, 14, 5, 6, 7, 8, 22, 21]  # hips, knees, ankles, shoulders, elbows, wrists


def _rigid(A, Bp):
    ma, mb = A.mean(0), Bp.mean(0)
    u, _, vt = torch.linalg.svd((Bp - mb).T @ (A - ma))
    d = torch.ones(3, device=A.device)
    d[2] = torch.sign(torch.det(u @ vt))
    return (Bp - mb) @ (u @ torch.diag(d) @ vt) + ma


@torch.no_grad()
def unipd_eval(m, U, bs=8):
    """REAL test (prep_unipd_test.py): held-out UNIPD people, real Azure Kinect depth, suit truth. 12 joints, each frame
    best-aligned (rotation + position) as for Azure. -> dict(unipd_err mm, unipd_found, unipd_azure mm)"""
    was = m.training
    m.eval()
    errs, found = [], 0
    for i in range(0, len(U["depth"]), bs):
        d = U["depth"][i:i + bs].to(dev).float()
        x = torch.zeros(len(d), 3, H, W, device=dev)
        x[:, 0] = d
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(x)
        for b in range(len(d)):
            g = U["truth"][i + b].to(dev)
            sc = o["score"][b].float().sigmoid()
            keep = torch.nonzero(sc > 0.5).flatten()
            if not len(keep):
                continue
            P = o["abs3d"][b, keep].float()
            dd = (P[:, [9, 10]].mean(1) - g[:2].mean(0)).norm(dim=-1)
            q = int(dd.argmin())
            if dd[q] > 0.6:
                continue
            found += 1
            errs.append(float((_rigid(g, P[q, U_OURS]) - g).norm(dim=-1).mean()))
    if was:
        m.train()
    az = U["azure"]
    ok = torch.isfinite(az).all(-1).all(-1)
    aerr = [float((_rigid(U["truth"][k], az[k]) - U["truth"][k]).norm(dim=-1).mean()) for k in torch.nonzero(ok).flatten().tolist()]
    return dict(unipd_err=float(np.mean(errs)) * 1000 if errs else float("nan"), unipd_found=found / max(len(U["depth"]), 1),
                unipd_azure=float(np.mean(aerr)) * 1000 if aerr else float("nan"))


def sim_batches(sim, n_frames, seed):
    sim.reseed(seed)
    for _ in range(math.ceil(n_frames / 16)):
        x, targets, _ = sim.batch(16)
        yield x, targets


@torch.no_grad()
def evaluate(m, sim, n_frames=VAL_N, thr=0.5, seed=1234, batches=None):
    """Held-out poses, fixed scenes. Match predictions to people by pelvis distance (< 0.5 m)."""
    m.eval()
    tp = fp = fn = 0
    rel, root, absd, swap, zs, kid, relr = [], [], [], [], [], [], []
    vsum = vn = hsum = hn = 0.0
    kid_n = kid_tp = 0
    for x, targets in (batches if batches is not None else sim_batches(sim, n_frames, seed)):
        with torch.autocast("cuda", dtype=torch.float16):
            out = m(x)
        out = {k: v.float() for k, v in out.items()}
        for b, t in enumerate(targets):
            keep = out["score"][b].sigmoid() > thr
            p = {k: v[b][keep] for k, v in out.items()}
            if "ign" in t and bool(t["ign"].any()):  # ignored people: neither hits, misses nor false people
                ig = t["ign"]
                if keep.any():  # drop predictions on an ignored person (pelvis within 0.5 m)
                    Di = torch.cdist(out["root"][b][keep], t["root"][ig])
                    kk = keep.nonzero()[:, 0]
                    keep[kk[(Di < 0.5).any(1)]] = False
                    p = {kx: v[b][keep] for kx, v in out.items()}
                t = {kx: (v[~ig] if torch.is_tensor(v) and v.shape[:1] == ig.shape else v) for kx, v in t.items()}
            k, n = int(keep.sum()), len(t["root"])
            kid_n += int(t["child"].sum())
            if k == 0 or n == 0:
                fp += k
                fn += n
                continue
            D = torch.cdist(p["root"], t["root"])
            qi, ti = linear_sum_assignment(D.cpu().numpy())
            good = D[qi, ti] < 0.5
            qi, ti = torch.as_tensor(qi[good.cpu().numpy()]), torch.as_tensor(ti[good.cpu().numpy()])
            g = len(qi)
            tp += g
            kid_tp += int(t["child"][ti.to(t["child"].device)].sum()) if g else 0
            fp += k - g
            fn += n - g
            if g:
                pr, tr = p["rel3d"][qi], t["rel3d"][ti]
                e = (pr - tr).norm(dim=-1).mean(1)
                ef = (pr[:, FLIP] - tr).norm(dim=-1).mean(1)
                rel.append(e)
                vm = t["vis"][ti] > 0.5  # joints the sensor can see
                ej = (pr - tr).norm(dim=-1)
                vsum += float((ej * vm).sum())
                vn += float(vm.sum())
                hsum += float((ej * ~vm).sum())  # hidden or out of frame
                hn += float((~vm).sum())
                if "rel3d_reg" in p:  # old regression head, for comparison
                    relr.append((p["rel3d_reg"][qi] - tr).norm(dim=-1).mean(1))
                swap.append((ef < e).float())
                root.append((p["root"][qi] - t["root"][ti]).norm(dim=-1))
                absd.append((p["abs3d"][qi] - t["abs3d"][ti]).norm(dim=-1).mean(1))
                zs.append(t["root"][ti, 2])
                kid.append(t["child"][ti])
    m.train()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    cat = lambda a: torch.cat(a).cpu().numpy() if a else np.array([np.nan])
    rel, root, absd, swap, zs, kid, relr = map(cat, (rel, root, absd, swap, zs, kid, relr))
    far = zs >= 3.0
    kid = kid > 0.5  # an empty list became [nan] -> False
    return dict(prec=prec, rec=rec, f1=2 * prec * rec / max(prec + rec, 1e-9), mpjpe=rel.mean() * 1000,
                mpjpe_reg=relr.mean() * 1000, mpjpe_vis=vsum / max(vn, 1) * 1000, mpjpe_hid=hsum / max(hn, 1) * 1000,
                root=root.mean() * 1000, abs=absd.mean() * 1000, swap=swap.mean() * 100,
                mpjpe_3to5=(rel[far & (zs < 5)].mean() * 1000) if (far & (zs < 5)).any() else float("nan"),
                mpjpe_child=(rel[kid].mean() * 1000) if kid.any() else float("nan"),
                mpjpe_adult=(rel[~kid].mean() * 1000) if (~kid).any() else float("nan"),
                rec_child=kid_tp / kid_n if kid_n else float("nan"))


LEGS = list(range(9, 21))  # hips, knees, ankles, feet (big toe, small toe, heel)


@torch.no_grad()
def leg_check(m, L, thr=0.5, bs=8):
    """Held-out legs / jumps set (build_leg_test.py; one person per frame, kept on the CPU). Per person: leg joint
    error after aligning the pelvis, ankle + foot position error in camera space (are mid-air feet pulled down?),
    shin and thigh length vs truth. Grouped by mid-air (> 0.15 m), raised leg (thigh > 45 deg, on the floor), floor."""
    was = m.training
    m.eval()
    leg, allj, feet, shin, thigh, found = [], [], [], [], [], []
    for i in range(0, len(L["x"]), bs):
        x = L["x"][i:i + bs].to(dev).float()
        with torch.autocast("cuda", dtype=torch.float16):
            out = m(x)
        out = {k: v.float() for k, v in out.items()}
        for b in range(len(x)):
            t = {k: v.to(dev) for k, v in L["targets"][i + b].items()}
            sc = out["score"][b].sigmoid()
            d = (out["root"][b] - t["root"][0]).norm(dim=-1)
            ok = (sc > thr) & (d < 0.5)
            if not bool(ok.any()):
                found.append(0.0)
                for a in (leg, allj, feet, shin, thigh):
                    a.append(np.nan)
                continue
            q = int(torch.where(ok, d, torch.full_like(d, 9.0)).argmin())
            found.append(1.0)
            pr, tr = out["rel3d"][b, q], t["rel3d"][0]
            e = (pr - tr).norm(dim=-1)
            leg.append(float(e[LEGS].mean()))
            allj.append(float(e.mean()))
            feet.append(float((out["abs3d"][b, q, 13:21] - t["abs3d"][0, 13:21]).norm(dim=-1).mean()))
            bl = lambda a, j, k: (a[j] - a[k]).norm(dim=-1)
            shin.append(float(((bl(pr, 11, 13) + bl(pr, 12, 14)) / (bl(tr, 11, 13) + bl(tr, 12, 14))) - 1))
            thigh.append(float(((bl(pr, 9, 11) + bl(pr, 10, 12)) / (bl(tr, 9, 11) + bl(tr, 10, 12))) - 1))
    if was:
        m.train()
    leg, allj, feet, shin, thigh, found = map(np.array, (leg, allj, feet, shin, thigh, found))
    air, lift = L["tags"]["air"], L["tags"]["lift"]
    grp = dict(air=air > 0.15, raised=(air <= 0.15) & (lift > 45), floor=(air <= 0.15) & (lift <= 45))
    mm = lambda a, s=None: float(np.nanmean(a if s is None else a[s]) * 1000) if np.isfinite(a if s is None else a[s]).any() else float("nan")
    r = dict(leg_all=mm(leg), leg_mpjpe=mm(allj), leg_found=float(found.mean()),
             leg_shin=float(np.nanmean(shin) * 100), leg_thigh=float(np.nanmean(thigh) * 100))
    for k, s in grp.items():
        r["leg_" + k] = mm(leg, s)
        r["feet_" + k] = mm(feet, s)
    return r


BONES = [(0, 29), (29, 5), (29, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13),
         (10, 12), (12, 14), (13, 17), (13, 15), (14, 20), (14, 18)]


@torch.no_grad()
def write_preview(m, x, targets, path, step, thr=0.5):
    """Depth with labels (green) and predictions (red), plus a top-down view of where people stand."""
    import cv2
    m.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        out = m(x)
        raw = m(x, aux=True)[-1]  # same weights; gives the person embeddings and dense features for the heatmaps
    feat = m.last_feat
    m.train()
    hms = []
    for b in range(len(x)):  # every kept person's 30 joint maps, max over joints and people
        keep = out["score"][b].sigmoid() > thr
        hm = np.zeros((H_ := x.shape[2], x.shape[3]), np.float32)
        if keep.any():
            lg = m.kp.logits(feat[b], raw["h"][b][keep], raw["box"][b][keep]).float()
            p = lg.flatten(2).softmax(-1).view_as(lg)
            p = p / p.flatten(2).max(-1).values[..., None, None].clamp(min=1e-9)
            hm = F.interpolate(p.amax((0, 1))[None, None], size=(H_, x.shape[3]), mode="bilinear")[0, 0].cpu().numpy()
        hms.append(hm)
    out = {k: v.float().cpu() for k, v in out.items()}
    from model_depth import CX, CY, FX, FY, H, W
    tiles = []
    for b in range(len(x)):
        d = (x[b, 0].float().cpu().numpy() * 6)
        img = cv2.applyColorMap((np.clip(d / 6, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
        img[d == 0] = 0
        irv = (np.clip(x[b, 2].float().cpu().numpy() * 1.6 - 0.35, 0, 1) * 255).astype(np.uint8)
        irv = cv2.cvtColor(irv, cv2.COLOR_GRAY2BGR)
        top = np.full((H, 300, 3), 25, np.uint8)  # top view: x -3..3 m, z 0..7 m
        for zz in range(1, 7):
            yy = int(H - zz / 7 * H)
            cv2.line(top, (0, yy), (299, yy), (60, 60, 60), 1)
            cv2.putText(top, f"{zz}m", (2, yy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
        tv = lambda p: (int((p[0] + 3) / 6 * 300), int(H - p[2] / 7 * H))
        t = targets[b]
        for k, ch in zip(t["kp2d"].cpu().numpy(), t["child"].cpu().numpy()):
            for a, c in BONES:
                if k[a, 2] and k[c, 2]:
                    for im in (img, irv):
                        cv2.line(im, (int(k[a, 0] * W), int(k[a, 1] * H)), (int(k[c, 0] * W), int(k[c, 1] * H)),
                                 (80, 220, 80), 2)
            if ch and k[0, 2]:
                cv2.putText(irv, "child", (int(k[0, 0] * W) - 18, int(k[0, 1] * H) - 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (80, 220, 80), 1)
        for r in t["root"].cpu().numpy():
            cv2.circle(top, tv(r), 7, (80, 220, 80), 2)
        keep = out["score"][b].sigmoid() > thr
        hmv = cv2.applyColorMap((np.clip(hms[b], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        hmv = cv2.addWeighted(img, 0.45, hmv, 0.75, 0)  # heatmaps over the depth image
        vis_all = out["vis"][b][keep].numpy() if "vis" in out else np.ones((int(keep.sum()), 30))
        for a3, r, s, vv in zip(out["abs3d"][b][keep].numpy(), out["root"][b][keep].numpy(),
                                out["score"][b][keep].sigmoid().numpy(), vis_all):
            z = np.clip(a3[:, 2], 0.1, None)
            u, v = a3[:, 0] / z * FX + CX, a3[:, 1] / z * FY + CY
            for a, c in BONES:
                for im in (img, irv):
                    cv2.line(im, (int(u[a]), int(v[a])), (int(u[c]), int(v[c])), (60, 60, 255), 2)
            cv2.putText(img, f"{r[2]:.1f}m", (int(u[0]) - 15, int(v[0]) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (60, 60, 255), 1)
            cv2.circle(top, tv(r), 4, (60, 60, 255), -1)
            for jx in range(len(u)):  # filled dot = visible (sensor depth used), hollow = judged hidden
                cv2.circle(hmv, (int(u[jx]), int(v[jx])), 4, (255, 255, 255), -1 if vv[jx] > 0.5 else 1)
        cv2.putText(hmv, "heatmaps  (filled = visible, hollow = hidden)", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)
        tiles.append(np.concatenate([img, irv, hmv, top], 1))
    grid = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles) - 1, 2)], 0)
    grid = cv2.resize(grid, None, fx=0.34, fy=0.34, interpolation=cv2.INTER_AREA)
    cv2.putText(grid, f"step {step}  green = label, red = model", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)
    cv2.imwrite(path + ".tmp.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    os.replace(path + ".tmp.jpg", path)


def write_json(obj, path):
    import json
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def fmt(r):
    return (f"P {r['prec']:.3f} R {r['rec']:.3f} | MPJPE {r['mpjpe']:.1f} mm (3-5 m: {r['mpjpe_3to5']:.1f}, "
            f"old head {r.get('mpjpe_reg', float('nan')):.1f}) | "
            f"root {r['root']:.1f} mm | abs {r['abs']:.1f} mm | L/R swap {r['swap']:.1f}% | "
            f"children: MPJPE {r['mpjpe_child']:.1f} mm, recall {r['rec_child']:.3f}")


def main():
    # Cap PyTorch at a share of the card. Without a cap, on Windows the caching allocator grows past the 8 GB into
    # "shared GPU memory" (pinned system RAM, 5-6 GB seen), which starves RAM and makes training page to disk
    # (2.3 -> 4-5 s/step). With the cap it frees and reuses its own cache instead.
    frac = float(os.environ.get("GPU_FRAC", 0.9))
    if frac > 0 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
    tr, va = DepthSim("train"), DepthSim("val")
    tr.start_workers(int(os.environ.get("SCENE_WORKERS", 3)))  # rooms + furniture meshes built in other processes
    st = {k: (torch.tensor(a.mean(0), device=dev), torch.tensor(a.std(0) + 1e-6, device=dev))
          for k, a in (("pose", tr.pose), ("shape", tr.shape))}
    m = OneStageDepth(pretrained=True).to(dev)
    if int(os.environ.get("GRAD_CKPT", 1)):  # recompute backbone activations in backward: fits 8 GB with the new head
        m.backbone.set_grad_checkpointing(True)
    start = 0
    if os.environ.get("RESUME"):
        ck = torch.load(os.environ["RESUME"], map_location=dev)
        print(m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False), flush=True)
        start = ck.get("step", 0) if "model" in ck else 0
    elif os.environ.get("INIT"):  # warm start: weights only (new modules start fresh), new optimiser and schedule
        ck = torch.load(os.environ["INIT"], map_location=dev)
        r = m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
        print(f"INIT from {os.environ['INIT']}: new modules {sorted({k.split('.')[0] + '.' + k.split('.')[1] for k in r.missing_keys})}, "
              f"unused {len(r.unexpected_keys)}", flush=True)
    freeze = int(os.environ.get("FREEZE", 0))  # backbone learning rate 0 for the first FREEZE steps
    bb = [p for k, p in m.named_parameters() if k.startswith("backbone")]
    hd = [p for k, p in m.named_parameters() if not k.startswith("backbone")]
    global SRC_OFF
    SRC_OFF = torch.nn.Parameter(torch.zeros(3, NJ, 3, device=dev))  # label-source joint offsets (see correct_targets)
    if (os.environ.get("RESUME") or os.environ.get("INIT")) and isinstance(ck, dict) and "src_off" in ck:
        SRC_OFF.data.copy_(ck["src_off"].to(dev))
    opt = torch.optim.AdamW([dict(params=bb, lr=LR / 4), dict(params=hd, lr=LR),
                             dict(params=[SRC_OFF], lr=LR * 5, weight_decay=0.0)], weight_decay=0.05)
    warm = int(os.environ.get("WARMUP", 1000))
    cosine = lambda s: min(1, s / warm) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, [lambda s: cosine(s) * (s >= freeze) * min(1, (s - freeze + 1) / 500), cosine, cosine])
    scaler = torch.amp.GradScaler()
    if os.environ.get("RESUME") and "opt" in ck:
        opt.load_state_dict(ck["opt"])
        for _ in range(start):
            sched.step()
    if os.environ.get("RESUME") or os.environ.get("INIT"):  # the loaded checkpoint (model + optimiser) sat on the GPU
        del ck                                                # all run -> 8 GB card spilled to RAM, 2.5x slower steps
    torch.cuda.empty_cache()
    hist, best, run, t0 = [], float("inf"), [], time.time()
    # Live dashboard data (dashboard.html reads dash/metrics.json and dash/preview.jpg).
    os.makedirs("dash", exist_ok=True)
    va.reseed(999)
    # 64 fixed held-out frames, checked every LIVE_EVERY steps. Kept on the CPU (fp16) and moved to the GPU only for
    # the check: on the GPU they held ~1.5 GB all run, and a full 8 GB card makes Windows page GPU memory to RAM/disk.
    cpu_t = lambda t: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in t.items()}
    mini = []
    for _ in range(4):
        xb, tb = va.batch(16)[:2]
        mini.append((xb.half().cpu(), [cpu_t(t) for t in tb]))
        del xb, tb
    torch.cuda.empty_cache()
    gpu_t = lambda t: {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in t.items()}
    mini_gpu = lambda: ((xb.to(dev).float(), [gpu_t(t) for t in tb]) for xb, tb in mini)
    utest = None
    up = os.environ.get("UNIPD_TEST", (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_test.pt"))
    if os.path.exists(up):
        utest = torch.load(up, weights_only=False)
        print(f"real-world test: {len(utest['depth'])} UNIPD frames from {up}", flush=True)
    import viewer_real
    vreal = viewer_real.load()
    if vreal:
        print(f"real viewer clips: {len(vreal)} UNIPD takes, refreshed every {EVAL_EVERY} steps", flush=True)
    import viewer_real34
    vreal34 = torch.load(viewer_real34.OUT, weights_only=False) if os.path.exists(viewer_real34.OUT) else None
    if vreal34:
        print(f"unseen-people clips: {len(vreal34)} UNIPD takes (subjects 3-4, re-timed suit), every {EVAL_EVERY} steps", flush=True)
    legset = None
    lp = os.environ.get("LEG_TEST", os.path.join("data", "leg_test.pt"))
    if os.path.exists(lp):
        legset = torch.load(lp, weights_only=False)
        print(f"legs / jumps check: {len(legset['x'])} held-out frames from {lp}", flush=True)
    clean = lambda v: None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v
    dash = dict(total=STEPS, start=start, started=time.time(), train=[], quick=[], full=[], events=[])
    if legset is not None:
        dash["leg_base"] = {k: clean(float(v)) if isinstance(v, (int, float)) else v
                            for k, v in legset.get("base", {}).items()}
    if os.environ.get("RESUME") and os.path.exists("dash/metrics.json"):  # keep the chart history
        import json
        old = json.load(open("dash/metrics.json"))
        for k in ("train", "quick", "full", "events"):
            dash[k] = [r for r in old.get(k, []) if r.get("step", 0) <= start]
    if os.environ.get("EVENT"):
        dash["events"].append(dict(step=start, label=os.environ["EVENT"]))
    # Real Azure Kinect frames of an EMPTY office (chairs, table): every detection there is a false person.
    real_x = None
    rd = os.environ.get("REAL_EMPTY", os.path.join("..", "real_data", "azure_office_nfov", "extracted"))
    if os.path.exists(os.path.join(rd, "frames.npz")):
        import real_io
        D, IRr, _ = real_io.load(rd)
        ii = np.linspace(len(D) // 3, len(D) - 1, 8).astype(int)
        real_x = real_io.model_input(D[ii], IRr[ii]).to(dev)
        # background = per-pixel median of the first third (as captured at install time); test frames come after it
        Db = np.where(D[:len(D) // 3] > 0, D[:len(D) // 3], np.nan)
        bgr = np.nan_to_num(np.nanmedian(Db, 0)).astype(np.float32)
        real_xb = real_io.model_input(D[ii], IRr[ii], bg=bgr).to(dev)
        print(f"real empty-room check: {len(ii)} frames from {rd}", flush=True)
    rs = rt = None
    if REAL:  # real HA4M frames mixed into training, plus a held-out HA4M check on the dashboard
        import real_ha4m
        rs = real_ha4m.RealSet(REAL, dev)
        rng_real = np.random.default_rng(7)
        print(f"real training frames: {len(rs)} from {len(rs.seqs)} recordings, every {REAL_EVERY}-th batch", flush=True)
    if UNIPD_TRAIN:
        import real_unipd
        import viewer_real34
        rs = real_unipd.UnipdSet(dev, exclude=[t.split("__")[0] + "__" for t in viewer_real34.TAKES])  # viewer takes held out
        rng_real = np.random.default_rng(7)
        print(f"real UNIPD training frames: {len(rs)} from {len(rs.seqs)} takes, every {REAL_EVERY}-th batch", flush=True)
    if EGO:
        import egobody_set
        ego = egobody_set.EgoSet(dev)
        print(f"real EgoBody training frames: {len(ego)} from {len(ego.seqs)} recordings, {EGO_SHARE:.0%} of real batches", flush=True)
        rs = egobody_set.MixSet(ego, rs, EGO_SHARE) if rs is not None else ego
        rng_real = np.random.default_rng(7)
    if REAL_TEST and os.path.isdir(REAL_TEST):
        import real_ha4m
        rt = real_ha4m.RealSet(REAL_TEST, dev)
        rt_idx = np.linspace(0, len(rt) - 1, min(64, len(rt))).astype(int).tolist() if len(rt) else []
        print(f"held-out real check: {len(rt_idx)} frames from {rt.seqs}", flush=True)
    # fixed preview frames (dash_preview.py): the same six examples every update
    import dash_preview
    pool_, tr._pool = getattr(tr, "_pool", None), None  # render them in-process (forced scene types)
    try:
        pview = dash_preview.build_set(tr, va, legset, utest, rt, rt_idx if rt is not None else [], dev)
    except Exception as e:  # previews must never stop training
        print("preview set:", type(e).__name__, e, flush=True)
        pview = []
    tr._pool = pool_
    m.train()
    # The simulator builds the next batches in a background thread while the GPU trains on the current one.
    import queue
    import threading
    q_batches = queue.Queue(maxsize=2)

    def producer():
        while True:
            xb, tb, _ = tr.batch(BS, bg_p=BG_P)
            q_batches.put((xb, tb))

    if int(os.environ.get("PREFETCH", 0)):  # measured slower (Python GIL); scene workers are used instead
        threading.Thread(target=producer, daemon=True).start()
        next_batch = q_batches.get
    else:
        next_batch = lambda: tr.batch(BS, bg_p=BG_P)[:2]
    for step in range(start, STEPS):
        is_real = rs is not None and (int((step + 1) * REAL_FRAC) > int(step * REAL_FRAC) if REAL_FRAC
                                      else step % REAL_EVERY == REAL_EVERY - 1)
        try:
            x, targets = rs.batch(BS, rng_real) if is_real else next_batch()
            targets = correct_targets(targets)  # SMPL-X labels (sim and EgoBody) onto our joint definition
            with torch.autocast("cuda", dtype=torch.float16):
                outs = m(x, aux=True)
            losses = [real_set_loss(o, targets) if is_real else set_loss(o, targets, st) for o in outs]
            sel = losses[-1][1].get("sel")
            lk, ik = kp_loss(m, outs[-1], targets, sel, x) if sel is not None else (torch.zeros((), device=dev), {})
            loss = sum(l for l, _ in losses) + lk + 10.0 * SRC_OFF.pow(2).mean()  # offsets stay small (cm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            oom_streak = 0
            skipped = False
        except torch.OutOfMemoryError:
            # GPU_FRAC caps PyTorch below the card; a rare spike (other programs using the GPU too) skips this batch
            # instead of crashing the run (a crash loses everything since the last checkpoint)
            x = targets = outs = losses = loss = lk = None
            opt.zero_grad(set_to_none=True)
            scaler = torch.amp.GradScaler(init_scale=scaler.get_scale())  # in case unscale_ had already run
            torch.cuda.empty_cache()
            oom_skipped = locals().get("oom_skipped", 0) + 1
            oom_streak = locals().get("oom_streak", 0) + 1
            print(f"step {step + 1}: out of GPU memory, batch skipped ({oom_skipped} so far)", flush=True)
            if oom_streak > 20:
                raise
            skipped = True  # only this batch's update is lost: logging, evaluation and the checkpoint of this
            # step still run (a 'continue' here once skipped the step-5000 evaluation and checkpoint)
        sched.step()
        if not skipped:
            run.append([loss.item(), losses[-1][1].get("rel", np.nan), losses[-1][1].get("root", np.nan),
                        ik.get("sub_px", np.nan), losses[-1][1].get("real_err", np.nan)])
        if SMOKE and step + 1 - start >= SMOKE:
            print(f"smoke ok: {SMOKE} steps, {(time.time() - t0) / SMOKE:.2f} s/step, loss {np.mean([r[0] for r in run]):.3f}, "
                  f"peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            r = evaluate(m, va, n_frames=32)
            print("eval ok:", fmt(r), flush=True)
            if utest is not None:
                print("real-world test ok:", unipd_eval(m, utest), flush=True)
            if vreal:
                e = viewer_real.write(m, vreal, step + 1, dev)
                print("viewer clips ok:", [x["name"] for x in e[:3]], flush=True)
            if pview:
                dash_preview.write(m, pview, "dash/preview_smoke.jpg", step + 1, dev)
                print(f"preview ok: {len(pview)} frames -> dash/preview_smoke.jpg", flush=True)
            sys.exit(0)
        if step % 50 == 0:
            el = time.time() - t0
            eta = el / (step - start + 1) * (STEPS - step - 1) / 3600
            a = np.nanmean(run[-100:], 0)
            msg = (f"step {step + 1}/{STEPS} loss {a[0]:.3f} | train rel {a[1]:.0f} mm root {a[2]:.0f} mm | "
                   f"heatmap sub-cell {a[3]:.2f} px | " + (f"real frames vs {'suit' if UNIPD_TRAIN else 'Kinect SDK'} {a[4]:.0f} mm | " if rs else "") +
                   f"lr {sched.get_last_lr()[1]:.2e} | ETA {eta:.1f} h")
            print(msg, flush=True)
            open("progress_depth.txt", "w").write(msg + "\n")
        if (step + 1) % LIVE_EVERY == 0:
            a = np.nanmean(run[-LIVE_EVERY:], 0)
            el = time.time() - t0
            dash["train"].append(dict(step=step + 1, loss=clean(float(a[0])), rel=clean(float(a[1])),
                                      root=clean(float(a[2])), lr=sched.get_last_lr()[1],
                                      real_fit=clean(float(a[4]))))  # real UNIPD training frames: mm from the suit
            try:
                q = evaluate(m, None, batches=mini_gpu())
                if legset is not None:
                    q.update(leg_check(m, legset))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                m.train()
                print(f"step {step + 1}: out of GPU memory in the quick check, skipped", flush=True)
                q = {}
            if real_x is not None:
                m.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    sc = m(real_x)["score"].float().sigmoid()
                    scb = m(real_xb)["score"].float().sigmoid()
                m.train()
                q["real_fp"] = float((sc > 0.5).sum(1).float().mean())
                q["real_fp_max"] = float(sc.max())
                q["real_fp_bg"] = float((scb > 0.5).sum(1).float().mean())
            if rt is not None and rt_idx:
                q.update({k: v for k, v in real_check(m, rt, rt_idx).items() if v is not None})
            dash["quick"].append({"step": step + 1, **{k: clean(float(v)) for k, v in q.items()}})
            dash.update(step=step + 1, sec_per_step=el / (step + 1 - start), updated=time.time())
            # fresh held-out frames every update, drawn like the training scenes (scanned rooms, close range, ...)
            try:  # new example frames every update (same six kinds), rendered in-process
                pool_, tr._pool = getattr(tr, "_pool", None), None
                try:
                    pview = dash_preview.build_set(tr, va, legset, utest, rt, rt_idx if rt is not None else [], dev,
                                                   seed=step + 1)
                finally:
                    tr._pool = pool_
                if pview:
                    dash_preview.write(m, pview, "dash/preview.jpg", step + 1, dev)
            except Exception as e:
                print("preview:", type(e).__name__, e, flush=True)
            write_json(dash, "dash/metrics.json")
        if (step + 1) % EVAL_EVERY == 0 or step + 1 == STEPS:
            # checkpoint first, so an out-of-memory error in the evaluation cannot lose the progress
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step + 1, src_off=SRC_OFF.detach().cpu()), "depth_last.pt")
            try:
                r = evaluate(m, va)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                r = evaluate(m, va)
            if utest is not None:
                try:
                    r.update(unipd_eval(m, utest))
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
            if legset is not None:
                try:
                    r.update({k + "_full": v for k, v in leg_check(m, legset).items()})
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
            if vreal:  # real clips in the 3D viewer, re-run with this checkpoint (ours vs Azure on the same frames)
                try:
                    viewer_real.write(m, vreal, step + 1, dev)
                except Exception as e:
                    torch.cuda.empty_cache()
                    m.train()
                    print("viewer clips:", type(e).__name__, e, flush=True)
            if vreal34:  # unseen people (subjects 3-4 clips; in training only if UNIPD_TRAIN, then they are seen)
                try:
                    e34 = viewer_real.write(m, vreal34, step + 1, dev, prefix="real_unipd34_", label="NEW person")
                    oo = [x["ours_mm"] for x in e34 if x.get("ours_mm") is not None]
                    aa = [x["azure_mm"] for x in e34 if x.get("azure_mm") is not None]
                    r.update(p34_err=float(np.mean(oo)) if oo else float("nan"), p34_azure=float(np.mean(aa)) if aa else float("nan"))
                    for x in e34:
                        r["p34_" + x["seq"].split("real_unipd34_")[1].split("__")[0]] = x["ours_mm"] if x.get("ours_mm") is not None else float("nan")
                except Exception as e:
                    torch.cuda.empty_cache()
                    m.train()
                    print("unseen clips:", type(e).__name__, e, flush=True)
            r["step"] = step + 1
            hist.append(r)
            dash["full"].append({k: clean(float(v)) for k, v in r.items()})
            write_json(dash, "dash/metrics.json")
            print(f"EVAL step {step + 1}: {fmt(r)}", flush=True)
            score = r["abs"] / max(r["f1"], 1e-3)
            if score < best:
                best = score
                torch.save(m.state_dict(), "depth_best.pt")
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step + 1, src_off=SRC_OFF.detach().cpu()), "depth_last.pt")
            fig, ax = plt.subplots(1, 3, figsize=(15, 3))
            s = [h["step"] for h in hist]
            for k in ("mpjpe", "root", "abs"):
                ax[0].plot(s, [h[k] for h in hist], label=k)
            ax[0].set_title("val error (mm)")
            ax[0].legend()
            for k in ("prec", "rec"):
                ax[1].plot(s, [h[k] for h in hist], label=k)
            ax[1].set_title("detection")
            ax[1].legend()
            ax[2].plot(s, [h["swap"] for h in hist])
            ax[2].set_title("L/R swap %")
            fig.savefig("train_depth_curves.png", dpi=80)
            plt.close(fig)


if __name__ == "__main__":
    main()
