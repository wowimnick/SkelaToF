"""One-stage multi-person 3D body model for depth input (Femto Bolt / Azure Kinect NFOV, 640x576).

Input  (B, 2, 576, 640): channel 0 = depth / 6 m (0 = invalid), channel 1 = foreground = clip(background - depth, 0, 2 m) / 2
       (all zeros when no empty-room background is available).
Output per query: score, box, kp2d (30 body joints, normalised image coords), rel3d (30 x 3, metres, relative to the
       pelvis = mid-hips), root (pelvis u, v normalised and depth z in metres), abs3d (30 x 3, camera frame, metres,
       x right, y down, z forward), pose (204 MHR params, global part unused), shape (45).
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import math
import os

import torch
import torch.nn as nn
import timm

from layers import MLP, sine_pos_2d

H, W = 576, 640
# The 30 body joints taken from the 70 MHR keypoints: 0-20 head/arms/legs/feet, 41 right wrist, 62 left wrist, 63-69 extras.
BODY = list(range(21)) + [41] + list(range(62, 70))
NJ = len(BODY)
L_HIP, R_HIP = 9, 10  # positions inside BODY (same as the MHR index)
# Left/right swap inside BODY order (for flips and for the swap-rate metric).
_names = {0: "nose", 1: "l_eye", 2: "r_eye", 3: "l_ear", 4: "r_ear", 5: "l_sho", 6: "r_sho", 7: "l_elb", 8: "r_elb",
          9: "l_hip", 10: "r_hip", 11: "l_knee", 12: "r_knee", 13: "l_ank", 14: "r_ank", 15: "l_btoe", 16: "l_stoe",
          17: "l_heel", 18: "r_btoe", 19: "r_stoe", 20: "r_heel", 21: "r_wri", 22: "l_wri", 23: "l_olec", 24: "r_olec",
          25: "l_cub", 26: "r_cub", 27: "l_acr", 28: "r_acr", 29: "neck"}
_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 18), (16, 19), (17, 20), (21, 22),
          (23, 24), (25, 26), (27, 28)]
FLIP = list(range(NJ))
for a, b in _pairs:
    FLIP[a], FLIP[b] = b, a

# Femto Bolt NFOV unbinned depth intrinsics (approximate, Azure Kinect-like). Replace with the device calibration.
FX, FY, CX, CY = 504.0, 504.0, 320.0, 330.0


class Heads(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)
        self.box = MLP(d, d, 4)  # cx, cy, w, h in [0, 1]
        self.kp2d = MLP(d, d, NJ * 2)  # offsets from the box centre, in box sizes
        self.rel3d = MLP(d, d, NJ * 3)  # metres, relative to the pelvis
        self.root = MLP(d, d, 3)  # pelvis: du, dv (box sizes from box centre), log depth
        self.pose = MLP(d, d, 204)
        self.shape = nn.Linear(d, 45)
        nn.init.zeros_(self.root.net[-1].weight)
        with torch.no_grad():
            self.root.net[-1].bias.copy_(torch.tensor([0.0, 0.0, 1.25]))  # exp(1.25) = 3.5 m

    def forward(self, h, intr):
        B, Q, _ = h.shape
        box = self.box(h).sigmoid()
        c, s = box[..., :2], box[..., 2:]
        r = self.root(h)
        uv = c + r[..., :2] * s
        z = r[..., 2].clamp(-1, 2.5).exp()
        fx, fy, cx, cy = intr
        root = torch.stack([(uv[..., 0] * W - cx) / fx * z, (uv[..., 1] * H - cy) / fy * z, z], -1)
        rel = self.rel3d(h).view(B, Q, NJ, 3)
        return dict(
            score=self.score(h).squeeze(-1),
            box=box,
            kp2d=c[:, :, None] + self.kp2d(h).view(B, Q, NJ, 2) * s[:, :, None],
            rel3d=rel,
            root=root,
            abs3d=rel + root[:, :, None],
            pose=self.pose(h),
            shape=self.shape(h),
        )


ZMAX_IN = 6.0  # input channel 0 = depth / ZMAX_IN (must match depth_sim.ZMAX)
IR_LOG = math.log1p(30000)
IR_REF = 190.0  # per-frame IR normalisation target (median IR of valid-depth pixels)


def ir_input(ir, valid):
    """Model input channel 2 from raw active-IR counts (B, H, W): each frame is scaled so the median IR over pixels
    with valid depth is IR_REF, then log-compressed. Makes the model independent of the sensor's IR gain (a real
    Azure Kinect read ~4x darker than the first simulator; a Femto Bolt may differ again)."""
    out = torch.zeros_like(ir, dtype=torch.float32)
    for b in range(ir.shape[0]):
        m = valid[b] & (ir[b] > 0)
        ref = ir[b][m].float().median() if m.sum() > 100 else torch.tensor(IR_REF, device=ir.device)
        out[b] = torch.log1p(ir[b].float() * (IR_REF / ref.clamp(min=1.0)).clamp(0.05, 50)) / IR_LOG
    return out.clamp(0, 1)
STRIDE = 4  # heatmap cell = 4x4 input pixels; cell i is centred on pixel 4 i + 1.5
HH, HW = H // STRIDE, W // STRIDE


def readout(depth, u, v, zg, r=3, tol=0.25):
    """Sensor depth around each 2D joint. depth (H, W) metres (0 = invalid); u, v (...) normalised image coords;
    zg (...) depth guess. Mean of the valid pixels in a (2r+1)^2 window that lie within tol of the guess, so the
    surface of a person or object more than tol in front of (or behind) the joint is ignored.
    Returns (z, ok) with ok = at least 3 such pixels."""
    off = torch.arange(-r, r + 1, device=depth.device)
    px = (u * W).round().long()[..., None, None] + off[None, :]
    py = (v * H).round().long()[..., None, None] + off[:, None]
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    val = depth[py.clamp(0, H - 1), px.clamp(0, W - 1)]
    good = inb & (val > 0) & ((val - zg[..., None, None]).abs() < tol)
    n = good.sum((-1, -2))
    z = (val * good).sum((-1, -2)) / n.clamp(min=1)
    return z, n >= 3


def readout_nearer(depth, u, v, zg, front, r=3, tol=0.25):
    """Like readout, but also accepts surfaces up to `front` m NEARER the camera than the guess and takes the nearest
    one. Used for leg joints when readout finds nothing near the guess: a knee / foot raised TOWARD the camera sits
    ~0.3-0.5 m in front of where the regression (leg hanging) puts it, so the +-tol window missed the real surface
    and the leg was drawn hanging (held-out real jogs, knee toward the camera: 297 -> 126 mm, Azure 72)."""
    off = torch.arange(-r, r + 1, device=depth.device)
    px = (u * W).round().long()[..., None, None] + off[None, :]
    py = (v * H).round().long()[..., None, None] + off[:, None]
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    val = depth[py.clamp(0, H - 1), px.clamp(0, W - 1)]
    dz = val - zg[..., None, None]
    good = inb & (val > 0) & (dz < tol) & (dz > -front)
    zmin = torch.where(good, val, torch.full_like(val, 1e9)).amin((-1, -2), keepdim=True)
    good = good & (val < zmin + tol)
    n = good.sum((-1, -2))
    return (val * good).sum((-1, -2)) / n.clamp(min=1), n >= 3


LEG_NEARER = float(os.environ.get("LEG_NEARER", 0.5))  # m; 0 = off (see readout_nearer)
ARMS = [7, 8, 21, 22, 23, 24, 25, 26]  # elbows, wrists, olecranons, cubital
# Arms reaching towards the camera (squat with arms out, pointing): same nearer-surface fallback, but only for arm
# joints the regression already puts in front of the torso (shoulders + hips depth) by ARM_FRONT; without that gate it
# grabbed the legs / torso in bends and from behind. Held-out subj 1-2, all cameras, pose run step 6000: all 51.8 ->
# 50.3 mm, squat 67.4 -> 62.7, point 54.9 -> 52.6, throw 52.8 -> 50.7, bend / jog unchanged.
ARM_NEARER = int(os.environ.get("ARM_NEARER", 1))
ARM_FRONT = float(os.environ.get("ARM_FRONT", 0.0))  # m in front of the torso needed for arm joints
LEG_JOINTS = list(range(11, 21)) + (ARMS if ARM_NEARER else [])  # knees, ankles, toes, heels (+ arms: ARM_NEARER=1)


def decode(lg, win=2):
    """lg (n, J, HH, HW) heatmap logits -> u, v normalised image coords (n, J) and peak probability.
    Arg-max cell, refined by the probability-weighted mean over a (2 win + 1)^2 window around it."""
    n, J = lg.shape[:2]
    p = lg.float().flatten(2).softmax(-1)
    pk, idx = p.max(-1)
    iy, ix = idx // HW, idx % HW
    off = torch.arange(-win, win + 1, device=lg.device)
    yy, xx = torch.broadcast_tensors(iy[..., None, None] + off[:, None], ix[..., None, None] + off[None, :])
    inb = (yy >= 0) & (yy < HH) & (xx >= 0) & (xx < HW)
    w = p.gather(-1, (yy.clamp(0, HH - 1) * HW + xx.clamp(0, HW - 1)).flatten(-2)).view_as(yy) * inb
    w = w / w.sum((-1, -2), keepdim=True).clamp(min=1e-12)
    cy, cx = (w * yy).sum((-1, -2)), (w * xx).sum((-1, -2))
    return (cx * STRIDE + 1.5) / W, (cy * STRIDE + 1.5) / H, pk


class KeypointHead(nn.Module):
    """Per-person joint heatmaps at 1/4 resolution plus per-joint visibility and depth offset.

    A dense feature map (ViT tokens upsampled x4, plus a small CNN on the raw input for fine detail) is shared by all
    people. Each person query turns into 30 small 'filters' (one per joint) that are dotted with every pixel's
    features, plus terms on the pixel position relative to that person's box, so each person draws its own maps.
    """

    def __init__(self, nf, d, C=64):
        super().__init__()
        self.C = C
        gn = lambda c: nn.GroupNorm(8, c)
        self.neck = nn.Sequential(
            nn.Conv2d(nf, 128, 1), gn(128), nn.GELU(),
            nn.ConvTranspose2d(128, 128, 4, 2, 1), gn(128), nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), gn(64), nn.GELU())
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), gn(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), gn(64), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), gn(64), nn.GELU(), nn.Conv2d(64, C, 1))
        self.kern = MLP(d, d, NJ * (C + 5))  # C feature weights + 4 box-relative position weights + bias
        self.vd = MLP(d, d, NJ * 2)  # visibility logit, depth of the joint behind the visible surface (m)
        with torch.no_grad():
            self.vd.net[-1].bias.view(NJ, 2)[:, 1] = 0.06
        gy = (torch.arange(HH) * STRIDE + 1.5) / H
        gx = (torch.arange(HW) * STRIDE + 1.5) / W
        self.register_buffer("gy", gy, persistent=False)
        self.register_buffer("gx", gx, persistent=False)

    def features(self, tok, x):
        return self.fuse(torch.cat([self.neck(tok), self.stem(x)], 1))

    def logits(self, feat, h, box):
        """feat (C, HH, HW) of one image; h (n, d) person queries; box (n, 4) cx, cy, w, h -> (n, J, HH, HW)."""
        n = h.shape[0]
        k = self.kern(h).view(n, NJ, self.C + 5)
        rx = (self.gx[None] - box[:, :1]) / box[:, 2:3].clamp(min=0.02)  # (n, HW)
        ry = (self.gy[None] - box[:, 1:2]) / box[:, 3:4].clamp(min=0.02)  # (n, HH)
        lg = torch.einsum("njc,chw->njhw", k[..., :self.C], feat.to(k.dtype))
        lg = lg + k[..., self.C, None, None] * rx[:, None, None, :] + k[..., self.C + 1, None, None] * ry[:, None, :, None]
        lg = lg - (k[..., self.C + 2, None, None] ** 2) * (rx ** 2)[:, None, None, :] \
                - (k[..., self.C + 3, None, None] ** 2) * (ry ** 2)[:, None, :, None]
        return lg + k[..., self.C + 4, None, None]


FUSE_SOFT = int(os.environ.get("FUSE_SOFT", 1))  # 1: blend the two estimates by visibility instead of switching


def fuse(o, feat, head, x, intr):
    """Combine the regressed skeleton with heatmap 2D joints and sensor depth (inference). Works on one decoder
    output dict o (batched over B). Keeps the regression as rel3d_reg / abs3d_reg / root_reg."""
    fx, fy, cx, cy = intr
    B, Q = o["score"].shape
    ab = o["abs3d"]
    us, vs, zs, okk, vis = [], [], [], [], []
    for b in range(B):
        lg = head.logits(feat[b], o["h"][b], o["box"][b])
        u, v, _ = decode(lg)
        vd = head.vd(o["h"][b]).float().view(Q, NJ, 2)
        z, ok = readout(x[b, 0].float() * ZMAX_IN, u, v, ab[b, ..., 2].float())
        if LEG_NEARER > 0:  # leg joints with no surface near the guess: look nearer the camera (raised knee / foot)
            z1, ok1 = readout_nearer(x[b, 0].float() * ZMAX_IN, u, v, ab[b, ..., 2].float(), LEG_NEARER)
            # joint masks as constant tensors (no in-place index assignment: exports cleanly to ONNX / TensorRT)
            legm = torch.tensor([j in LEG_JOINTS for j in range(NJ)], device=ok.device)
            use = ~ok & ok1 & legm
            if ARM_NEARER:  # arms only when the regression already puts the joint clearly in front of the torso
                zab = ab[b, ..., 2].float()
                zt = (zab[:, 5:7].sum(-1, keepdim=True) + zab[:, 9:11].sum(-1, keepdim=True)) / 4  # shoulders + hips
                front = zab < zt - ARM_FRONT
                arm = torch.tensor([j in ARMS for j in range(NJ)], device=ok.device)
                use = use & (~arm | front)
            z, ok = torch.where(use, z1, z), ok | use
        us.append(u), vs.append(v), zs.append(z + vd[..., 1]), okk.append(ok), vis.append(vd[..., 0].sigmoid())
    u, v, zr, ok, vis = map(torch.stack, (us, vs, zs, okk, vis))
    kr = o["kp2d"].float()
    inside = (kr[..., 0] > 0) & (kr[..., 0] < 1) & (kr[..., 1] > 0) & (kr[..., 1] < 1)
    # trust a heatmap peak only near where the regression puts the joint (guards against a peak on someone else)
    bs = o["box"][..., 2:].float().clamp(min=0.02)[:, :, None]
    near = (((torch.stack([u, v], -1) - kr) / bs) ** 2).sum(-1) < 0.35 ** 2
    inside = inside & near
    # Only joints judged visible (with a usable sensor reading) take the heatmap pixel + sensor depth. For hidden
    # joints the regression is better than the heatmap's guess (measured: 254 vs 269 mm at step 2000).
    a = torch.stack([(u * W - cx) / fx * zr, (v * H - cy) / fy * zr, zr], -1)
    if FUSE_SOFT:
        # weight of the sensor-depth estimate: 0 below vis 0.35, 1 above 0.65, smooth in between, so a joint whose
        # visibility hovers near 0.5 moves smoothly instead of jumping between the two estimates frame to frame
        t = ((vis - 0.35) / 0.3).clamp(0, 1)
        w = (t * t * (3 - 2 * t)) * (inside & ok)
        a = w[..., None] * a + (1 - w[..., None]) * ab.float()
        inside = inside & ok & (vis > 0.5)
    else:
        use = inside & ok & (vis > 0.5)
        w = use.float()
        a = torch.where(use[..., None], a, ab.float())
        inside = use
    root = (a[:, :, L_HIP] + a[:, :, R_HIP]) / 2
    o = dict(o)
    o.update(abs3d_reg=ab, rel3d_reg=o["rel3d"], root_reg=o["root"], abs3d=a, root=root, rel3d=a - root[:, :, None],
             kp2d=torch.where(inside[..., None], torch.stack([u, v], -1), kr), vis=vis, w_sensor=w)
    o.pop("h")
    return o


class OneStageDepth(nn.Module):
    def __init__(self, backbone="vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=False, img_size=(H, W),
                 in_chans=3, d=256, queries=8, layers=3):
        super().__init__()
        # timm adapts the RGB patch embedding to in_chans when loading pretrained weights.
        self.backbone = timm.create_model(backbone, pretrained=pretrained, img_size=img_size, in_chans=in_chans,
                                          num_classes=0)
        ps = self.backbone.patch_embed.patch_size[0]
        nf = self.backbone.num_features
        self.grid = (img_size[0] // ps, img_size[1] // ps)
        self.proj = nn.Sequential(nn.Linear(nf, d), nn.LayerNorm(d))
        self.q = nn.Embedding(queries, d)
        self.layers = nn.ModuleList(
            [nn.TransformerDecoderLayer(d, 8, 4 * d, 0.0, batch_first=True, norm_first=True) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d)
        self.heads = Heads(d)
        self.hm = nn.Sequential(  # training-only heatmap aux head
            nn.ConvTranspose2d(nf, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.GELU(), nn.Conv2d(128, NJ, 1)
        )
        self.last_hm = None  # old stride-8 auxiliary heatmaps (kept for loading older checkpoints, no longer used)
        self.kp = KeypointHead(nf, d)
        self.last_feat = None
        self.register_buffer("pos", sine_pos_2d(*self.grid, d), persistent=False)
        self.register_buffer("intr", torch.tensor([FX, FY, CX, CY]))
        nn.init.constant_(self.heads.score.bias, -2.0)

    def forward(self, x, aux=False):
        """aux=True (training): list of per-decoder-layer outputs; the last also carries the person embeddings 'h',
        and the dense features are left in self.last_feat. aux=False (inference): one dict with the fused skeleton."""
        f = self.backbone.forward_features(x)[:, self.backbone.num_prefix_tokens:]
        tok = f.transpose(1, 2).reshape(f.shape[0], -1, *self.grid)
        if self.training and torch.is_grad_enabled():  # recompute in backward instead of storing (saves ~1.5 GB)
            from torch.utils.checkpoint import checkpoint
            feat = checkpoint(self.kp.features, tok, x, use_reentrant=False)
        else:
            feat = self.kp.features(tok, x)
        mem = self.proj(f) + self.pos.to(f.dtype)
        h = self.q.weight[None].expand(x.shape[0], -1, -1)
        outs = []
        for i, layer in enumerate(self.layers):
            h = layer(h, mem)
            if aux or i == len(self.layers) - 1:
                hn = self.norm(h)
                outs.append(self.heads(hn, self.intr))
        outs[-1]["h"] = hn
        if aux:
            self.last_feat = feat
            return outs
        return fuse(outs[-1], feat, self.kp, x, self.intr.tolist())
