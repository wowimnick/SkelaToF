r"""Temporal network: cleans one tracked person's per-frame skeletons from the frame model (OneStageDepth) using the
last WIN frames. Causal (only past and current frames): no added latency for the Unity rigs.

Works in a gravity-aligned frame built from the fixed camera's pose (floor plane): y up, floor at y = 0, x/z horizontal,
so floor contact, ballistic flight and the camera's viewing direction are explicit.

Input per frame (TemporalNet.IN = 125): 30 joints from the frame model relative to the anchor (horizontal position of
the window's last pelvis; height kept: floor = 0), their visibility (frame model's vis head), present flag (person
found in that frame), camera position relative to the anchor, frame gap.
Output per frame: 30 joints (as a correction of the input, gaps filled from the last seen frame), foot contact (2).

Training data (no rendering needed): AMASS 30 fps sequences (prep_amass_seq.py) passed through a NOISE MODEL of the
frame model's errors, calibrated to what we measure on it: slowly drifting per-joint bias, frame-to-frame jitter
(larger on hidden joints), depth offset along the camera ray, squished limbs, left/right swaps, a foot or wrist
snapping onto the other limb, legs pulled towards the floor in mid-air, scale error, missed frames.
Losses: joints (last frame weighted most: that is what is used live), velocity, acceleration, bone length constant over
the window, foot contact, feet not below the floor, contact feet not sliding.

Evaluation on REAL sequences: the frame model's actual outputs on held-out UNIPD clips (subjects 1-2), see eval_real.

usage: python temporal_net.py train   (env: STEPS, DEV=cpu|cuda, BS, OUT=temporal_net.pt)
       python temporal_net.py eval-real temporal.pt depth_ckpt.pt
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_depth import FLIP

WIN = 48
NJ = 30
SEQ = (_os.environ.get("KJT_DATA", "kjt_data") + r"\amass_seq30.npz")
FEET = [13, 14, 15, 16, 17, 18, 19, 20]  # ankles, toes, heels
L_FOOT, R_FOOT = [13, 15, 16, 17], [14, 18, 19, 20]
BONES = [(9, 11), (11, 13), (10, 12), (12, 14), (5, 7), (7, 22), (6, 8), (8, 21), (9, 10), (5, 6), (5, 9), (6, 10),
         (13, 15), (14, 18), (13, 17), (14, 20), (29, 0)]
LEGS_L, LEGS_R = [11, 13, 15, 16, 17], [12, 14, 18, 19, 20]
ARMS_L, ARMS_R = [7, 22, 23, 25], [8, 21, 24, 26]


class TemporalNet(nn.Module):
    IN = NJ * 3 + NJ + 1 + 3 + 1

    def __init__(self, d=256, layers=4, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(self.IN, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(WIN, d))
        nn.init.normal_(self.pos, std=0.02)
        L = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(L, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.joints = nn.Linear(d, NJ * 3)
        self.contact = nn.Linear(d, 2)
        nn.init.zeros_(self.joints.weight)
        nn.init.zeros_(self.joints.bias)
        self.register_buffer("mask", torch.triu(torch.full((WIN, WIN), float("-inf")), 1))

    def forward(self, x, filled):
        """x (B, T, IN), filled (B, T, 30, 3) gap-filled input joints (anchor frame) -> joints (B, T, 30, 3), contact logits"""
        B, T, _ = x.shape
        h = self.inp(x) + self.pos[-T:]
        h = self.norm(self.enc(h, mask=self.mask[:T, :T], is_causal=True))
        return filled + self.joints(h).view(B, T, NJ, 3), self.contact(h)


# --------------------------------------------------------------------------------------------------------------------
# Inputs


def make_input(P, vis, present, cam, gap):
    """P (B, T, 30, 3) gravity frame (may hold NaN where not present), vis (B, T, 30), present (B, T) bool,
    cam (B, 3) camera position (gravity frame), gap (B, T) frame gaps -> x, filled, anchor (B, 3)"""
    B, T = present.shape
    P = np.where(present[..., None, None], P, np.nan)
    filled = P.copy()
    for t in range(1, T):  # hold the last seen pose through missed frames
        miss = ~present[:, t]
        filled[miss, t] = filled[miss, t - 1]
    first = np.argmax(present, 1)  # frames before the first detection: the first seen pose
    for b in range(B):
        filled[b, :first[b]] = filled[b, first[b]]
    filled = np.nan_to_num(filled)
    anchor = (filled[:, -1, 9] + filled[:, -1, 10]) / 2
    anchor[:, 1] = 0
    filled = filled - anchor[:, None, None]
    x = np.concatenate([filled.reshape(B, T, -1), np.where(present[..., None], vis, 0), present[..., None],
                        np.repeat((cam - anchor)[:, None] / 5, T, 1), gap[..., None] / 3], -1).astype(np.float32)
    return x, filled.astype(np.float32), anchor


# --------------------------------------------------------------------------------------------------------------------
# Noise model of the frame model's errors (all lengths metres, rates per second at 30 fps)


def ou(rng, B, T, sd, tau, shape=()):
    """Ornstein-Uhlenbeck noise (B, T, *shape) with stationary sd and time constant tau (s)"""
    a = math.exp(-1 / (30 * tau))
    z = rng.normal(0, sd, (B, T) + shape)
    out = np.empty_like(z)
    out[:, 0] = z[:, 0]
    for t in range(1, T):
        out[:, t] = a * out[:, t - 1] + math.sqrt(1 - a * a) * z[:, t]
    return out


def events(rng, B, T, rate, lo, hi):
    """(B, T) bool masks of random events: Poisson starts at `rate` per second, lasting lo..hi frames"""
    m = np.zeros((B, T), bool)
    n = rng.poisson(rate * T / 30, B)
    for b in range(B):
        for _ in range(n[b]):
            s = rng.integers(-hi, T)
            m[b, max(s, 0):max(s + rng.integers(lo, hi + 1), 0)] = True
    return m


def corrupt(G, cam, rng, level=1.0):
    """G (B, T, 30, 3) truth, gravity frame; cam (B, 3) -> P (frame-model-like output), vis (B, T, 30), present"""
    B, T = G.shape[:2]
    P = G.copy()
    pel = (G[:, :, 9] + G[:, :, 10]) / 2
    ray = pel - cam[:, None]
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    # hidden joints: on the far side of the body from the camera
    depth_side = np.einsum("btjk,btk->btj", G - pel[:, :, None], ray)
    hidden = depth_side > rng.uniform(0.03, 0.1, (B, 1, 1))
    lv = level * rng.uniform(0.5, 1.5, (B, 1, 1, 1))
    # calibrated on the step-16000 frame model's real outputs (temporal_real.py stats): errors persist (residual
    # correlation 0.71 between frames 0.2 s apart -> mostly slow bias, little white jitter); per-joint size: hips
    # smallest, wrists largest; whole-person depth error along the ray sd ~24 mm; leg length sd ~3%
    jsd = JSD[None, None, :, None]
    sd_b = np.where(hidden, 0.030, 0.020)[..., None] * jsd
    P += (ou(rng, B, T, 1.0, rng.uniform(0.3, 1.2), (NJ, 3)) * sd_b + rng.normal(0, 0.010, (B, 1, NJ, 3)) * jsd) * lv  # drifting bias
    P += rng.normal(0, 1, (B, T, NJ, 3)) * np.where(hidden, 0.014, 0.007)[..., None] * jsd * lv  # jitter
    P += ray[:, :, None] * (ou(rng, B, T, 0.022, 0.8)[..., None, None] + rng.normal(0, 0.006, (B, T, 1, 1))) * lv  # depth error
    s = 1 + rng.normal(0, 0.03, (B, 1, 1, 1))  # body scale error (bone lengths)
    P = pel[:, :, None] + (P - pel[:, :, None]) * s
    # mid-air: legs pulled towards the floor / shortened
    air = np.clip(G[:, :, FEET, 1].min(-1) - 0.05, 0, None)
    k = rng.uniform(0.0, 0.3, (B, 1)) * (rng.random((B, 1)) < 0.6)  # real: lowest foot 22 vs 24 cm in mid-air
    for j in LEGS_L + LEGS_R:
        P[:, :, j, 1] -= air * k * (0.5 if j in (11, 12) else 1.0)
    # under-lifted legs: the frame model pulls a bent / raised leg towards hanging straight down (held-out jogging:
    # knee-height swing 71 vs 75-116 mm in truth); the temporal net must learn to restore the lift
    if LIFT_SHRINK > 0:
        f = np.where(rng.random((B, 1)) < 0.7, rng.uniform(1 - LIFT_SHRINK, 1.0, (B, 1)), 1.0)[..., None]
        f = np.clip(f + ou(rng, B, T, 0.05, 0.5)[..., None], 0.4, 1.0)
        down = np.array([0, -1, 0], np.float32)
        for chain, hip in (([11, 13, 15, 16, 17], 9), ([12, 14, 18, 19, 20], 10)):
            h = P[:, :, hip]
            for j in chain:
                v = P[:, :, j] - h
                n = down * np.linalg.norm(v, axis=-1, keepdims=True)
                P[:, :, j] = h + n + f * (v - n)
    # squished limbs: shrink a leg or arm chain towards its root
    for chain, root in ((LEGS_L, 9), (LEGS_R, 10), (ARMS_L, 5), (ARMS_R, 6)):
        e = events(rng, B, T, 0.15 * level, 3, 15)
        f = rng.uniform(0.55, 0.9, (B, 1))
        for j in chain:
            P[:, :, j] = np.where(e[..., None], P[:, :, root] + (P[:, :, j] - P[:, :, root]) * f[..., None], P[:, :, j])
    # left / right swaps (legs, arms, or the whole body)
    for grp in ((LEGS_L, LEGS_R), (ARMS_L, ARMS_R)):
        e = events(rng, B, T, 0.08 * level, 2, 12)
        for a, b in zip(*grp):
            pa, pb = P[:, :, a].copy(), P[:, :, b].copy()
            P[:, :, a] = np.where(e[..., None], pb, pa)
            P[:, :, b] = np.where(e[..., None], pa, pb)
    # the lifted foot given to the wrong leg: real swaps happen while one foot is raised (jogging, high knees, kicks),
    # ~7-11% of such frames on real people
    lifted = np.abs(G[:, :, 13, 1] - G[:, :, 14, 1]) >= 0.08
    e = events(rng, B, T, SWAP_LIFT * level, 2, 8) & lifted
    for a, b in zip(LEGS_L, LEGS_R):
        pa, pb = P[:, :, a].copy(), P[:, :, b].copy()
        P[:, :, a] = np.where(e[..., None], pb, pa)
        P[:, :, b] = np.where(e[..., None], pa, pb)
    # a foot / wrist snapping onto the other limb
    for a, b in ((13, 14), (15, 18), (22, 21), (14, 13), (18, 15), (21, 22)):
        e = events(rng, B, T, 0.06 * level, 1, 6)
        P[:, :, a] = np.where(e[..., None], P[:, :, b] + rng.normal(0, 0.03, (B, T, 3)), P[:, :, a])
    # outlier frames
    e = rng.random((B, T, NJ)) < 0.004 * level
    P[e] += rng.normal(0, 0.25, (int(e.sum()), 3))
    vis = np.clip(np.where(hidden, 0.2, 0.85) + rng.normal(0, 0.15, (B, T, NJ)), 0, 1).astype(np.float32)
    present = ~events(rng, B, T, 0.3 * level, 1, 8) & (rng.random((B, T)) > 0.02 * level)
    present[:, -1] |= rng.random(B) < 0.9  # mostly the person is seen in the current frame
    return P.astype(np.float32), vis, present


# per-joint error scale (real per-joint error / mean): hips 0.35, shoulders 0.8, knees 1.1, ankles 1.2, elbows 1.0,
# wrists 1.7; head and feet as their neighbours
FAST_W = float(os.environ.get("FAST_W", 0.0))
ENERGY_W = float(os.environ.get("ENERGY_W", 0.0))
LIFT_SHRINK = float(os.environ.get("LIFT_SHRINK", 0.0))  # max under-lift of legs (0 = off)
SWAP_LIFT = float(os.environ.get("SWAP_LIFT", 0.7))  # lifted-foot swap events per second (only count while lifted)
LEVEL = tuple(float(v) for v in os.environ.get("LEVEL", "0.5,1.5").split(","))  # training noise level range
JSD = np.ones(NJ, np.float32)
JSD[[9, 10]] = 0.35
JSD[[5, 6, 27, 28, 29]] = 0.8
JSD[[11, 12]] = 1.1
JSD[[13, 14, 15, 16, 17, 18, 19, 20]] = 1.2
JSD[[21, 22]] = 1.7


class SeqData:
    def __init__(self, split="train"):
        z = np.load(SEQ)
        self.J = z["J"]
        st, ln, clip = z["start"], z["length"], z["clip"]
        # hold out every 20th clip for validation
        sel = (np.arange(len(st)) % 20 == 0) if split == "val" else (np.arange(len(st)) % 20 != 0)
        self.st, self.ln = st[sel], ln[sel]
        self.cdf = np.cumsum(self.ln - WIN)
        # FAST_W: windows ending in fast motion (feet or wrists moving fast: jogging, running, high knees, arm swings)
        # are drawn (1 + FAST_W) times as often, so fast rhythmic motion is not treated as rare / as noise
        self.ends = None
        if FAST_W > 0:
            J = self.J
            sp = np.zeros(len(J), np.float32)
            sp[1:] = np.linalg.norm(J[1:, [13, 14, 21, 22]] - J[:-1, [13, 14, 21, 22]], axis=-1).max(-1) * 30
            sp = np.convolve(sp, np.ones(9) / 9, "same")  # motion around the frame, not one spike
            ends, w = [], []
            for a, n in zip(self.st, self.ln):
                e = np.arange(a + WIN - 1, a + n)
                ends.append(e)
                w.append(1 + FAST_W * np.clip(sp[e] / 1.5, 0, 1))
            self.ends = np.concatenate(ends)
            self.wcdf = np.cumsum(np.concatenate(w))
            fast = sp[self.ends] > 1.0
            print(f"fast-motion weighting: {fast.mean():.0%} of windows -> "
                  f"{np.concatenate(w)[fast].sum() / self.wcdf[-1]:.0%} of draws", flush=True)

    def batch(self, B, rng, level=1.0):
        G = np.empty((B, WIN, NJ, 3), np.float32)
        for b in range(B):
            if self.ends is not None:
                s = int(self.ends[min(int(np.searchsorted(self.wcdf, rng.random() * self.wcdf[-1])), len(self.ends) - 1)]) - WIN + 1
            else:
                c = min(int(np.searchsorted(self.cdf, rng.random() * self.cdf[-1])), len(self.st) - 1)
                s = self.st[c] + rng.integers(0, self.ln[c] - WIN)
            g = self.J[s:s + WIN].astype(np.float32)
            th = rng.uniform(-np.pi, np.pi)  # random heading and position on the floor
            R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]], np.float32)
            g = g @ R.T
            if rng.random() < 0.5:
                g = g[:, FLIP] * np.array([-1, 1, 1], np.float32)
            G[b] = g - np.array([g[-1, 9:11, 0].mean(), 0, g[-1, 9:11, 2].mean()]) + np.array(
                [rng.uniform(-1.5, 1.5), 0, rng.uniform(-1, 1)])
        # fixed camera 2-6 m in front of the person, 0.8-2.6 m up
        az = rng.uniform(-np.pi, np.pi, B)
        dist = rng.uniform(2, 6, B)
        cam = np.stack([np.sin(az) * dist, rng.uniform(0.8, 2.6, B), np.cos(az) * dist], -1).astype(np.float32)
        P, vis, present = corrupt(G, cam, rng, level)
        gap = np.ones((B, WIN), np.float32)
        return G, P, vis, present, cam, gap


# --------------------------------------------------------------------------------------------------------------------
# Losses


def contact_truth(G):
    """(B, T, 30, 3) -> (B, T, 2) left / right foot on the floor (low and slow)"""
    out = []
    for f in (L_FOOT, R_FOOT):
        y = G[:, :, f, 1].min(-1)
        v = np.zeros_like(y)
        v[:, 1:] = np.linalg.norm(G[:, 1:, f] - G[:, :-1, f], axis=-1).max(-1) * 30
        v[:, 0] = v[:, 1]
        out.append((y < 0.06) & (v < 0.5))
    return np.stack(out, -1).astype(np.float32)


LEG_W = float(os.environ.get("LEG_W", 1.5))  # knees, ankles, feet count this much more (as in the frame model)
JW = torch.ones(NJ)
JW[11:21] = LEG_W
JW = JW / JW.mean()


def time_w(T, dev):
    w = torch.linspace(0.3, 1.0, T, device=dev) ** 2
    w = w / w.mean()
    w[-1] *= 3  # the current frame (used live)
    return w


def losses(out, cl, G, C):
    """out (B, T, 30, 3) anchor frame, cl contact logits, G truth (anchor frame), C contact truth"""
    B, T = out.shape[:2]
    w = time_w(T, out.device)
    e = (out - G).norm(dim=-1)  # (B, T, 30)
    l_j = ((e * JW.to(out.device)).mean(-1) * w).mean()
    v_o, v_g = out[:, 1:] - out[:, :-1], G[:, 1:] - G[:, :-1]
    l_v = (v_o - v_g).norm(dim=-1).mean() * 3
    a_o, a_g = v_o[:, 1:] - v_o[:, :-1], v_g[:, 1:] - v_g[:, :-1]
    l_a = (a_o - a_g).norm(dim=-1).mean() * 3
    bl = torch.stack([(out[:, :, a] - out[:, :, b]).norm(dim=-1) for a, b in BONES], -1)  # (B, T, nb)
    bg = torch.stack([(G[:, :, a] - G[:, :, b]).norm(dim=-1) for a, b in BONES], -1)
    l_b = (bl - bg).abs().mean() + bl[:, T // 2:].std(1).mean()
    l_c = F.binary_cross_entropy_with_logits(cl, C)
    l_floor = F.relu(-out[:, :, FEET, 1]).mean() * 5
    slide = torch.stack([v_o[:, :, f].norm(dim=-1).max(-1).values for f in (L_FOOT, R_FOOT)], -1)  # (B, T-1, 2)
    l_slide = (slide * C[:, 1:]).mean() * 3
    # motion size: over the second half of the window, how much each joint moves frame to frame must match the truth
    # (a per-frame position loss alone rewards shrinking uncertain fast motion towards its average)
    h = T // 2
    l_e = ((v_o[:, h:].norm(dim=-1).mean(1) - v_g[:, h:].norm(dim=-1).mean(1)).abs() * JW.to(out.device)).mean()
    tot = l_j + l_v + l_a + l_b + 0.1 * l_c + l_floor + l_slide + ENERGY_W * l_e
    return tot, dict(mpjpe=float(e.detach().mean()) * 1000, last=float(e[:, -1].detach().mean()) * 1000)


def real_losses(out, G, M):
    """real windows: out (B, T, 30, 3), G suit truth (anchor frame, NaN-free), M (B, T, 30) joints with reliable truth.
    Joint position + velocity over the supervised joints only (frames are 0.2 s apart)."""
    w = time_w(out.shape[1], out.device)
    Mf = M.float()
    jw = JW.to(out.device)
    e = (out - G).norm(dim=-1)
    l_j = ((e * Mf * jw).sum(-1) / (Mf * jw).sum(-1).clamp(min=1) * w).mean()
    mv = Mf[:, 1:] * Mf[:, :-1]
    dv = ((out[:, 1:] - out[:, :-1]) - (G[:, 1:] - G[:, :-1])).norm(dim=-1)
    l_v = (dv * mv).sum() / mv.sum().clamp(min=1)
    last = (e[:, -1] * Mf[:, -1]).sum() / Mf[:, -1].sum().clamp(min=1)
    return l_j + l_v, float(last.detach()) * 1000


class RealSeqData:
    """the frame model's real outputs + suit truth on UNIPD training takes (temporal_real.py), 5 fps (gap 6 frames)"""

    def __init__(self, split="train"):
        from temporal_real import OUT, SUP
        C = torch.load(OUT, weights_only=False)
        val = lambda n: n.startswith("sbj12")  # one subject held out for the real validation number
        self.takes = [t for t in C["takes"] if (val(t["name"]) == (split == "val")) and t["pres"].sum() >= 8]
        self.sup = np.array(SUP)
        self.frame_step = C["frame_step"]
        n = np.array([len(t["P"]) for t in self.takes], float)
        self.p = n / n.sum()

    def batch(self, B, rng):
        P = np.full((B, WIN, NJ, 3), np.nan, np.float32)
        V = np.zeros((B, WIN, NJ), np.float32)
        pres = np.zeros((B, WIN), bool)
        G = np.zeros((B, WIN, NJ, 3), np.float32)
        M = np.zeros((B, WIN, NJ), bool)
        cam = np.zeros((B, 3), np.float32)
        for b in range(B):
            while True:
                tk = self.takes[rng.choice(len(self.takes), p=self.p)]
                n = len(tk["P"])
                e = int(rng.integers(min(7, n - 1), n))
                if tk["pres"][e]:
                    break
            s = e - WIN + 1
            src = np.arange(max(s, 0), e + 1)
            dst = src - s
            P[b, dst], V[b, dst], pres[b, dst] = tk["P"][src], tk["V"][src], tk["pres"][src]
            g = tk["G"][src]
            ok = np.isfinite(g).all((1, 2))
            G[b, dst] = np.nan_to_num(g)
            mm = np.zeros((len(src), NJ), bool)
            mm[:, self.sup] = tk["jm"][src] & ok[:, None]
            M[b, dst] = mm
            cam[b] = tk["cam"]
            # augmentation: random heading about the vertical axis (camera moves with the person) and mirror
            th = rng.uniform(-np.pi, np.pi)
            R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]], np.float32)
            P[b], G[b], cam[b] = P[b] @ R.T, G[b] @ R.T, R @ cam[b]
            if rng.random() < 0.5:
                fl = np.array([-1, 1, 1], np.float32)
                P[b], G[b], V[b], M[b] = P[b][:, FLIP] * fl, G[b][:, FLIP] * fl, V[b][:, FLIP], M[b][:, FLIP]
                cam[b] = cam[b] * fl
        gap = np.full((B, WIN), 6.0, np.float32)
        return G, P, V, pres, cam, gap, M


def to_t(*a, dev):
    return [torch.as_tensor(x, device=dev) for x in a]


# --------------------------------------------------------------------------------------------------------------------


def train():
    dev = os.environ.get("DEV", "cpu")
    steps, BS = int(os.environ.get("STEPS", 30000)), int(os.environ.get("BS", 64))
    out_path = os.environ.get("OUT", "temporal_net.pt")
    torch.set_num_threads(int(os.environ.get("THREADS", 6)))
    tr, va = SeqData("train"), SeqData("val")
    net = TemporalNet().to(dev)
    print(f"temporal net {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M params, {len(tr.st)} train clips, "
          f"{tr.cdf[-1] / 30 / 3600:.1f} h of motion", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng, vrng = np.random.default_rng(0), np.random.default_rng(123)
    vb = [va.batch(BS, vrng) for _ in range(8)]  # fixed validation batches
    t0, run, run_r = time.time(), [], []
    REAL_W, RBS = float(os.environ.get("REAL_W", 1.0)), int(os.environ.get("RBS", 32))
    rtr = rva = None
    if REAL_W > 0:
        rtr, rva = RealSeqData("train"), RealSeqData("val")
        print(f"real windows: {len(rtr.takes)} train / {len(rva.takes)} val takes (frame model step {rtr.frame_step}), "
              f"weight {REAL_W}", flush=True)
        rvb = [rva.batch(RBS, np.random.default_rng(7 + i)) for i in range(8)]
    log = open("temporal_net_train.log", "a")
    for step in range(steps):
        G, P, vis, present, cam, gap = tr.batch(BS, rng, level=rng.uniform(*LEVEL))
        x, filled, anchor = make_input(P, vis, present, cam, gap)
        Ga = G - anchor[:, None, None]
        x, filled, Ga, C = to_t(x, filled, Ga, contact_truth(G), dev=dev)
        out, cl = net(x, filled)
        loss, info = losses(out, cl, Ga, C)
        if rtr is not None:  # + a batch of the frame model's REAL outputs on real people
            G, P, vis, present, cam, gap, M = rtr.batch(RBS, rng)
            x, filled, anchor = make_input(P, vis, present, cam, gap)
            Ga = G - anchor[:, None, None]
            x, filled, Ga, M = to_t(x, filled, Ga, M, dev=dev)
            out, _ = net(x, filled)
            lr_, last_r = real_losses(out, Ga, M)
            loss = loss + REAL_W * lr_
            run_r.append(last_r)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run.append(info["last"])
        if (step + 1) % 500 == 0 or step == 0:
            net.eval()
            vi, vin = [], []
            with torch.no_grad():
                for G, P, vis, present, cam, gap in vb:
                    x, filled, anchor = make_input(P, vis, present, cam, gap)
                    Ga = G - anchor[:, None, None]
                    o, _ = net(*to_t(x, filled, dev=dev))
                    vi.append(np.linalg.norm(o[:, -1].cpu().numpy() - Ga[:, -1], axis=-1).mean())
                    ok = present[:, -1]
                    vin.append(np.linalg.norm(filled[ok, -1] - Ga[ok, -1], axis=-1).mean())
                rmsg = ""
                if rva is not None:  # real validation (subject 12): last frame, supervised joints
                    ri, rin = [], []
                    for G, P, vis, present, cam, gap, M in rvb:
                        x, filled, anchor = make_input(P, vis, present, cam, gap)
                        Ga = G - anchor[:, None, None]
                        o, _ = net(*to_t(x, filled, dev=dev))
                        m_ = M[:, -1] & present[:, -1:]
                        ri.append(np.linalg.norm(o[:, -1].cpu().numpy() - Ga[:, -1], axis=-1)[m_].mean())
                        rin.append(np.linalg.norm(filled[:, -1] - Ga[:, -1], axis=-1)[m_].mean())
                    rmsg = (f" | real train {np.mean(run_r[-500:]):.0f} mm, real val (subj 12): input {np.mean(rin) * 1000:.0f}"
                            f" -> temporal {np.mean(ri) * 1000:.0f} mm")
            net.train()
            msg = (f"step {step + 1}/{steps} train last-frame {np.mean(run[-500:]):.0f} mm | val: input {np.mean(vin) * 1000:.0f} mm "
                   f"-> temporal {np.mean(vi) * 1000:.0f} mm | {(time.time() - t0) / (step + 1):.2f} s/step{rmsg}")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            torch.save(dict(model=net.state_dict(), step=step + 1), out_path)


# --------------------------------------------------------------------------------------------------------------------
# Real sequences: the frame model's actual outputs on held-out UNIPD takes at the full 30 fps


def cam_to_grav(Twc):
    """camera -> gravity frame (y up, floor 0) for UNIPD: world is z up with the floor at z = 0 -> (4, 4)"""
    Yup = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)
    return Yup @ Twc


@torch.no_grad()
def frame_model_seq(m, D, dev="cuda", thr=0.5):
    """D (T, H, W) model-grid depth metres -> per frame list of (P (30, 3), vis (30,)) detections (camera frame)"""
    from model_depth import H, W, ZMAX_IN
    out = []
    for i in range(0, len(D), 8):
        x = torch.zeros(len(D[i:i + 8]), 3, H, W)
        x[:, 0] = torch.as_tensor(np.asarray(D[i:i + 8], np.float32)) / ZMAX_IN
        with torch.autocast("cuda", dtype=torch.float16):
            o = m(x.to(dev))
        sc = o["score"].float().sigmoid()
        for b in range(len(sc)):
            keep = torch.nonzero(sc[b] > thr).flatten()
            out.append([(o["abs3d"][b, q].float().cpu().numpy(), o["vis"][b, q].float().sigmoid().cpu().numpy()
                         if o["vis"].dtype.is_floating_point and (o["vis"][b, q].min() < 0 or o["vis"][b, q].max() > 1)
                         else o["vis"][b, q].float().cpu().numpy()) for q in keep])
    return out


def track_single(dets, Tg):
    """dets per frame, Tg (4, 4) camera -> gravity -> P (T, 30, 3) gravity, vis (T, 30), present (T,): one person,
    the detection nearest the previous pelvis"""
    T_ = len(dets)
    P = np.full((T_, NJ, 3), np.nan, np.float32)
    V = np.zeros((T_, NJ), np.float32)
    pres = np.zeros(T_, bool)
    last = None
    for t, ds in enumerate(dets):
        best = None
        for p, v in ds:
            pg = p @ Tg[:3, :3].T + Tg[:3, 3]
            pel = pg[[9, 10]].mean(0)
            d = 0 if last is None else np.linalg.norm(pel - last)
            if (last is None or d < 0.8) and (best is None or d < best[0]):
                best = (d, pg, v)
        if best is not None:
            P[t], V[t], pres[t] = best[1], best[2], True
            last = best[1][[9, 10]].mean(0)
    return P, V, pres


@torch.no_grad()
def run_causal(net, P, V, pres, cam, dev="cpu"):
    """whole sequence, causal sliding window -> (T, 30, 3) gravity frame (last-frame output at every t)"""
    T_ = len(P)
    out = np.full((T_, NJ, 3), np.nan, np.float32)
    xs, fs, ans, ts = [], [], [], []
    for t in range(T_):
        if not pres[:t + 1].any():
            continue
        s = t - WIN + 1
        idx = np.clip(np.arange(s, t + 1), 0, None)
        pr = pres[idx] & (np.arange(s, t + 1) >= 0)
        x, f, a = make_input(P[idx][None], V[idx][None], pr[None], cam[None], np.ones((1, WIN), np.float32))
        xs.append(x[0]), fs.append(f[0]), ans.append(a[0]), ts.append(t)
    for i in range(0, len(xs), 256):
        o, _ = net(torch.as_tensor(np.stack(xs[i:i + 256]), device=dev), torch.as_tensor(np.stack(fs[i:i + 256]), device=dev))
        o = o[:, -1].cpu().numpy() + np.stack(ans[i:i + 256])[:, None]
        for k, t in enumerate(ts[i:i + 256]):
            out[t] = o[k]
    return out


def eval_real(tpath, dpath, takes=None, every=1, max_s=20.0, write_viewer=True):
    import json
    import viewer_real as vr
    import unipd_io as U
    from model_depth import OneStageDepth
    from unipd_eval import OURS, XS, XS_TO_OURS, rigid, to_model
    from unipd_frames import good_frame, truth
    dev = "cuda"
    m = OneStageDepth().to(dev).eval()
    ck = torch.load(dpath, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    dstep = ck.get("step", "?")
    del ck
    net = TemporalNet().eval()
    net.load_state_dict(torch.load(tpath, map_location="cpu")["model"])
    chk = json.load(open(os.path.join(vr.DIR, "_check.json")))
    res = {}
    for name in takes or vr.FULL_TAKES:
        c = chk.get(f"{name}__k01.npz", {})
        if not c.get("accept"):
            continue
        sbj = name.split("_")[0]
        B = U.read_bag(os.path.join(vr.BAGS, sbj, "k01", name + ".bag"), every=every)
        X = U.read_mvnx(os.path.join(vr.BAGS, sbj, "xsens", name + ".mvnx"))
        n = min(len(B["t"]), int(max_s * 30 / every))
        suit = np.full((n, 1, 23, 3), np.nan, np.float32)
        for i in range(n):
            k = int(np.argmin(np.abs(X["t"] - B["t"][i])))
            if abs(X["t"][k] - B["t"][i]) < 0.02:
                suit[i, 0] = X["pos"][k]
        z = dict(depth=B["depth"][:n], K=B["K"], T_world_cam=B["T_world_cam"], suit=suit)
        D = np.stack([to_model(z["depth"][i], z["K"]) for i in range(n)])
        dets = frame_model_seq(m, D, dev)
        Tg = cam_to_grav(B["T_world_cam"])
        P, V, pres = track_single(dets, Tg)
        cam = Tg[:3, 3].astype(np.float32)
        Q = run_causal(net, P, V, pres, cam)
        Tc = np.linalg.inv(Tg)  # gravity -> camera
        to_cam = lambda A: A @ Tc[:3, :3].T + Tc[:3, 3]
        Pc, Qc = to_cam(P), to_cam(Q)
        e_raw, e_tmp, a_raw, a_tmp, good, G30 = [], [], [], [], [], []
        for i in range(n):
            if not np.isfinite(suit[i, 0]).all():
                G30.append(None)
                continue
            G = truth(z, c, i)
            G30.append(G[XS_TO_OURS])
            if not good_frame(z, c, i, XS):
                continue
            g12 = G[XS]
            if pres[i]:
                e_raw.append(np.linalg.norm(rigid(g12, Pc[i][OURS]) - g12, axis=1).mean() * 1000)
            if np.isfinite(Qc[i]).all():
                e_tmp.append(np.linalg.norm(rigid(g12, Qc[i][OURS]) - g12, axis=1).mean() * 1000)
        acc = lambda A: np.nanmean(np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1)) * 1000
        res[name] = dict(raw=np.mean(e_raw), temporal=np.mean(e_tmp), found=float(pres.mean()),
                         jitter_raw=acc(Pc), jitter_temporal=acc(Qc), frames=n)
        print(f"{name}: raw {res[name]['raw']:.0f} mm -> temporal {res[name]['temporal']:.0f} mm | "
              f"jitter (mean accel per frame) {res[name]['jitter_raw']:.1f} -> {res[name]['jitter_temporal']:.1f} mm | "
              f"found {pres.mean():.0%}", flush=True)
        if write_viewer:
            import viewer_export as ve
            frames = []
            for i in range(0, n, 2 if every == 1 else 1):  # viewer at 15 fps
                pts, ir, npt = ve.cloud(D[i], np.full_like(D[i], 0.55))
                pred = [dict(j=ve.skel(Qc[i]), vis=[1] * NJ, score=1.0)] if np.isfinite(Qc[i]).all() else []
                frames.append(dict(name=f"{name} frame {i} (temporal net on step-{dstep} frame model)", n=npt, pts=pts, ir=ir,
                                   gt_label="Xsens suit", gt=[dict(j=ve.skel(G30[i]), child=False)] if G30[i] is not None else [],
                                   pred=pred, az=[dict(j=ve.skel(Pc[i]))] if pres[i] else [],
                                   err_note="red = temporal net, blue = frame model alone (shown in the Azure slot)",
                                   err_mm=[], cmp11=[[None, None]], cmp_n=12))
            f = f"clips/temporal_{name}.json"
            with open(os.path.join(vr.HERE, f), "w") as fh:
                json.dump(dict(frames=frames, step=str(dstep)), fh)
            p = os.path.join(vr.HERE, "viewer_extra.json")
            v = json.load(open(p))
            v["clips"] = [c_ for c_ in v["clips"] if c_["file"] != f] + [dict(
                name=f"TEMPORAL {name}: raw {res[name]['raw']:.0f} -> temporal {res[name]['temporal']:.0f} mm, jitter "
                     f"{res[name]['jitter_raw']:.0f} -> {res[name]['jitter_temporal']:.0f}", fps=15.0, file=f,
                step=str(dstep), seq=f"temporal_{name}", kind="real")]
            json.dump(v, open(p, "w"), indent=1)
    if res:
        print("mean: raw {:.0f} -> temporal {:.0f} mm; jitter {:.1f} -> {:.1f} mm".format(
            *[np.mean([r[k] for r in res.values()]) for k in ("raw", "temporal", "jitter_raw", "jitter_temporal")]))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "eval-real":
        eval_real(sys.argv[2], sys.argv[3])
