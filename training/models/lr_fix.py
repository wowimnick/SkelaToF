"""Inference-time left/right consistency for the depth model (no retraining; < 1 ms per person).

1. Collapsed pairs: when a left joint's heatmap and its right partner's heatmap peak on the same spot (the model is
   torn between the person facing towards or away from the camera), the joint with the stronger second peak moves
   to it, so the pair gets two different places instead of one. Done inside decoding, before the sensor-depth
   readout, so the moved joint still gets its depth from the sensor.
2. Label assignment: tries every combination of swapping left/right labels for shoulders, elbows, wrists, hips,
   knees and ankles (64) and keeps the one with the shortest limbs (a wrist attached to the wrong elbow makes a long
   crossing bone) and an untwisted torso (shoulder line vs hip line). Ties keep the model's own labels, so the
   overall facing direction is never flipped by this step.

usage: from lr_fix import infer;  out = infer(model, x)  (same output dict as model(x))
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import itertools

import numpy as np
import torch

import model_depth
from model_depth import HH, HW, STRIDE, H, W

PAIRS = [(5, 6), (7, 8), (22, 21), (9, 10), (11, 12), (13, 14), (15, 18), (16, 19), (17, 20), (1, 2), (3, 4),
         (23, 24), (25, 26), (27, 28)]
_decode = model_depth.decode
COLLAPSE_CELLS = 3  # peaks within 3 heatmap cells (12 px) count as the same spot
MIN_SECOND = 0.15
COLLAPSE_FRAC = float(__import__('os').environ.get('COLLAPSE_FRAC', 0.08))  # pair closer than 8% of height = collapsed  # a second peak must be at least this strong relative to the first


def _second_peak(p, y, x, r=3):
    q = p.clone()
    q[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = 0
    j = int(q.argmax())
    return float(q.max() / p.max().clamp(min=1e-12)), j // HW, j % HW


def decode_fixed(lg, win=2):
    u, v, pk = _decode(lg, win)
    p = lg.float().flatten(2).softmax(-1).view(*lg.shape[:2], HH, HW)
    for n in range(lg.shape[0]):
        for a, b in PAIRS[:9]:
            ya, xa = int(round((float(v[n, a]) * H - 1.5) / STRIDE)), int(round((float(u[n, a]) * W - 1.5) / STRIDE))
            yb, xb = int(round((float(v[n, b]) * H - 1.5) / STRIDE)), int(round((float(u[n, b]) * W - 1.5) / STRIDE))
            # collapsed: closer than COLLAPSE_FRAC of the person's height (from this person's own joints), at least 3 cells
            hgt = (float(v[n].max() - v[n].min()) * H) / STRIDE
            if np.hypot(ya - yb, xa - xb) > max(COLLAPSE_CELLS, COLLAPSE_FRAC * hgt):
                continue
            ra, y2a, x2a = _second_peak(p[n, a], ya, xa)
            rb, y2b, x2b = _second_peak(p[n, b], yb, xb)
            j, r2, y2, x2 = (a, ra, y2a, x2a) if ra >= rb else (b, rb, y2b, x2b)
            if r2 < MIN_SECOND:
                continue
            u[n, j] = (x2 * STRIDE + 1.5) / W
            v[n, j] = (y2 * STRIDE + 1.5) / H
    return u, v, pk


SWAPS = [[(5, 6), (27, 28)], [(7, 8), (23, 24), (25, 26)], [(22, 21)], [(9, 10)], [(11, 12)],
         [(13, 14), (15, 18), (16, 19), (17, 20)]]
LIMBS = [(5, 7), (7, 22), (6, 8), (8, 21), (9, 11), (11, 13), (10, 12), (12, 14)]


def _cost(J):
    c = sum(np.linalg.norm(J[a] - J[b]) for a, b in LIMBS)
    hip, sh = J[10] - J[9], J[6] - J[5]
    up = (J[5] + J[6]) / 2 - (J[9] + J[10]) / 2
    up /= max(np.linalg.norm(up), 1e-6)
    hip, sh = hip - (hip @ up) * up, sh - (sh @ up) * up
    cosang = (hip @ sh) / max(np.linalg.norm(hip) * np.linalg.norm(sh), 1e-6)
    twist = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return c + max(0.0, twist - 60) / 90 * 0.4


def relabel(J):
    """J (30, 3) numpy -> J with the cheapest left/right label assignment (and the number of swaps applied)."""
    best = (_cost(J), 0, J)
    for bits in itertools.product((0, 1), repeat=len(SWAPS)):
        if not any(bits) or all(bits):  # all swapped = the same body mirrored in labels only: never chosen here
            continue
        K = J.copy()
        for on, grp in zip(bits, SWAPS):
            if on:
                for a, b in grp:
                    K[[a, b]] = K[[b, a]]
        c = _cost(K) + 0.01 * sum(bits)
        if c < best[0] - 1e-9:
            best = (c, sum(bits), K)
    return best[2], best[1]


@torch.no_grad()
def infer(m, x, collapse=True, labels=True):
    if collapse:
        model_depth.decode = decode_fixed
    try:
        o = m(x)
    finally:
        model_depth.decode = _decode
    if labels:
        a = o["abs3d"].float().cpu().numpy()
        for b in range(a.shape[0]):
            for q in range(a.shape[1]):
                a[b, q] = relabel(a[b, q])[0]
        a = torch.from_numpy(a).to(o["abs3d"].device)
        o = dict(o)
        o["abs3d"] = a
        o["root"] = (a[:, :, 9] + a[:, :, 10]) / 2
        o["rel3d"] = a - o["root"][:, :, None]
    return o
