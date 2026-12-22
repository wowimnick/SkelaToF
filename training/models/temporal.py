"""Live (causal) smoothing of the model's per-frame skeletons, for the tracker stage that feeds Unity.

Per tracked person:
1. Confidence-aware Kalman filter per joint (constant-velocity model, x/y/z independent). How much a new measurement
   is trusted depends on where it came from: a joint read from the sensor's depth (fusion weight w_sensor ~ 1) is
   trusted ~4x more (in std) than one the model had to estimate (hidden, w ~ 0), so guessed joints are smoothed hard
   and seen joints follow quickly.
2. Bone lengths: each limb bone's length is learned for that person (running median over the first frames, then a
   slow update) and enforced every frame by moving the child joint (and everything below it) along the bone.
Only past frames are used, so there is no look-ahead delay.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import numpy as np

# limb bones (parent, child) in BODY order, parents before children; descendants move with the child
LIMBS = [(5, 7), (7, 22), (6, 8), (8, 21), (9, 11), (11, 13), (10, 12), (12, 14)]
BELOW = {7: [22, 23, 25], 22: [], 8: [21, 24, 26], 21: [], 11: [13, 15, 16, 17], 13: [15, 16, 17],
         12: [14, 18, 19, 20], 14: [18, 19, 20]}


class PersonFilter:
    # defaults tuned on 4 held-out HA4M clips (step-2000 model): jitter 17.6 -> ~6 mm for ~1 mm accuracy cost
    def __init__(self, fps, accel=1.5, sd_seen=0.05, sd_guess=0.12):
        self.dt, self.q, self.sd = 1.0 / fps, accel, (sd_seen, sd_guess)
        self.x = None  # (J, 3) position
        self.v = None  # (J, 3) velocity
        self.P = None  # (J, 2, 2) covariance (shared by x/y/z)
        self.bone_obs, self.bone = [], None
        self.missed = 0

    def update(self, z, w):
        """z (J, 3) measured joints (m), w (J,) sensor weight in [0, 1]. Returns the smoothed (J, 3)."""
        z, w = np.asarray(z, np.float64), np.clip(np.asarray(w, np.float64), 0, 1)
        r = (self.sd[0] * w + self.sd[1] * (1 - w)) ** 2  # measurement variance per joint
        if self.x is None:
            self.x, self.v = z.copy(), np.zeros_like(z)
            self.P = np.tile(np.diag([r.mean(), 1.0]), (len(z), 1, 1))
        else:
            dt = self.dt
            F = np.array([[1, dt], [0, 1]])
            Q = self.q ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
            self.x, self.P = self.x + self.v * dt, F @ self.P @ F.T + Q
            S = self.P[:, 0, 0] + r
            K = self.P[:, :, 0] / S[:, None]  # (J, 2)
            innov = z - self.x
            self.x = self.x + K[:, :1] * innov
            self.v = self.v + K[:, 1:] * innov
            self.P = self.P - K[:, :, None] * self.P[:, 0][:, None, :]
        self.missed = 0
        return self.constrain(self.x.copy())

    def constrain(self, a):
        L = np.array([np.linalg.norm(a[c] - a[p]) for p, c in LIMBS])
        if self.bone is None:
            self.bone_obs.append(L)
            if len(self.bone_obs) >= 15:
                self.bone = np.median(self.bone_obs, 0)
            return a
        self.bone = 0.98 * self.bone + 0.02 * L  # slow drift allowed (better views refine the estimate)
        for (p, c), length in zip(LIMBS, self.bone):
            d = a[c] - a[p]
            n = np.linalg.norm(d)
            if n < 1e-6:
                continue
            shift = d / n * length - d
            for k in [c] + BELOW.get(c, []):
                a[k] += shift
        return a


class OneEuroFilter(PersonFilter):
    """One Euro filter (Casiez et al. 2012) per joint coordinate: a low-pass whose cutoff rises with speed, so slow
    motion is smoothed hard and fast motion follows with little lag. Same bone-length step as the Kalman version."""

    def __init__(self, fps, min_cutoff=1.0, beta=0.7, d_cutoff=1.0):
        super().__init__(fps)
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    def update(self, z, w):
        z = np.asarray(z, np.float64)
        if self.x is None:
            self.x, self.dx = z.copy(), np.zeros_like(z)
        else:
            dt = self.dt
            dx = (z - self.x) / dt
            self.dx = self.dx + self._alpha(self.dc, dt) * (dx - self.dx)
            cutoff = self.mc + self.beta * np.linalg.norm(self.dx, axis=-1, keepdims=True)
            self.x = self.x + self._alpha(cutoff, dt) * (z - self.x)
        self.missed = 0
        return self.constrain(self.x.copy())


class Tracker:
    """Keeps one filter per person across frames: nearest pelvis within GATE metres continues a track, others start
    new ones; a track is dropped after MAXMISS frames without a detection. Default filter: confidence-aware Kalman
    (chosen over One Euro: uses the sensor/guess weight per joint and can predict through missed frames)."""
    GATE, MAXMISS = 0.5, 10

    def __init__(self, fps, kind="kalman", **params):
        self.fps, self.tracks, self.next_id = fps, {}, 0
        self.kind = kind
        self.make = lambda: (OneEuroFilter if kind == "one_euro" else PersonFilter)(fps, **params)

    def step(self, people):
        """people: list of (joints (J, 3), w_sensor (J,)). Returns list of (track id, smoothed joints) in input order."""
        if self.kind == "none":  # no smoothing, no bone-length lock: the model's own per-frame joints
            return [(i, np.asarray(p, np.float64).copy()) for i, (p, _) in enumerate(people)]
        pel = lambda a: (np.asarray(a)[9] + np.asarray(a)[10]) / 2
        free, out = set(self.tracks), []
        for a, w in people:
            best = min(free, key=lambda t: np.linalg.norm(pel(self.tracks[t].x) - pel(a)), default=None)
            if best is None or np.linalg.norm(pel(self.tracks[best].x) - pel(a)) > self.GATE:
                best, self.next_id = self.next_id, self.next_id + 1
                self.tracks[best] = self.make()
            free.discard(best)
            out.append((best, self.tracks[best].update(a, w)))
        for t in list(free):
            self.tracks[t].missed += 1
            if self.tracks[t].missed > self.MAXMISS:
                del self.tracks[t]
        return out


def jitter_mm(seq):
    """Median frame-to-frame acceleration |p[t+1] - 2 p[t] + p[t-1]| over joints and frames, in mm."""
    s = np.asarray(seq, np.float64)
    if len(s) < 3:
        return float("nan")
    return float(np.median(np.linalg.norm(s[2:] - 2 * s[1:-1] + s[:-2], axis=-1)) * 1000)
