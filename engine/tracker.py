"""Multi-person ID tracker built not to swap IDs when people cross.

Per frame it takes detections (30 joints in the world frame, y up) and keeps tracks with stable IDs and player slots.
  - association space: pelvis position on the FLOOR (x, z); jumping does not move a person there
  - motion: IMM filter, two constant-velocity models ("bouncing in place" low noise, "moving" high noise)
  - body signature: running median of bone lengths / widths (skeleton.signature), gathered only while unambiguous
  - two-stage Hungarian assignment: confident detections first, weak ones only to existing tracks;
    cost = Mahalanobis motion distance + signature distance, gated
  - crossings: tracks closer than ENT_D become entangled; their signatures freeze, they are flagged `uncertain`;
    after separating, each gathers a fresh signature and the identity permutation of the group is re-solved against
    the frozen ones (with a margin), swapping IDs back if the crossing confused them
  - re-ID gallery: lost tracks are remembered GALLERY_S seconds and matched by signature + reachable distance on return
  - lifecycle: tentative (CONFIRM_HITS of the last CONFIRM_WIN frames) -> confirmed -> occluded -> lost (LOST_S)
"""
import itertools
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from skeleton import signature

SIG_FLOOR = np.array([0.025, 0.025, 0.02, 0.02, 0.025, 0.025, 0.03], np.float32)  # per-feature noise floor (m)


class IMM:
    """2-D constant-velocity IMM on (x, z, vx, vz)"""
    Q_ACC = (0.4, 4.0)  # m/s^2: bounce / walk-run
    PI = np.array([[0.97, 0.03], [0.03, 0.97]])

    def __init__(self, p, meas_sd=0.06):
        self.x = [np.array([p[0], p[1], 0.0, 0.0]) for _ in range(2)]
        self.P = [np.diag([meas_sd ** 2] * 2 + [1.0, 1.0]) for _ in range(2)]
        self.mu = np.array([0.5, 0.5])
        self.R = np.eye(2) * meas_sd ** 2
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    @staticmethod
    def _FQ(dt, q):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        g = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        return F, g @ g.T * q * q

    def predict(self, dt):
        c = self.PI.T @ self.mu  # mixing
        w = (self.PI * self.mu[:, None]) / np.maximum(c[None], 1e-12)
        xs, Ps = [], []
        for j in range(2):
            x0 = sum(w[i, j] * self.x[i] for i in range(2))
            P0 = sum(w[i, j] * (self.P[i] + np.outer(self.x[i] - x0, self.x[i] - x0)) for i in range(2))
            F, Q = self._FQ(dt, self.Q_ACC[j])
            xs.append(F @ x0)
            Ps.append(F @ P0 @ F.T + Q)
        self.x, self.P, self.mu = xs, Ps, c

    def combined(self):
        x = sum(self.mu[j] * self.x[j] for j in range(2))
        P = sum(self.mu[j] * (self.P[j] + np.outer(self.x[j] - x, self.x[j] - x)) for j in range(2))
        return x, P

    def gate(self, z):
        """squared Mahalanobis distance of measurement z (2,) to the combined prediction"""
        x, P = self.combined()
        S = self.H @ P @ self.H.T + self.R
        r = z - x[:2]
        return float(r @ np.linalg.solve(S, r))

    def update(self, z):
        L = np.zeros(2)
        for j in range(2):
            S = self.H @ self.P[j] @ self.H.T + self.R
            K = self.P[j] @ self.H.T @ np.linalg.inv(S)
            r = z - self.x[j][:2]
            self.x[j] = self.x[j] + K @ r
            self.P[j] = (np.eye(4) - K @ self.H) @ self.P[j]
            L[j] = np.exp(-0.5 * r @ np.linalg.solve(S, r)) / (2 * np.pi * np.sqrt(np.linalg.det(S)))
        mu = self.mu * L
        self.mu = mu / mu.sum() if mu.sum() > 1e-300 else np.array([0.5, 0.5])

    def coast(self, cap_sd=0.35, damp=0.9):
        """no measurement this frame: slow down and cap the position uncertainty, so a hidden track waits near where it
        was seen instead of drifting away and growing a gate that swallows other people's detections"""
        for j in range(2):
            self.x[j][2:] *= damp
            s = max(self.P[j][0, 0], self.P[j][1, 1])
            if s > cap_sd ** 2:
                self.P[j][:2, :] *= cap_sd / np.sqrt(s)
                self.P[j][:, :2] *= cap_sd / np.sqrt(s)

    def pos(self):
        return self.combined()[0][:2]

    def vel(self):
        return self.combined()[0][2:]


class SigStats:
    def __init__(self, maxlen=120):
        self.s = deque(maxlen=maxlen)

    def add(self, v):
        self.s.append(v)

    def __len__(self):
        return len(self.s)

    def stats(self):
        a = np.array(self.s)
        med = np.median(a, 0)
        sd = 1.4826 * np.median(np.abs(a - med), 0)
        return med, np.maximum(sd, SIG_FLOOR)


def sig_dist(med, sd, v, sd2=None):
    """mean squared z-score between a signature (median, sd) and a sample / another signature"""
    s2 = sd ** 2 + (SIG_FLOOR ** 2 if sd2 is None else sd2 ** 2)
    return float(np.mean((v - med) ** 2 / s2))


class Track:
    _next_id = 1

    def __init__(self, det, t, fps):
        self.id = None  # player ID: given on confirmation (new, or an old one by re-identification)
        self.slot = None
        self.state = "tentative"
        self.imm = IMM(det["floor"])
        self.hits = deque([1], maxlen=8)
        self.misses, self.age, self.first_t, self.last_t = 0, 1, t, t
        self.sig = SigStats()
        self.frozen = None  # (med, sd) while entangled / waiting to resolve
        self.phase = "free"  # free | entangled | post
        self.ent_with, self.post, self.apart = set(), SigStats(30), 0
        self.det = det
        self.uncertain = False
        self.win = deque(maxlen=48)  # temporal-net window: (P_grav, vis, present)
        self._observe(det)

    def _observe(self, det):
        self.det = det
        if det["sig_ok"]:
            if self.phase == "free":
                self.sig.add(det["sig"])
            elif self.phase == "post" and self.apart > 0:
                self.post.add(det["sig"])

    def sig_stats(self):
        if self.frozen is not None:
            return self.frozen
        return self.sig.stats() if len(self.sig) >= 8 else None


class Tracker:
    ENT_D, EXIT_D, APART_FRAMES, POST_SAMPLES = 0.7, 0.9, 6, 12
    GATE_M2, GATE_M = 16.0, 1.0
    SIG_W, SIG_CAP, SIG_NEUTRAL, DIST_W, SCORE_W = 0.3, 9.0, 2.0, 4.0, 1.5
    CONFIRM_HITS, LOST_S, LOST_HIDDEN_S, TENT_MISSES = 5, 1.5, 5.0, 3
    GALLERY_S, REID_D = 30.0, 2.5
    HIDE_W = 0.45  # a track is hidden behind another if their lines of sight are within this (m, at its depth)
    SWAP_MARGIN = 0.25  # relative improvement needed to re-assign identities after a crossing

    def __init__(self, fps=30.0, max_people=6, hi_thr=0.6):
        self.fps, self.max_people, self.hi_thr = fps, max_people, hi_thr
        Track._next_id = 1
        self.tracks, self.gallery = [], []
        self.t = 0.0
        self.stats = dict(swaps_corrected=0, reid=0, entangled=0)

    # ----------------------------------------------------------------------------------------------------------------
    def step(self, dets, t=None):
        """dets: list of dict(P (30,3) world, vis (30,), score, P_grav) -> list of active (slotted) tracks"""
        dt = 1.0 / self.fps if t is None else max(1e-3, t - self.t)
        self.t = self.t + dt if t is None else t
        for d in dets:
            P = d["P"]
            pel = (P[9] + P[10]) / 2
            d["floor"] = np.array([pel[0], pel[2]])
            d["sig"] = signature(P)
            d["sig_ok"] = float(np.mean(d["vis"][[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22, 29]])) > 0.7
        for tr in self.tracks:
            tr.imm.predict(dt)
        hi = [i for i, d in enumerate(dets) if d["score"] >= self.hi_thr]
        lo = [i for i, d in enumerate(dets) if d["score"] < self.hi_thr]
        active = [tr for tr in self.tracks if tr.state in ("confirmed", "occluded")]
        tent = [tr for tr in self.tracks if tr.state == "tentative"]
        match = {}
        # stage 1: existing players take from ALL detections (weak ones are often a half-hidden player reappearing),
        # with a small penalty for low confidence, so distance decides
        m1, _, un_d = self._assign(active, hi + lo, dets)
        match.update(m1)
        # stage 2: tentative tracks only from the remaining confident detections; weak leftovers are dropped
        un_hi = [i for i in un_d if dets[i]["score"] >= self.hi_thr]
        m2, _, un_d = self._assign(tent, un_hi, dets)
        match.update(m2)
        for tr in self.tracks:
            if tr in match:
                d = dets[match[tr]]
                tr.imm.update(d["floor"])
                tr._observe(d)
                tr.hits.append(1)
                tr.misses, tr.last_t = 0, self.t
                tr.age += 1
                tr.win.append((d["P_grav"], d["vis"], True))
                if tr.state == "occluded":
                    tr.state = "confirmed"
            else:
                tr.hits.append(0)
                tr.misses += 1
                tr.imm.coast()
                tr.win.append((None, None, False))
                if tr.state == "confirmed":
                    tr.state = "occluded"
        seen = [o for o in self.tracks if o.misses == 0 and o.state != "tentative"]
        for tr in self.tracks:
            tr.hidden = tr.misses > 0 and self._behind(tr, seen)
        # new tentative tracks from unmatched confident detections (not on top of an existing track)
        for i in un_d:
            d = dets[i]
            if all(np.linalg.norm(tr.imm.pos() - d["floor"]) > 0.35 for tr in self.tracks):
                self.tracks.append(Track(d, self.t, self.fps))
        self._lifecycle()
        self._crossings()
        self._slots()
        return [tr for tr in self.tracks if tr.slot is not None and tr.state in ("confirmed", "occluded")]

    @staticmethod
    def _behind(tr, others):
        """is tr's last position on the camera's line of sight behind one of the visible tracks? (camera at the
        floor-frame origin)"""
        p = tr.imm.pos()
        dp = np.hypot(*p)
        for o in others:
            q = o.imm.pos()
            dq = np.hypot(*q)
            if dq < dp - 0.15:
                lateral = abs(p[0] * q[1] - p[1] * q[0]) / max(dq, 1e-3)  # distance of p from the ray through q
                if lateral < Tracker.HIDE_W:
                    return True
        return False

    def _assign(self, tracks, det_idx, dets):
        if not tracks or not det_idx:
            return {}, list(range(len(tracks))), list(det_idx)
        C = np.full((len(tracks), len(det_idx)), 1e6)
        for a, tr in enumerate(tracks):
            ss = tr.sig_stats()
            for b, i in enumerate(det_idx):
                d = dets[i]
                m2 = tr.imm.gate(d["floor"])
                dist = float(np.linalg.norm(tr.imm.pos() - d["floor"]))
                gate = self.GATE_M if tr.misses == 0 else min(self.GATE_M, 0.5 + 0.6 * tr.misses / self.fps)
                if m2 > self.GATE_M2 or dist > gate:
                    continue
                c = min(m2, self.GATE_M2) + self.DIST_W * dist + self.SCORE_W * (1.0 - d["score"])
                # per-frame bone lengths are noisy: small weight, capped, and a detection whose signature cannot be
                # measured gets a neutral cost (never cheaper than a measured one)
                if ss is not None:
                    c += self.SIG_W * (min(sig_dist(ss[0], ss[1], d["sig"]), self.SIG_CAP) if d["sig_ok"] else self.SIG_NEUTRAL)
                C[a, b] = c
        r, c = linear_sum_assignment(C)
        m, used_t, used_d = {}, set(), set()
        for a, b in zip(r, c):
            if C[a, b] < 1e5:
                m[tracks[a]] = det_idx[b]
                used_t.add(a)
                used_d.add(b)
        return m, [a for a in range(len(tracks)) if a not in used_t], [det_idx[b] for b in range(len(det_idx)) if b not in used_d]

    def _lifecycle(self):
        keep = []
        for tr in self.tracks:
            if tr.state == "tentative":
                if sum(tr.hits) >= self.CONFIRM_HITS:
                    tr.state = "confirmed"
                    self._reid(tr)
                    if tr.id is None:
                        tr.id = Track._next_id
                        Track._next_id += 1
                elif tr.misses >= self.TENT_MISSES:
                    continue
            elif self.t - tr.last_t > (self.LOST_HIDDEN_S if getattr(tr, "hidden", False) else self.LOST_S):
                ms = tr.frozen if tr.frozen is not None else (tr.sig.stats() if len(tr.sig) >= 8 else (None, None))
                self.gallery.append(dict(id=tr.id, slot=tr.slot, med=ms[0], sd=ms[1], pos=tr.imm.pos().copy(),
                                         t=self.t, last_seen=tr.last_t, first_t=tr.first_t,
                                         hidden=bool(getattr(tr, "hidden", False))))
                continue
            keep.append(tr)
        self.tracks = keep
        self.gallery = [g for g in self.gallery if self.t - g["t"] < self.GALLERY_S]

    def _reid(self, tr):
        """a newly confirmed track: is it someone who left or was hidden recently? Body signature when both sides have
        one; otherwise (or as well) where they could plausibly be: a person hidden behind someone reappears near there."""
        if not self.gallery:
            return
        mine = tr.sig.stats() if len(tr.sig) >= 4 else None
        best = None
        for g in self.gallery:
            dt = self.t - g["last_seen"]
            dist = float(np.linalg.norm(g["pos"] - tr.imm.pos()))
            if dist > 0.8 + 1.5 * dt:  # cannot have walked there
                continue
            if mine is not None and g["med"] is not None:
                sd = sig_dist(g["med"], g["sd"], mine[0], mine[1])
                if sd >= self.REID_D:
                    continue
                score = sd + 0.3 * dist
            elif dt < 6.0 and dist <= (1.2 + 0.7 * dt if g["hidden"] else 0.8 + 1.0 * dt):
                score = 1.0 + dist  # no signature to compare: who could have got there
            else:
                continue
            if best is None or score < best[0]:
                best = (score, g)
        if best:
            g = best[1]
            if g["med"] is None or mine is None:  # proximity only: accept just if nobody else could be this person
                rivals = [h for h in self.gallery if h is not g and self.t - h["last_seen"] < 6.0
                          and np.linalg.norm(h["pos"] - tr.imm.pos()) <= 0.8 + 1.5 * (self.t - h["last_seen"])]
                if rivals:
                    return
                tr.reid_until = self.t + 1.0  # flag the player uncertain for a second
            tr.id, tr.first_t = g["id"], g["first_t"]
            if g["slot"] is not None and all(o.slot != g["slot"] for o in self.tracks):
                tr.slot = g["slot"]
            self.gallery.remove(g)
            self.stats["reid"] += 1

    def _crossings(self):
        live = [tr for tr in self.tracks if tr.state in ("confirmed", "occluded")]
        pos = {tr: tr.imm.pos() for tr in live}
        for a, b in itertools.combinations(live, 2):
            if np.linalg.norm(pos[a] - pos[b]) < self.ENT_D:
                for x, y in ((a, b), (b, a)):
                    if x.phase != "entangled":
                        if x.phase == "free":
                            x.frozen = x.sig.stats() if len(x.sig) >= 8 else None
                        x.phase, x.apart = "entangled", 0
                        x.post = SigStats(30)
                        self.stats["entangled"] += 1
                    x.ent_with.add(y.id)
        for tr in live:
            if tr.phase == "free":
                continue
            near = any(np.linalg.norm(pos[tr] - pos[o]) < self.EXIT_D for o in live if o is not tr)
            if near:
                tr.apart = 0
                if tr.phase == "post":
                    tr.phase = "entangled"
            else:
                tr.apart += 1
                if tr.apart >= self.APART_FRAMES:
                    tr.phase = "post"
        for tr in self.tracks:
            tr.uncertain = tr.phase != "free" or self.t < getattr(tr, "reid_until", -1.0)
        # resolve groups whose members have all separated and gathered a fresh signature
        done = set()
        for tr in live:
            if tr.phase != "post" or tr in done:
                continue
            group = {tr}
            frontier = [tr]
            while frontier:  # closure over who was entangled with whom
                x = frontier.pop()
                for o in live:
                    if o not in group and (o.id in x.ent_with or x.id in o.ent_with):
                        group.add(o)
                        frontier.append(o)
            if any(g.phase != "post" or (len(g.post) < self.POST_SAMPLES and g.frozen is not None) for g in group):
                continue
            done |= group
            self._resolve(sorted(group, key=lambda g: g.id))

    def _resolve(self, group):
        """re-solve which identity belongs to which physical track after a crossing"""
        known = [g for g in group if g.frozen is not None and len(g.post) >= self.POST_SAMPLES]
        if len(known) >= 2:
            F = [g.frozen for g in known]  # identity signatures from before the crossing
            S = [g.post.stats() for g in known]  # what each physical track measures now
            C = np.array([[sig_dist(f[0], f[1], s[0], s[1]) for s in S] for f in F])
            r, c = linear_sum_assignment(C)
            cur = float(np.trace(C))
            best = float(C[r, c].sum())
            if best < cur * (1 - self.SWAP_MARGIN) and cur - best > 1.0:
                ident = [(g.id, g.slot, g.first_t, g.frozen) for g in known]
                for i, j in zip(r, c):  # identity i -> physical track j
                    known[j].id, known[j].slot, known[j].first_t, known[j].frozen = ident[i]
                self.stats["swaps_corrected"] += int(np.sum(r != c) > 0)
        for g in group:
            s = SigStats()
            for v in g.post.s:
                s.add(v)
            if g.frozen is not None and len(s) < 8:
                s = g.sig  # nothing new measured: keep the old samples
            g.sig, g.frozen, g.phase, g.ent_with, g.apart = s, None, "free", set(), 0
            g.post = SigStats(30)
            g.uncertain = False

    def _slots(self):
        used = {tr.slot for tr in self.tracks if tr.slot is not None}
        for tr in sorted(self.tracks, key=lambda x: x.first_t):
            if tr.state == "confirmed" and tr.slot is None:
                free = [s for s in range(1, self.max_people + 1) if s not in used
                        and not any(g["slot"] == s for g in self.gallery)]
                if not free:  # all reserved by remembered people: take the oldest reservation
                    free = [s for s in range(1, self.max_people + 1) if s not in used]
                if free:
                    tr.slot = free[0]
                    used.add(tr.slot)
