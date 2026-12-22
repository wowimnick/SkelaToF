"""Generated leg poses: take a standing pose from the training bank (keeps its upper body and body shape) and replace
only the leg angles, drawn evenly across each movement's natural range, so in-between positions are as common as the
peaks. A forward/backward torso lean is added where a real person would lean to keep balance; the legs are corrected
for the lean so they keep their intended angle to the floor.

MHR leg parameters (found by probing the model; radians):
    hip twist / side (+ = across the body, - = out to the side) / forward-back (- = thigh forward, + = back), knee (+ = bend)
    left:  59, 60, 61, 62     right: 50, 51, 52, 53     ankles: left 63-65, right 54-56
pose[3:6] = whole-body rotation (axis-angle) applied by the simulator; used here for the lean only.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import numpy as np

HIP = {"L": (59, 60, 61), "R": (50, 51, 52)}
KNEE = {"L": 62, "R": 53}
ANKLE = {"L": (63, 64, 65), "R": (54, 55, 56)}
D = np.radians

# category -> (free / front leg, support / back leg, lean) as ranges (degrees): flex = thigh forward (+) / back (-),
# side = out (+) / across (-), knee bend, twist. Lean: + = torso forward.
CATS = {
    "high knee":          dict(free=dict(flex=(70, 115), knee=(70, 130)), sup=dict(flex=(-8, 8), knee=(0, 25)), lean=(-12, 5)),
    "mid-stride":         dict(free=dict(flex=(-15, 70), knee=(15, 115)), sup=dict(flex=(-25, 25), knee=(5, 50)), lean=(-5, 15)),
    "leg back":           dict(free=dict(flex=(-40, -15), knee=(0, 40)), sup=dict(flex=(-5, 10), knee=(0, 20)), lean=(15, 50)),
    "heel to bum":        dict(free=dict(flex=(-20, 25), knee=(100, 145)), sup=dict(flex=(-5, 10), knee=(0, 20)), lean=(-5, 15)),
    "leg out to side":    dict(free=dict(side=(30, 65), flex=(-10, 25), knee=(0, 35), twist=(-30, 20)), sup=dict(knee=(0, 20)), lean=(-5, 10), roll=(5, 20)),
    "cross-over step":    dict(free=dict(side=(-25, -12), flex=(-10, 35), knee=(5, 45)), sup=dict(flex=(-10, 15), knee=(5, 35)), lean=(-5, 10)),
    "one-leg squat":      dict(free=dict(flex=(35, 85), knee=(0, 45)), sup=dict(flex=(35, 70), knee=(50, 95)), lean=(15, 35)),
    "both feet off floor": dict(free=dict(flex=(35, 90), knee=(45, 115)), sup=dict(flex=(-35, -5), knee=(45, 125)), lean=(0, 20)),
    "lunge":              dict(free=dict(flex=(45, 80), knee=(55, 95)), sup=dict(flex=(-35, -10), knee=(0, 80)), lean=(0, 20)),
    "front kick":         dict(free=dict(flex=(60, 105), knee=(0, 30)), sup=dict(flex=(-5, 10), knee=(5, 30)), lean=(-20, 0)),
    "wide stance":        dict(free=dict(side=(15, 35), flex=(0, 40), knee=(0, 70)), sup=dict(side=(15, 35), flex=(0, 40), knee=(0, 70)), lean=(0, 25)),
}


def standing_rows(kp):
    """Indices of bank poses that stand upright on two fairly straight legs (bases for leg replacement)."""
    pel = kp[:, [9, 10]].mean(1)
    tor = kp[:, 29] - pel
    up = tor[:, 1] / np.linalg.norm(tor, axis=1) > np.cos(D(20))
    ok = up.copy()
    for h, k, a in ((9, 11, 13), (10, 12, 14)):
        t = kp[:, k] - kp[:, h]
        lift = np.degrees(np.arccos(np.clip(-t[:, 1] / np.linalg.norm(t, axis=1), -1, 1)))
        u, v = kp[:, h] - kp[:, k], kp[:, a] - kp[:, k]
        bend = 180 - np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))
        ok &= (lift < 20) & (bend < 25)
    return np.flatnonzero(ok)


def make(base, cat, g):
    """base: (204,) standing pose. Returns (204,) pose with new legs and a lean in [3:6]."""
    c = CATS[cat]
    p = base.copy()
    p[:6] = 0
    u = lambda r: D(g.uniform(*r))
    free, sup = ("L", "R") if g.random() < 0.5 else ("R", "L")
    lean = u(c["lean"])
    for side, spec in ((free, c["free"]), (sup, c["sup"])):
        tw, sd, fb = HIP[side]
        p[fb] = -u(spec.get("flex", (-5, 5))) - lean  # thigh forward = negative; cancel the lean
        p[sd] = -u(spec.get("side", (-3, 5)))  # out to the side = negative
        p[tw] = u(spec.get("twist", (-15, 15)))
        p[KNEE[side]] = u(spec.get("knee", (0, 10)))
        for a in ANKLE[side]:
            p[a] = u((-12, 12))
    rot = np.array([lean, 0.0, 0.0])
    if "roll" in c:  # side leg raise: lean the body away from the raised leg
        rot[2] = u(c["roll"]) * (1 if free == "L" else -1)
    p[3:6] = rot
    return p


# ------------------------------------------------------------------ movement progressions (videos)
# A sequence is a list of keyframes. Each keyframe: legs L/R as (thigh forward deg, out-to-side deg, knee bend deg),
# lean (deg, + forward), arms (0 = arms of pose A, 1 = arms of pose B, e.g. raised), air (m above the floor at that
# key; rising from or falling to the floor follows a ballistic arc), dur (s to reach this key).
ARM_IDX = np.r_[30:50, 66:134]  # arm and hand parameters (probed: right arm 30-39, left arm 40-49, hands 66+)


def _legs(p, L, R, lean):
    for side, (fl, sd, kn) in (("L", L), ("R", R)):
        tw, s_, fb = HIP[side]
        p[fb] = -D(fl) - D(lean)
        p[s_] = -D(sd)
        p[KNEE[side]] = D(kn)


def _smooth(a):
    return a * a * (3 - 2 * a)


def render_keys(keys, base_a, base_b, fps=15):
    """keys -> poses (T, 204) and air (T,) at fps. Take-off and landing halves follow a ballistic arc."""
    poses, air = [], []
    prev = keys[0]
    for k in keys[1:]:
        n = max(1, int(round(k["dur"] * fps)))
        for i in range(1, n + 1):
            a = i / n
            s = _smooth(a)
            mix = lambda x, y: (1 - s) * np.asarray(x, float) + s * np.asarray(y, float)
            p = base_a.copy()
            p[:6] = 0
            arms = float(mix(prev.get("arms", 0), k.get("arms", 0)))
            p[ARM_IDX] = (1 - arms) * base_a[ARM_IDX] + arms * base_b[ARM_IDX]
            lean = float(mix(prev.get("lean", 0), k.get("lean", 0)))
            _legs(p, mix(prev["L"], k["L"]), mix(prev["R"], k["R"]), lean)
            p[3:6] = [D(lean), 0, 0]
            a0, a1 = prev.get("air", 0.0), k.get("air", 0.0)
            if a1 > a0 and a0 == 0:  # take-off to apex: ballistic, fastest at take-off
                h = a1 * (1 - (1 - a) ** 2)
            elif a0 > a1 and a1 == 0:  # apex to landing
                h = a0 * (1 - a * a)
            else:
                h = (1 - s) * a0 + s * a1
            poses.append(p)
            air.append(h)
        prev = k
    return np.array(poses, np.float32), np.array(air, np.float32)


def U(g, lo, hi):
    return float(g.uniform(lo, hi))


def stand(g, dur=0.3, arms=0.0):
    return dict(L=(U(g, -3, 5), U(g, 2, 8), U(g, 0, 8)), R=(U(g, -3, 5), U(g, 2, 8), U(g, 0, 8)), lean=U(g, -3, 5),
                arms=arms, dur=dur)


def crouch(g, depth=1.0, dur=0.35):
    f, k = U(g, 45, 80) * depth, U(g, 70, 110) * depth
    return dict(L=(f, U(g, 5, 12), k), R=(f + U(g, -5, 5), U(g, 5, 12), k + U(g, -8, 8)), lean=U(g, 15, 35) * depth,
                arms=0.0, dur=dur)


def push(g, dur=0.15):
    return dict(L=(U(g, -8, 2), U(g, 3, 8), U(g, 0, 8)), R=(U(g, -8, 2), U(g, 3, 8), U(g, 0, 8)), lean=U(g, 0, 8),
                arms=1.0, dur=dur)


FLIGHT = {  # leg shape at the top of a jump
    "straight": lambda g: dict(L=(U(g, -5, 10), U(g, 2, 10), U(g, 0, 15)), R=(U(g, -5, 10), U(g, 2, 10), U(g, 0, 15)), lean=U(g, -5, 5)),
    "knees bent": lambda g: dict(L=(U(g, 10, 40), U(g, 3, 12), U(g, 40, 80)), R=(U(g, 10, 40), U(g, 3, 12), U(g, 40, 80)), lean=U(g, 0, 10)),
    "tuck": lambda g: dict(L=(U(g, 85, 115), U(g, 5, 15), U(g, 110, 135)), R=(U(g, 85, 115), U(g, 5, 15), U(g, 110, 135)), lean=U(g, 10, 25)),
    "straddle (star)": lambda g: dict(L=(U(g, 0, 20), U(g, 35, 55), U(g, 0, 10)), R=(U(g, 0, 20), U(g, 35, 55), U(g, 0, 10)), lean=U(g, 0, 8)),
    "pike": lambda g: dict(L=(U(g, 75, 100), U(g, 3, 10), U(g, 0, 15)), R=(U(g, 75, 100), U(g, 3, 10), U(g, 0, 15)), lean=U(g, 25, 40)),
    "heels back": lambda g: dict(L=(U(g, -15, 5), U(g, 3, 10), U(g, 80, 120)), R=(U(g, -15, 5), U(g, 3, 10), U(g, 80, 120)), lean=U(g, -5, 10)),
    "split": lambda g: dict(L=(U(g, 55, 85), U(g, 0, 8), U(g, 0, 25)), R=(U(g, -40, -25), U(g, 0, 8), U(g, 10, 50)), lean=U(g, 5, 15)),
}


def land(g, dur=0.12, depth=1.0):
    f, k = U(g, 25, 55) * depth, U(g, 40, 80) * depth
    return dict(L=(f, U(g, 5, 12), k), R=(f + U(g, -5, 5), U(g, 5, 12), k), lean=U(g, 10, 25) * depth, arms=0.3, dur=dur)


def flight_time(h):
    return 2 * np.sqrt(2 * h / 9.81)


def jump(g, shape, h, arms=1.0):
    """One jump: crouch -> push -> flight (shape at the apex) -> landing. Returns keyframes after the start pose."""
    top = dict(FLIGHT[shape](g), arms=arms)
    t = flight_time(h)
    keys = [crouch(g), push(g)]
    # flight in two halves: take-off -> apex shape at height h -> landing
    keys.append(dict(top, dur=t / 2, air=h))
    keys.append(dict(land(g), dur=t / 2, air=0.0))
    return keys


def sequence(kind, g, fps=15):
    """Keyframes for a named progression."""
    ks = [stand(g)]
    if kind == "vertical jumps, growing height":
        for h, sh in zip([0.15, 0.3, 0.45], ["straight", "knees bent", "straight"]):
            ks += jump(g, sh, h) + [stand(g, 0.4)]
    elif kind == "tuck jumps":
        for h in (0.35, 0.5):
            ks += jump(g, "tuck", h) + [stand(g, 0.4)]
    elif kind == "star jumps":
        for h in (0.25, 0.4):
            ks += jump(g, "straddle (star)", h) + [stand(g, 0.4)]
    elif kind == "trampoline bounces":  # continuous bouncing, rising height, a different shape at each top
        ks += [crouch(g, 0.5, 0.25)]
        for h, sh in zip([0.3, 0.55, 0.8, 1.1, 0.8], ["straight", "straight", "tuck", "straddle (star)", "pike"]):
            t = flight_time(h)
            ks += [push(g, 0.1), dict(FLIGHT[sh](g), arms=1.0, dur=t / 2, air=h),
                   dict(land(g, depth=0.7), dur=t / 2, air=0.0)]
        ks += [crouch(g, 0.6, 0.2), stand(g, 0.4)]
    elif kind == "trampoline seat drop":
        h = 0.5
        t = flight_time(h)
        seat = dict(L=(U(g, 80, 95), 5, U(g, 0, 15)), R=(U(g, 80, 95), 5, U(g, 0, 15)), lean=U(g, -25, -10), arms=0.2)
        ks += [crouch(g, 0.5, 0.25), push(g, 0.1), dict(FLIGHT["straight"](g), arms=1.0, dur=t / 2, air=h),
               dict(seat, dur=t / 2, air=0.0), dict(seat, dur=0.2, air=0.0), dict(push(g), dur=0.25, air=0.25),
               dict(land(g, depth=0.6), dur=0.25, air=0.0), stand(g, 0.4)]
    elif kind == "hops on one foot":
        free = (U(g, 10, 40), U(g, 3, 10), U(g, 60, 100))
        for i in range(4):
            sup_c = (U(g, 25, 45), U(g, 3, 8), U(g, 40, 70))
            ks += [dict(L=sup_c, R=free, lean=U(g, 10, 20), arms=0.2, dur=0.25, air=0.0),
                   dict(L=(0, 5, U(g, 0, 15)), R=free, lean=U(g, 0, 8), arms=0.6, dur=0.15, air=0.0),
                   dict(L=(U(g, 5, 20), 5, U(g, 10, 30)), R=free, lean=5, arms=0.6, dur=0.15, air=U(g, 0.1, 0.2)),
                   dict(L=sup_c, R=free, lean=15, arms=0.2, dur=0.15, air=0.0)]
        ks += [stand(g, 0.4)]
    elif kind == "split leaps":
        for h in (0.3, 0.45):
            ks += jump(g, "split", h) + [stand(g, 0.4)]
    elif kind == "high knees, getting higher":
        for i, lift in enumerate([30, 50, 70, 90, 105, 105]):
            up = (lift, U(g, 2, 8), U(g, 70, 120))
            down = (U(g, -5, 5), U(g, 2, 8), U(g, 5, 20))
            L, R = (up, down) if i % 2 else (down, up)
            ks += [dict(L=L, R=R, lean=U(g, -10, 0), arms=0.3, dur=0.3, air=U(g, 0.0, 0.05))]
        ks += [stand(g, 0.4)]
    elif kind == "front kicks, getting higher":
        for lift in (40, 65, 90, 105):
            ks += [dict(L=(lift, U(g, 0, 8), U(g, 0, 20)), R=(0, 5, U(g, 5, 20)), lean=U(g, -20, -5), arms=0.3, dur=0.35),
                   stand(g, 0.35)]
    return ks
