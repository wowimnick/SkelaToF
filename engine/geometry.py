"""Camera geometry: mounting orientation (rotate / flip), the GPU remap to the model grid, floor detection and the world
frame sent to Unity.

Frames:
  physical camera  x right, y down, z forward (metres), as the sensor is mounted
  virtual camera   what the model sees: the physical camera rotated / mirrored by the mounting setting, so people are
                   upright; ray_virtual = A @ ray_physical
  world (Unity)    left-handed: x right, y up (floor normal), z forward (camera view direction along the floor);
                   origin = point on the floor below the camera, plus the user's offset / yaw
  gravity (temporal net)  right-handed version of the world frame (x = -x_unity)
"""
import math

import numpy as np
import torch

from skeleton import CX, CY, FX, FY, H, W


def orientation_matrix(rotate_deg=0, flip_h=False, flip_v=False):
    """A (3, 3): physical ray -> virtual ray. rotate_deg: clockwise image rotation (0 / 90 / 180 / 270), then flips"""
    k = int(round(rotate_deg / 90)) % 4
    R = np.eye(3)
    r90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # clockwise 90 in the image (y down)
    for _ in range(k):
        R = r90 @ R
    F = np.diag([-1.0 if flip_h else 1.0, -1.0 if flip_v else 1.0, 1.0])
    return F @ R


def is_mirrored(A):
    return np.linalg.det(A) < 0


class Remap:
    """one gather per frame on the GPU: source image (any size / intrinsics / lens distortion) -> model grid, with the
    mounting orientation applied. Nearest neighbour (depth must not be interpolated across edges)."""

    def __init__(self, src_w, src_h, K, dist, A, dev="cuda"):
        import cv2
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        rays_v = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u)], -1).reshape(-1, 3)
        rays_p = rays_v @ A  # A orthogonal: A^-1 = A^T, so ray_p = A^T ray_v  (row form: ray_v @ A)
        if dist is None or not np.any(dist):
            us = K[0, 0] * rays_p[:, 0] / rays_p[:, 2] + K[0, 2]
            vs = K[1, 1] * rays_p[:, 1] / rays_p[:, 2] + K[1, 2]
        else:
            pts, _ = cv2.projectPoints(rays_p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.asarray(dist, float))
            us, vs = pts[:, 0, 0], pts[:, 0, 1]
        ui, vi = np.round(us).astype(np.int64), np.round(vs).astype(np.int64)
        ok = (ui >= 0) & (ui < src_w) & (vi >= 0) & (vi < src_h)
        idx = np.where(ok, vi * src_w + ui, 0)
        self.idx = torch.as_tensor(idx, device=dev)
        self.ok = torch.as_tensor(ok, device=dev)
        self.A = A

    def __call__(self, src):
        """src (h, w) tensor on the GPU -> (H, W) on the model grid"""
        out = src.reshape(-1)[self.idx]
        return torch.where(self.ok, out, torch.zeros_like(out)).view(H, W)


def unproject(D, K, stride=4):
    """depth metres (h, w) numpy -> (n, 3) points in that camera's frame"""
    v, u = np.mgrid[0:D.shape[0]:stride, 0:D.shape[1]:stride]
    z = D[::stride, ::stride]
    m = z > 0.3
    return np.stack([(u[m] - K[0, 2]) / K[0, 0] * z[m], (v[m] - K[1, 2]) / K[1, 1] * z[m], z[m]], -1)


def fit_floor(P, up_hint=None, iters=400, thr=0.025, rng=None):
    """RANSAC plane through the points -> (n (3,), d) with n . p + d = 0, n pointing towards the camera (d > 0),
    or None. Planes facing the camera (back walls) are rejected; with up_hint, the plane must roughly face it."""
    rng = rng or np.random.default_rng(0)
    if len(P) < 500:
        return None
    best, best_n = None, 0
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        if abs(n[2]) > 0.85:  # faces the camera: a wall, not the floor
            continue
        d = -n @ s[0]
        if d < 0:
            n, d = -n, -d
        if up_hint is not None and n @ up_hint < 0.6:
            continue
        if d < 0.3:  # camera must be at least 30 cm above the plane
            continue
        inl = np.abs(P @ n + d) < thr
        c = int(inl.sum())
        if c > best_n:
            best_n, best = c, (n, d)
    if best is None or best_n < 300:
        return None
    n, d = best
    Q = P[np.abs(P @ n + d) < thr]  # refine: least squares on the inliers
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    n2 = vt[2] * np.sign(vt[2] @ n)
    return n2, float(-n2 @ c), best_n / len(P)


def mount_up(A):
    """the up direction in the PHYSICAL camera frame implied by the mounting setting A (people are upright in the
    virtual view, whose up is -y): up_phys = A^T (0, -1, 0)"""
    return A.T @ np.array([0.0, -1.0, 0.0])


def fit_floor_level(P, up_hint=None):
    """floor for a sensor mounted upright or upside down (normal within ~53 deg of the image's vertical axis). Walls are
    ignored even when they show more points than the floor.

    up_hint (physical frame, e.g. mount_up(A) from the mounting setting): only surfaces facing that way are considered.
    Without it both ways are tried and upside down wins only with clearly more support - only for the explicit "detect
    mounting" action, never for the automatic floor: in a room whose floor returns no depth (dark carpet) the ceiling
    is the biggest level surface and would be taken for the floor of an upside-down sensor.

    The biggest level surface is not always the floor (a table or counter in front of the people can show more points):
    surfaces parallel to it and lower down are searched too, and the lowest one with enough support wins."""
    if up_hint is not None:
        best = fit_floor(P, up_hint=np.asarray(up_hint, float))
    else:
        up = fit_floor(P, up_hint=np.array([0.0, -1.0, 0.0]))
        dn = fit_floor(P, up_hint=np.array([0.0, 1.0, 0.0]))
        best = dn if dn is not None and (up is None or dn[2] > 3 * up[2]) else up
    if best is None:
        return None
    n0, d0, f0 = best
    total = len(P)
    low = best
    for _ in range(2):
        n, d = low[0], low[1]
        below = P[(P @ n + d) < -0.15]  # beyond the current surface, seen from the camera = lower down
        if len(below) < 500:
            break
        r = fit_floor(below, up_hint=n0, rng=np.random.default_rng(1))
        if r is None:
            break
        n2, d2, f2 = r
        support = f2 * len(below) / total
        if n2 @ n0 < 0.97 or d2 < d + 0.15 or support < 0.02:  # not parallel / not lower / too few points
            break
        low = (n2, d2, support)
    return low


def floor_with_gravity(P, up, bin_m=0.02, min_frac=0.02):
    """floor when the up direction is known (the sensor's accelerometer): the floor's normal IS up, only its height is
    searched. Every point's level below the camera, h = -(up . p), is histogrammed; the lowest level holding at least
    min_frac of the points (and a third of the biggest level's) is the floor (tables / beds are higher). Then refined
    by least squares on that level's points, keeping the normal within ~3 deg of up.
    -> (n, d, support) as fit_floor, or None"""
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    if len(P) < 500:
        return None
    h = -(P @ up)
    h = h[(h > 0.3) & (h < 6.0)]
    if len(h) < 300:
        return None
    edges = np.arange(0.3, 6.0 + bin_m, bin_m)
    cnt, _ = np.histogram(h, edges)
    cnt = cnt + np.r_[cnt[1:], 0] + np.r_[0, cnt[:-1]]  # 3-bin window: a tilted-by-noise floor spreads over bins
    ok = np.nonzero((cnt >= min_frac * len(P)) & (cnt >= cnt.max() / 3))[0]
    if not len(ok):
        return None
    k = ok[-1]  # the lowest qualifying level
    lvl = (edges[k] + edges[k + 1]) / 2
    Q = P[np.abs(-(P @ up) - lvl) < 0.04]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c)[2][2]
    n = n * np.sign(n @ up)
    if n @ up < 0.9986:  # more than ~3 deg off the accelerometer: trust the accelerometer
        n = up
    d = float(-n @ c)
    return n, d, float(np.sum(np.abs(P @ n + d) < 0.025)) / len(P)


FEET = [15, 16, 17, 18, 19, 20]  # big toe, small toe, heel (left, right): the joints that rest on the floor


class PeopleFloor:
    """The floor from where people stand, for rooms whose floor is out of view or returns no depth (dark carpet,
    furniture in the way). Collects the visible heel / toe joints of confident upright detections (physical camera
    frame) and the people's up direction (hip centre -> neck); fits a RANSAC plane through the feet with its normal
    within 30 deg of that up direction (= tools/floor_from_feet.py, online). FOOT_H: how far the foot joints sit above
    the floor on average (measured on the EgoBody room whose floor the depth shows)."""
    MIN_DET, FOOT_H, THR = 90, 0.035, 0.04
    REFIT = (300, 600)  # refit with more people seen (~5 / ~10 s of two people), then stop

    def __init__(self, max_det=600):
        self.feet, self.ups, self.ground, self.max_det = [], [], [], max_det

    def __len__(self):
        return len(self.ups)

    def add(self, P, vis, score):
        """P (30, 3) physical camera frame, vis (30,), score"""
        if score < 0.8 or len(self.ups) >= self.max_det:
            return
        hip = (P[9] + P[10]) / 2
        u = P[29] - hip
        torso = np.linalg.norm(u)
        if torso < 0.15:
            return
        u = u / torso
        self.ups.append(u)
        f = [P[j] for j in FEET if vis[j] > 0.7]
        if f:
            self.feet.append(np.array(f))
        # ground under a person whose feet are hidden (behind a workbench): hip minus the leg the model predicts
        # (thigh + shin + 7 cm ankle height) along the body axis, assuming straight legs as the engine did before.
        # Hidden legs are often predicted bent (the model reads the bench's depth), which looks the same as sitting,
        # so no posture filter: the fit takes the higher end of these estimates and uses them only without visible feet
        leg = np.mean([np.linalg.norm(P[h] - P[k]) + np.linalg.norm(P[k] - P[a]) for h, k, a in ((9, 11, 13), (10, 12, 14))])
        self.ground.append((hip, leg + 0.07))  # the ground is this far below the hip, straight down

    def up(self):
        u = np.mean(self.ups, 0)
        return u / np.linalg.norm(u)

    def fit(self, rng=None, gravity=None, level=None):
        """-> (n, d, info) or None (too few visible feet, or the feet do not lie on one plane).
        gravity: the up direction from the sensor's accelerometer, if known: then only the height is fitted.
        level: the normal of a measured level surface (even a table top is parallel to the floor), used for the tilt
        when the feet are hidden (people leaning over a workbench tilt their body axis)"""
        if len(self.ups) < self.MIN_DET:
            return None
        if len(self.feet) < self.MIN_DET // 2:  # feet mostly hidden: the people's leg length gives the height
            if len(self.ground) < self.MIN_DET // 2:
                return None
            n = gravity if gravity is not None else level if level is not None else self.up()
            n = np.asarray(n, float) / np.linalg.norm(n)
            h = np.array([-(hp @ n) + lg for hp, lg in self.ground])  # straight down from the hip by the leg length
            d = float(np.percentile(h, 25))  # the higher end: an over-estimated leg must not sink the floor
            if d < 0.3:
                return None
            at = np.mean([hp for hp, _ in self.ground], 0)
            return n, d, dict(people_frames=len(self.ups), foot_points=0, support=None, at=at.round(3).tolist(),
                              spread_m=None, from_legs=True, gravity=gravity is not None)
        rng = rng or np.random.default_rng(0)
        F = np.concatenate(self.feet)
        if gravity is not None:
            n = np.asarray(gravity, float) / np.linalg.norm(gravity)
            h = -(F @ n)  # each foot point's level below the camera
            edges = np.arange(h.min() - 0.02, h.max() + 0.04, 0.02)
            cnt, _ = np.histogram(h, edges)
            cnt = cnt + np.r_[cnt[1:], 0] + np.r_[0, cnt[:-1]]
            k = np.nonzero(cnt >= 0.6 * cnt.max())[0][-1]  # the lowest well-supported level (hidden feet sit higher)
            lvl = (edges[k] + edges[k + 1]) / 2
            on = np.abs(h - lvl) < self.THR
            if on.sum() < 0.3 * len(F):
                return None
            d = float(np.mean(h[on])) + self.FOOT_H
            return n, d, dict(people_frames=len(self.ups), foot_points=len(F), support=round(float(on.mean()), 3),
                              spread_m=None, gravity=True, at=F[on].mean(0).round(3).tolist())
        # reference "up": a measured level surface beats the people's body axis, which bending / leaning people tilt
        up = np.asarray(level, float) / np.linalg.norm(level) if level is not None else self.up()
        cF = F.mean(0)
        best, best_n, cands = None, 0, []
        for _ in range(600):
            s = F[rng.choice(len(F), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-6:
                continue
            n = n / np.linalg.norm(n)
            n = n * np.sign(n @ up)
            if n @ up < 0.87:
                continue
            d = -n @ s[0]
            c = int((np.abs(F @ n + d) < self.THR).sum())
            cands.append((c, n, d))
            if c > best_n:
                best_n, best = c, (n, d)
        if best is None or best_n < 0.3 * len(F):
            return None
        # hidden feet (behind a table, under a desk) are guessed too high, never too low: of the planes with good
        # support, the lowest AT THE PEOPLE (their feet's centre highest above it) is the floor. (Judged at the camera, a
        # steeply tilted plane through feet a few metres away would look lowest.)
        good = [(float(n @ cF + d), n, d) for c, n, d in cands if c >= 0.6 * best_n]
        _, n, d = max(good, key=lambda t: t[0])
        Q = F[np.abs(F @ n + d) < self.THR]
        c = Q.mean(0)
        sv = np.linalg.svd(Q - c, compute_uv=False) / np.sqrt(len(Q))
        n2 = np.linalg.svd(Q - c)[2][2]
        n2 = n2 * np.sign(n2 @ up)
        if sv[1] < 0.25:  # feet along a line or in one spot: the tilt is not determined; use the reference up
            n2 = up
        d2 = float(-n2 @ c) + self.FOOT_H
        if d2 < 0.3:
            return None
        return n2, d2, dict(people_frames=len(self.ups), foot_points=len(F), support=round(best_n / len(F), 3),
                            spread_m=round(float(sv[1]), 2), at=c.round(3).tolist())


def floor_agrees(a, b, max_deg=6.0, max_dh=0.12):
    """two floors (n, d) in the same frame: same within max_deg tilt and max_dh height (at the camera)"""
    na, nb = np.asarray(a[0], float), np.asarray(b[0], float)
    ang = math.degrees(math.acos(np.clip(na @ nb / np.linalg.norm(na) / np.linalg.norm(nb), -1, 1)))
    return ang <= max_deg and abs(float(a[1]) - float(b[1])) <= max_dh, ang, float(a[1]) - float(b[1])


def choose_floor(measured, people):
    """the automatic floor once people have been seen: measured = (n, d) from the depth (None if none was found),
    people = PeopleFloor.fit() result (None if not enough visible feet). The measured floor is more precise, so it is
    kept unless people stand clearly below it (it is a table or counter); with nothing measured, the people's floor is
    used. -> ("measured" | "people" | None, (n, d), (agree, tilt_deg, dh) or None)"""
    if people is None:
        return ("measured", measured, None) if measured is not None else (None, None, None)
    if measured is None:
        return "people", people[:2], None
    chk = floor_agrees(measured, people[:2])
    # the measured surface is not the floor when people's feet are clearly below it (a table, a counter); feet above
    # it are not evidence (a platform, or hidden feet guessed too high), and the measured tilt is the more precise one.
    # 0.30 m: tables and counters are higher; people's feet alone can be off by 20-30 cm at the edge of the view
    at = (people[2] or {}).get("at") if len(people) > 2 else None
    if at is not None:  # how far below the measured surface the people's floor is, where the people are
        at = np.asarray(at, float)
        # height of the people's position above each plane: above the people's floor minus above the measured surface
        below = float(np.asarray(people[0], float) @ at + float(people[1])) - float(np.asarray(measured[0], float) @ at + float(measured[1]))
    else:
        below = float(people[1]) - float(measured[1])
    return ("people", people[:2], chk) if below > 0.30 else ("measured", measured, chk)


def world_from_floor(n, d, yaw_deg=0.0, offset=(0.0, 0.0, 0.0)):
    """floor plane in the physical camera frame -> (Rw (3,3), tw (3,)) with p_world = Rw p_cam + tw (Unity, left-handed)"""
    up = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    fwd = z - (z @ up) * up
    if np.linalg.norm(fwd) < 1e-3:  # looking straight down: use the image's up direction
        fwd = np.array([0.0, -1.0, 0.0]) - (np.array([0.0, -1.0, 0.0]) @ up) * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    R = np.stack([right, up, fwd])
    o = -d * up  # camera origin projected onto the floor
    t = -R @ o
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return Y @ R, Y @ t + np.asarray(offset, float)


def default_world(height=1.2, tilt_deg=-10.0):
    """no floor found: assume an upright camera at `height` metres pitched down by tilt"""
    a = math.radians(-tilt_deg)  # a > 0: looking down
    up = np.array([0.0, -math.cos(a), -math.sin(a)])  # looking down: world up points slightly backwards (-z)
    return up, height


def camera_pose_report(n, d):
    up = n / np.linalg.norm(n)
    pitch = math.degrees(math.asin(np.clip(up[2], -1, 1)))  # negative = looking down
    roll = math.degrees(math.atan2(up[0], -up[1]))
    return dict(height_m=round(float(d), 3), pitch_deg=round(pitch, 1), roll_deg=round(roll, 1))


def suggest_rotation(up_phys):
    """mounting rotation (0 / 90 / 180 / 270) that makes the floor normal point up in the model's view"""
    best = max(range(4), key=lambda k: -(orientation_matrix(90 * k) @ up_phys)[1])
    return 90 * best
