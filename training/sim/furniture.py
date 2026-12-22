"""Procedural furniture and clutter for the depth/IR simulator: triangle meshes at real-world sizes.

Why: the first test on a real Azure Kinect recording (empty office) found the model reporting office chairs as seated
people at ~0.98 confidence. The simulator only had plain boxes, so anything person-sized and not a box had always
been a person. These meshes are the negatives (and the chairs people sit on).

At 3-4 m one depth pixel is ~7 mm, so silhouettes and surfaces matter, not fine detail: each item is built from
boxes, cylinders and ellipsoids with dimensions from common furniture standards (seat height 42-55 cm, desk 72-76 cm,
five-star base radius 30-35 cm, ...). Each face carries an 850 nm reflectance: black mesh/fabric is dark, metal and
plastic mid, light wood and white paint bright, leaves bright (vegetation reflects strongly in the near IR).

All builders take a numpy Generator and return a Mesh in a local frame: origin on the floor at the item's centre,
y up, front facing +z. `place(mesh, x, z, yaw)` moves it into the world (same yaw convention as people).
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import math

import numpy as np


class Mesh:
    def __init__(self):
        self.v, self.f, self.a = [], [], []
        self.n = 0

    def add(self, v, f, alb):
        self.v.append(np.asarray(v, np.float32))
        self.f.append(np.asarray(f, np.int64) + self.n)
        self.a.append(np.full(len(f), alb, np.float32))
        self.n += len(v)
        return self

    def merge(self, other):
        for v, f, a in zip(other.v, other.f, other.a):
            self.v.append(v)
            self.f.append(f - (f.min() if len(f) else 0) + self.n)
            self.a.append(a)
            self.n += len(v)
        return self

    def arrays(self):
        if not self.v:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), np.zeros(0, np.float32)
        return np.concatenate(self.v), np.concatenate(self.f), np.concatenate(self.a)


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


_CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float32)
_BOX_F = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1],
                   [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])


def box(m, c, h, alb, R=None, cell=0.085):
    """Box centred at c with half sizes h, optionally rotated by R about its centre. Large faces are built as grids
    of cells <= `cell` m, so the rasteriser never needs them split later."""
    h = np.asarray(h, np.float32)
    if (2 * h <= cell).all():  # small box (book, slat, fin): 8 corners are enough
        s = _CORNERS * h
        if R is not None:
            s = s @ np.asarray(R, np.float32).T
        return m.add(s + np.asarray(c, np.float32), _BOX_F, alb)
    V, Fc, n0 = [], [], 0
    for ax in range(3):
        u, w = [k for k in range(3) if k != ax]
        nu, nw = max(1, int(np.ceil(2 * h[u] / cell))), max(1, int(np.ceil(2 * h[w] / cell)))
        gu, gw = np.meshgrid(np.linspace(-h[u], h[u], nu + 1), np.linspace(-h[w], h[w], nw + 1), indexing="ij")
        idx = np.arange((nu + 1) * (nw + 1)).reshape(nu + 1, nw + 1)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        for sgn in (-1, 1):
            p = np.zeros((gu.size, 3), np.float32)
            p[:, u], p[:, w], p[:, ax] = gu.ravel(), gw.ravel(), sgn * h[ax]
            V.append(p)
            Fc.append(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) + n0)
            n0 += len(p)
    s = np.concatenate(V)
    if R is not None:
        s = s @ np.asarray(R, np.float32).T
    return m.add(s + np.asarray(c, np.float32), np.concatenate(Fc), alb)


def cyl(m, p0, p1, r0, alb, r1=None, n=10, caps=True):
    """Cylinder / frustum from p0 to p1 with radii r0 (at p0) and r1 (at p1)."""
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    r1 = r0 if r1 is None else r1
    ax = p1 - p0
    L = np.linalg.norm(ax)
    if L < 1e-6:
        return m
    ax = ax / L
    t = np.array([1, 0, 0], np.float32) if abs(ax[0]) < 0.9 else np.array([0, 0, 1], np.float32)
    u = np.cross(ax, t)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    ns = max(1, int(np.ceil(L / 0.085)))
    ts = np.linspace(0, 1, ns + 1)
    v = [p0 + t * (p1 - p0) + (r0 + t * (r1 - r0)) * ring for t in ts]
    v = np.concatenate(v + [np.stack([p0, p1])]).astype(np.float32)
    f = []
    for k in range(ns):
        for i in range(n):
            j = (i + 1) % n
            a0, b0 = k * n, (k + 1) * n
            f += [[a0 + i, a0 + j, b0 + j], [a0 + i, b0 + j, b0 + i]]
    if caps:
        c0, c1 = (ns + 1) * n, (ns + 1) * n + 1
        for i in range(n):
            j = (i + 1) % n
            f += [[c0, j, i], [c1, ns * n + i, ns * n + j]]
    return m.add(v, f, alb)


def ellipsoid(m, c, r, alb, nlat=5, nlon=8):
    r = np.asarray(r, np.float32)
    v = [[0, -1, 0]]
    for i in range(1, nlat):
        th = -math.pi / 2 + math.pi * i / nlat
        for j in range(nlon):
            ph = 2 * math.pi * j / nlon
            v.append([math.cos(th) * math.cos(ph), math.sin(th), math.cos(th) * math.sin(ph)])
    v.append([0, 1, 0])
    v = np.array(v, np.float32) * r + np.asarray(c, np.float32)
    f, top = [], len(v) - 1
    for j in range(nlon):
        f.append([0, 1 + (j + 1) % nlon, 1 + j])
    for i in range(nlat - 2):
        a0, b0 = 1 + i * nlon, 1 + (i + 1) * nlon
        for j in range(nlon):
            j1 = (j + 1) % nlon
            f += [[a0 + j, a0 + j1, b0 + j1], [a0 + j, b0 + j1, b0 + j]]
    last = 1 + (nlat - 2) * nlon
    for j in range(nlon):
        f.append([last + j, last + (j + 1) % nlon, top])
    return m.add(v, f, alb)


def subdivide(v, f, a, max_edge=0.09):
    """Split faces along their longest edge until every edge is <= max_edge (m). The depth rasteriser handles
    triangles up to 128 px across; 9 cm stays under that down to ~0.4 m from the camera."""
    v = [v]
    nv = len(v[0])
    while True:
        P = np.concatenate(v)
        e = np.stack([np.linalg.norm(P[f[:, 1]] - P[f[:, 0]], axis=1), np.linalg.norm(P[f[:, 2]] - P[f[:, 1]], axis=1),
                      np.linalg.norm(P[f[:, 0]] - P[f[:, 2]], axis=1)], 1)
        big = e.max(1) > max_edge
        if not big.any():
            return P, f, a
        k = e[big].argmax(1)
        fb = f[big]
        fb = np.stack([np.take_along_axis(fb, ((k + s) % 3)[:, None], 1)[:, 0] for s in range(3)], 1)  # longest = (0,1)
        mid = (P[fb[:, 0]] + P[fb[:, 1]]) / 2
        idx = nv + np.arange(len(fb))
        nv += len(fb)
        v.append(mid.astype(np.float32))
        new = np.concatenate([np.stack([fb[:, 0], idx, fb[:, 2]], 1), np.stack([idx, fb[:, 1], fb[:, 2]], 1)])
        f = np.concatenate([f[~big], new])
        a = np.concatenate([a[~big], a[big], a[big]])


def place(mesh, x, z, yaw):
    if getattr(mesh, "_sub", None) is None:  # subdivision depends only on the shape: do it once per item
        mesh._sub = subdivide(*mesh.arrays())
    v, f, a = mesh._sub
    return v @ _rot_y(yaw).T + np.array([x, 0, z], np.float32), f, a


# ------------------------------------------------------------------ reflectances at 850 nm (randomised widely)
def dark(g):  # black mesh, black fabric, black plastic
    return float(g.uniform(0.03, 0.18))


def fabric(g):
    return float(g.uniform(0.05, 0.7))


def metal(g):  # brushed metal / chrome reads mid in diffuse IR
    return float(g.uniform(0.1, 0.6))


def wood(g):
    return float(g.uniform(0.2, 0.8))


def screen(g):  # glass / black panels
    return float(g.uniform(0.02, 0.08))


def leaf(g):  # vegetation is bright in the near IR
    return float(g.uniform(0.4, 0.75))


# ------------------------------------------------------------------ items
def office_chair(g, seat_h=None, jacket=None):
    """Task chair: five-star base on casters, gas lift, seat, shaped backrest, optional arms/headrest/jacket."""
    m = Mesh()
    sh = seat_h if seat_h is not None else g.uniform(0.42, 0.55)
    sw, sd, st = g.uniform(0.46, 0.54), g.uniform(0.44, 0.50), g.uniform(0.06, 0.10)
    up_a, base_a = (dark(g), metal(g)) if g.random() < 0.7 else (fabric(g), dark(g))
    R, phi = g.uniform(0.30, 0.35), g.uniform(0, 2 * math.pi)
    cyl(m, [0, 0.05, 0], [0, 0.14, 0], 0.05, base_a, n=8)
    for k in range(5):
        a = phi + 2 * math.pi * k / 5
        tip = [R * math.cos(a), 0.06, R * math.sin(a)]
        cyl(m, [0, 0.10, 0], tip, 0.022, base_a, r1=0.016, n=6)
        ellipsoid(m, [tip[0], 0.03, tip[2]], [0.03, 0.03, 0.025], dark(g), 3, 6)
    cyl(m, [0, 0.13, 0], [0, sh - st - 0.04, 0], g.uniform(0.022, 0.035), base_a, n=8)
    box(m, [0, sh - st - 0.025, 0], [0.11, 0.025, 0.12], dark(g))
    box(m, [0, sh - st / 2, 0.01], [sw / 2, st / 2, sd / 2], up_a)
    # backrest: centre panel plus two side wings angled forward (a curved shell at 7 mm/pixel)
    hb = g.uniform(0.55, 0.78) if g.random() < 0.45 else g.uniform(0.38, 0.55)
    bw, bt = g.uniform(0.40, 0.50), g.uniform(0.03, 0.08)
    b0 = sh + g.uniform(0.04, 0.16)
    tilt = math.radians(g.uniform(5, 20))
    Rb = _rot_x(-tilt)
    zc = -sd / 2 + 0.03 - math.sin(tilt) * hb / 2
    cen = np.array([0, b0 + hb / 2, zc], np.float32)
    box(m, cen, [bw * 0.32, hb / 2, bt / 2], up_a, Rb)
    wing = math.radians(g.uniform(12, 28))
    for sgn in (-1, 1):
        Rw = _rot_y(-sgn * wing) @ Rb
        off = np.array([sgn * (bw * 0.32 + bw * 0.09 * math.cos(wing)), 0, bw * 0.09 * math.sin(wing)], np.float32)
        box(m, cen + off, [bw * 0.09, hb / 2 * 0.95, bt / 2], up_a, Rw)
    box(m, [0, (sh + b0) / 2, -sd / 2 + 0.02], [0.03, (b0 - sh) / 2 + 0.03, 0.02], base_a)  # spine
    if hb > 0.6 and g.random() < 0.4:  # headrest
        box(m, cen + Rb @ np.array([0, hb / 2 + 0.12, -0.02], np.float32), [0.14, 0.08, 0.04], up_a, Rb)
    if g.random() < 0.6:  # armrests
        ah = sh + g.uniform(0.18, 0.26)
        for sgn in (-1, 1):
            x = sgn * (sw / 2 + 0.03)
            box(m, [x, (sh - st + ah) / 2, -0.02], [0.02, (ah - sh + st) / 2, 0.03], base_a)
            box(m, [x, ah, 0.02], [0.035, 0.015, 0.13], dark(g))
    if jacket if jacket is not None else g.random() < 0.2:  # jacket hung over the backrest
        top = cen + Rb @ np.array([0, hb / 2, 0], np.float32)
        ja, L = fabric(g), g.uniform(0.35, 0.6)
        for side in (-1, 1):
            box(m, top + np.array([0, -L / 2, side * (bt / 2 + 0.02)], np.float32), [bw / 2 + 0.04, L / 2, 0.015], ja, Rb)
        if g.random() < 0.5:
            for sgn in (-1, 1):
                cyl(m, top + [sgn * (bw / 2 + 0.03), -0.05, 0], top + [sgn * (bw / 2 + 0.06), -0.6, -0.05], 0.045, ja, n=6)
    return m


def side_chair(g, seat_h=None):
    """Four-leg dining / conference / stacking chair."""
    m = Mesh()
    sh = seat_h if seat_h is not None else g.uniform(0.43, 0.48)
    sw, sd, st = g.uniform(0.42, 0.50), g.uniform(0.42, 0.50), g.uniform(0.03, 0.06)
    a_seat, a_frame = (wood(g), wood(g)) if g.random() < 0.5 else (fabric(g), metal(g))
    lr = g.uniform(0.01, 0.02)
    for sx in (-1, 1):
        for sz in (-1, 1):
            top = [sx * (sw / 2 - 0.03), sh - st, sz * (sd / 2 - 0.03)]
            cyl(m, [top[0] * 1.08, 0, top[2] * 1.08], top, lr, a_frame, n=6)
    box(m, [0, sh - st / 2, 0], [sw / 2, st / 2, sd / 2], a_seat)
    hb = g.uniform(0.35, 0.50)
    tilt = math.radians(g.uniform(3, 12))
    Rb = _rot_x(-tilt)
    zc = -sd / 2 + 0.02 - math.sin(tilt) * hb / 2
    for sx in (-1, 1):
        box(m, [sx * (sw / 2 - 0.03), sh + hb / 2, zc], [lr, hb / 2, lr], a_frame, Rb)
    if g.random() < 0.6:  # solid back panel
        box(m, [0, sh + hb * 0.62, zc], [sw / 2 - 0.02, hb * 0.36, 0.012], a_seat, Rb)
    else:  # two rails
        for f in (0.45, 0.9):
            box(m, [0, sh + hb * f, zc], [sw / 2 - 0.02, 0.03, 0.012], a_seat, Rb)
    return m


def stool(g):
    m = Mesh()
    bar = g.random() < 0.45
    sh = g.uniform(0.62, 0.78) if bar else g.uniform(0.42, 0.50)
    r = g.uniform(0.15, 0.20)
    a = metal(g) if g.random() < 0.5 else wood(g)
    cyl(m, [0, sh - 0.04, 0], [0, sh, 0], r, fabric(g) if g.random() < 0.5 else a, n=12)
    if g.random() < 0.5:
        cyl(m, [0, 0, 0], [0, 0.02, 0], r * 1.3, a, n=12)
        cyl(m, [0, 0.02, 0], [0, sh - 0.04, 0], 0.025, a, n=8)
    else:
        for k in range(4):
            ang = math.pi / 4 + k * math.pi / 2
            cyl(m, [math.cos(ang) * r * 1.25, 0, math.sin(ang) * r * 1.25],
                [math.cos(ang) * r * 0.75, sh - 0.04, math.sin(ang) * r * 0.75], 0.015, a, n=6)
    if bar:  # foot ring
        for k in range(8):
            a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
            rr = r * 1.05
            cyl(m, [rr * math.cos(a0), 0.28, rr * math.sin(a0)], [rr * math.cos(a1), 0.28, rr * math.sin(a1)], 0.01,
                a, n=5, caps=False)
    return m


def table(g, L=None, Wd=None, h=None):
    """Rectangular (legs / panel legs) or round pedestal table; coffee-table height 25% of the time."""
    m = Mesh()
    coffee = h is None and g.random() < 0.25
    h = h if h is not None else (g.uniform(0.38, 0.48) if coffee else g.uniform(0.70, 0.76))
    a, tt = wood(g), g.uniform(0.02, 0.05)
    if L is None and g.random() < 0.2:  # round pedestal
        r = g.uniform(0.4, 0.6)
        cyl(m, [0, h - tt, 0], [0, h, 0], r, a, n=16)
        cyl(m, [0, 0.02, 0], [0, h - tt, 0], 0.05, metal(g), n=8)
        cyl(m, [0, 0, 0], [0, 0.03, 0], r * 0.6, metal(g), n=12)
        if g.random() < 0.6:
            clutter(g, m, h, r * 1.2, r * 1.2)
        m.foot = r
        return m
    L = L if L is not None else (g.uniform(0.8, 1.4) if coffee else g.uniform(0.8, 3.0))
    Wd = Wd if Wd is not None else g.uniform(0.5, 0.8 if coffee else 1.2)
    box(m, [0, h - tt / 2, 0], [L / 2, tt / 2, Wd / 2], a)
    la = metal(g) if g.random() < 0.5 else a
    if g.random() < 0.65:
        lr = g.uniform(0.02, 0.04)
        for sx in (-1, 1):
            for sz in (-1, 1):
                box(m, [sx * (L / 2 - 0.06), (h - tt) / 2, sz * (Wd / 2 - 0.06)], [lr, (h - tt) / 2, lr], la)
    else:  # two panel legs (conference / office tables)
        for sx in (-1, 1):
            box(m, [sx * (L / 2 - 0.08), (h - tt) / 2, 0], [0.025, (h - tt) / 2, Wd / 2 - 0.05], la)
        if g.random() < 0.6:  # modesty panel
            box(m, [0, h * 0.6, -Wd / 4], [L / 2 - 0.1, h * 0.25, 0.01], la)
    if g.random() < 0.65 and not getattr(g, "_no_clutter", False):
        clutter(g, m, h, L, Wd)
    m.foot = math.hypot(L, Wd) / 2
    return m


def desk(g):
    m = table(g, L=g.uniform(1.2, 1.8), Wd=g.uniform(0.6, 0.8), h=g.uniform(0.72, 0.76))
    h = 0.74
    nm = 1 if g.random() < 0.6 else 2
    for k in range(nm):
        x = 0.0 if nm == 1 else (k - 0.5) * 0.62
        w, hh = g.uniform(0.5, 0.62), g.uniform(0.30, 0.38)
        box(m, [x, h + 0.01, -0.15], [0.12, 0.01, 0.1], dark(g))
        box(m, [x, h + 0.12, -0.2], [0.025, 0.11, 0.02], dark(g))
        box(m, [x, h + 0.12 + hh / 2, -0.17], [w / 2, hh / 2, 0.015], screen(g))
    box(m, [0, h + 0.01, 0.12], [0.22, 0.01, 0.07], dark(g))
    if g.random() < 0.75:
        clutter(g, m, h, 1.1, 0.25, zoff=0.12, n=int(g.integers(1, 5)))
    if g.random() < 0.5:  # PC tower on the floor
        box(m, [0.55, 0.23, 0], [0.1, 0.23, 0.22], dark(g))
    m.foot = 0.9
    return m


def sofa(g):
    m = Mesh()
    n = 1 if g.random() < 0.4 else int(g.integers(2, 4))
    aw = g.uniform(0.12, 0.25)
    L = n * g.uniform(0.55, 0.7) + 2 * aw
    D = g.uniform(0.80, 0.95)
    sh, bh, ah = g.uniform(0.40, 0.46), g.uniform(0.72, 0.90), g.uniform(0.55, 0.68)
    a = fabric(g)
    box(m, [0, 0.03, 0], [L / 2 - 0.03, 0.03, D / 2 - 0.03], dark(g))  # feet / plinth
    box(m, [0, (0.06 + sh - 0.12) / 2, 0.02], [L / 2 - aw, (sh - 0.18) / 2, D / 2 - 0.02], a)
    cw = (L - 2 * aw) / n
    for k in range(n):
        box(m, [-L / 2 + aw + cw * (k + 0.5), sh - 0.06, 0.05], [cw / 2 - 0.01, 0.06, D / 2 - 0.12], a)
    bt = g.uniform(0.15, 0.25)
    box(m, [0, (0.06 + bh) / 2, -D / 2 + bt / 2], [L / 2, (bh - 0.06) / 2, bt / 2], a)
    for sgn in (-1, 1):
        box(m, [sgn * (L / 2 - aw / 2), (0.06 + ah) / 2, 0], [aw / 2, (ah - 0.06) / 2, D / 2], a)
    if g.random() < 0.5:  # back cushions
        for k in range(n):
            box(m, [-L / 2 + aw + cw * (k + 0.5), sh + 0.2, -D / 2 + bt + 0.08], [cw / 2 - 0.03, 0.2, 0.07], a,
                _rot_x(-0.2))
    if g.random() < 0.4:  # thrown pillow
        box(m, [g.uniform(-L / 3, L / 3), sh + 0.15, -D / 2 + bt + 0.15], [0.2, 0.2, 0.06], fabric(g), _rot_x(-0.4))
    m.foot = math.hypot(L, D) / 2
    return m


def coat_rack(g):
    """Pole stand with one to three coats hung on it: a tall, person-wide, person-high silhouette."""
    m = Mesh()
    H = g.uniform(1.7, 1.9)
    a = wood(g) if g.random() < 0.5 else metal(g)
    cyl(m, [0, 0, 0], [0, H, 0], 0.02, a, n=8)
    for k in range(3):
        ang = 2 * math.pi * k / 3
        cyl(m, [0, 0.25, 0], [0.3 * math.cos(ang), 0, 0.3 * math.sin(ang)], 0.015, a, n=6)
    for k in range(int(g.integers(1, 4))):
        ang = g.uniform(0, 2 * math.pi)
        d = np.array([math.cos(ang), 0, math.sin(ang)], np.float32)
        top = np.array([0, H - 0.08, 0], np.float32) + d * 0.12
        ca, w, L = fabric(g), g.uniform(0.38, 0.52), g.uniform(0.7, 1.1)
        R = _rot_y(-ang + math.pi / 2)
        box(m, top + [0, -0.12, 0] + d * 0.08, [w / 2, 0.1, 0.1], ca, R)  # shoulders
        box(m, top + [0, -0.22 - L / 2, 0] + d * 0.1, [w / 2 * 0.9, L / 2, g.uniform(0.06, 0.11)], ca, R)
        if g.random() < 0.6:
            for sgn in (-1, 1):
                sd = R @ np.array([sgn * w / 2, 0, 0], np.float32)
                cyl(m, top + sd + [0, -0.15, 0] + d * 0.08, top + sd * 1.05 + [0, -0.75, 0] + d * 0.08, 0.05, ca, n=6)
    m.foot = 0.35
    return m


def floor_lamp(g):
    m = Mesh()
    H = g.uniform(1.4, 1.85)
    a = metal(g)
    cyl(m, [0, 0, 0], [0, 0.03, 0], g.uniform(0.12, 0.18), a, n=12)
    if g.random() < 0.3:  # arc lamp
        p = [np.array([0, 0.03, 0]), np.array([0.05, H * 0.6, 0]), np.array([0.35, H, 0]), np.array([0.7, H * 0.9, 0])]
        for p0, p1 in zip(p[:-1], p[1:]):
            cyl(m, p0, p1, 0.012, a, n=6)
        cyl(m, p[-1] + [0, 0.05, 0], p[-1] - [0, 0.15, 0], 0.08, fabric(g), r1=0.18, n=12)
    else:
        cyl(m, [0, 0.03, 0], [0, H, 0], 0.012, a, n=6)
        cyl(m, [0, H - 0.05, 0], [0, H + g.uniform(0.2, 0.35), 0], g.uniform(0.18, 0.25), wood(g),
            r1=g.uniform(0.12, 0.2), n=12, caps=False)
    m.foot = 0.3
    return m


def plant(g):
    """Potted plant; 40% tall (1.2-2.0 m, person-height foliage)."""
    m = Mesh()
    pr, ph = g.uniform(0.12, 0.28), g.uniform(0.25, 0.6)
    cyl(m, [0, 0, 0], [0, ph, 0], pr * 0.8, fabric(g), r1=pr, n=12)
    tall = g.random() < 0.4
    top = g.uniform(1.2, 2.0) if tall else ph + g.uniform(0.3, 0.7)
    if tall:
        cyl(m, [0, ph, 0], [g.uniform(-0.1, 0.1), top - 0.3, g.uniform(-0.1, 0.1)], 0.025, wood(g), n=6)
    for _ in range(int(g.integers(6, 16))):
        y = g.uniform(ph + 0.1, top) if tall else g.uniform(ph, top)
        spread = g.uniform(0.15, 0.45)
        c = [g.uniform(-spread, spread), y, g.uniform(-spread, spread)]
        ellipsoid(m, c, g.uniform(0.08, 0.3, 3) * [1, 0.7, 1], leaf(g), 4, 7)
    m.foot = max(pr, 0.4)
    return m


def shelf(g):
    m = Mesh()
    Wd, D, H = g.uniform(0.6, 1.2), g.uniform(0.25, 0.4), g.uniform(0.8, 2.1)
    a, t = wood(g), 0.02
    for sx in (-1, 1):
        box(m, [sx * (Wd / 2 - t / 2), H / 2, 0], [t / 2, H / 2, D / 2], a)
    box(m, [0, H / 2, -D / 2 + 0.005], [Wd / 2, H / 2, 0.005], a)
    ns = max(2, int(H / g.uniform(0.3, 0.4)))
    for k in range(ns + 1):
        y = k * (H - t) / ns + t / 2
        box(m, [0, y, 0], [Wd / 2 - t, t / 2, D / 2], a)
        if k < ns and g.random() < 0.7:  # books
            x = -Wd / 2 + t
            while x < Wd / 2 - 0.08 and g.random() < 0.93:
                bw, bh = g.uniform(0.02, 0.06), g.uniform(0.15, min(0.3, (H - t) / ns - 0.03))
                box(m, [x + bw / 2, y + t / 2 + bh / 2, -0.02], [bw / 2, bh / 2, D / 2 - 0.05], fabric(g))
                x += bw + 0.002
    m.foot = math.hypot(Wd, D) / 2
    return m


def cabinet(g):
    m = Mesh()
    Wd, D, H = g.uniform(0.4, 1.2), g.uniform(0.4, 0.6), g.uniform(0.5, 1.3)
    a = wood(g) if g.random() < 0.6 else metal(g)
    box(m, [0, H / 2 + 0.02, 0], [Wd / 2, H / 2, D / 2], a)
    for k in range(int(g.integers(1, 4))):
        box(m, [0, (k + 0.5) * H / 3 + 0.02, D / 2 + 0.01], [0.06, 0.01, 0.01], metal(g))
    if g.random() < 0.4:  # TV on top
        w = g.uniform(0.9, 1.4)
        box(m, [0, H + 0.04, 0], [0.15, 0.02, 0.1], dark(g))
        box(m, [0, H + 0.08 + w * 0.29, 0], [w / 2, w * 0.28, 0.03], screen(g))
    elif g.random() < 0.6:
        clutter(g, m, H + 0.02, Wd, D)
    m.foot = math.hypot(Wd, D) / 2
    return m


def bin_(g):
    m = Mesh()
    r, h = g.uniform(0.12, 0.25), g.uniform(0.3, 0.75)
    cyl(m, [0, 0, 0], [0, h, 0], r * 0.85, fabric(g), r1=r, n=12)
    m.foot = r
    return m


def easel(g):
    """Flip chart / whiteboard easel: tripod with a board at head height."""
    m = Mesh()
    a = metal(g)
    for ang in (-0.35, 0.35):
        cyl(m, [ang, 0, 0.1], [ang * 0.5, 1.85, 0], 0.015, a, n=6)
    cyl(m, [0, 0, -0.5], [0, 1.6, 0], 0.015, a, n=6)
    box(m, [0, 1.35, 0.03], [g.uniform(0.32, 0.45), g.uniform(0.4, 0.5), 0.01], wood(g))
    m.foot = 0.5
    return m


def bag(g):
    m = Mesh()
    if g.random() < 0.5:
        ellipsoid(m, [0, 0.22, 0], [0.16, 0.22, 0.1], fabric(g))
    else:
        box(m, [0, 0.2, 0], [g.uniform(0.15, 0.3), 0.2, g.uniform(0.08, 0.15)], fabric(g))
    m.foot = 0.3
    return m


ITEMS = dict(office_chair=office_chair, side_chair=side_chair, stool=stool, table=table, desk=desk, sofa=sofa,
             coat_rack=coat_rack, floor_lamp=floor_lamp, plant=plant, shelf=shelf, cabinet=cabinet, bin=bin_,
             easel=easel, bag=bag, floor_clutter=lambda g: floor_clutter(g))
MOVABLE = {"office_chair", "side_chair", "stool", "bag", "bin", "coat_rack", "floor_lamp", "easel", "floor_clutter"}


def foot(m):
    return getattr(m, "foot", None) or 0.4


def furnish(g, people, xlim, zlim, view, style=None):
    """Furniture for one room. people: list of dicts with x, z. xlim (lo, hi) walls, zlim (near, back wall).
    view(x, z) -> True if the floor point is roughly inside the camera's view. Returns list of
    dict(kind, mesh, x, z, yaw, foot)."""
    out = []

    def free(x, z, r, slack=0.25):
        if not (xlim[0] + r < x < xlim[1] - r and zlim[0] + r < z < zlim[1] - r):
            return False
        if any((x - p["x"]) ** 2 + (z - p["z"]) ** 2 < (r + 0.3) ** 2 for p in people):
            return False
        return all((x - o["x"]) ** 2 + (z - o["z"]) ** 2 > (r + o["foot"] - slack) ** 2 for o in out)

    def free_rect(x, z, yaw, L, Wd):  # tables: people may stand right next to the edge, not inside it
        h = math.hypot(L, Wd) / 2
        if not (xlim[0] + 0.1 < x < xlim[1] - 0.1 and zlim[0] + 0.1 < z < zlim[1] - 0.1):
            return False
        R = _rot_y(yaw)
        for p in people:
            lx, _, lz = R.T @ np.array([p["x"] - x, 0, p["z"] - z], np.float32)
            if abs(lx) < L / 2 + 0.35 and abs(lz) < Wd / 2 + 0.35:
                return False
        return all((x - o["x"]) ** 2 + (z - o["z"]) ** 2 > (h + o["foot"] - 0.25) ** 2 for o in out)

    def put(kind, mesh, x, z, yaw, check=True, rect=None):
        r = foot(mesh)
        if check == "people":  # chairs at a table: only walls and people, not the table they belong to
            if not (xlim[0] + r < x < xlim[1] - r and zlim[0] + r < z < zlim[1] - r) or any(
                    (x - p["x"]) ** 2 + (z - p["z"]) ** 2 < (r + 0.3) ** 2 for p in people):
                return False
        elif rect is not None:
            if not free_rect(x, z, yaw, *rect):
                return False
        elif check and not free(x, z, r):
            return False
        out.append(dict(kind=kind, mesh=mesh, x=x, z=z, yaw=yaw, foot=r))
        return True

    def spot(tries=30):
        for _ in range(tries):
            z = g.uniform(zlim[0] + 0.3, min(zlim[1] - 0.3, 7.0))
            x = g.uniform(xlim[0] + 0.3, xlim[1] - 0.3)
            if view(x, z) or g.random() < 0.25:
                yield x, z

    style = style or g.choice(["conference", "office", "living", "mixed", "sparse"], p=[0.25, 0.25, 0.2, 0.2, 0.1])
    if style == "conference":  # table with chairs around it: the arrangement in the failing real recording
        for x, z in spot():
            L, Wd = g.uniform(1.6, 3.6), g.uniform(0.9, 1.3)
            yaw = g.uniform(-0.3, 0.3) + (math.pi / 2 if g.random() < 0.5 else 0)
            t = table(g, L=L, Wd=Wd, h=g.uniform(0.72, 0.76))
            if not put("table", t, x, z, yaw, rect=(L, Wd)):
                continue
            kind = None  # no chairs in our scenes (was: office / side chairs around the table)
            R = _rot_y(yaw)
            n = max(1, int(L / g.uniform(0.6, 0.85)))
            for side in ((-1, 1) if kind else ()):
                for k in range(n):
                    if g.random() < 0.15:
                        continue
                    lx = -L / 2 + (k + 0.5) * L / n + g.uniform(-0.08, 0.08)
                    lz = side * (Wd / 2 + g.uniform(0.15, 0.55))
                    w = R @ np.array([lx, 0, lz], np.float32)
                    cyaw = yaw + (0 if side < 0 else math.pi) + g.uniform(-0.4, 0.4)
                    if g.random() < 0.15:
                        cyaw += g.uniform(-math.pi / 2, math.pi / 2)  # swivelled away
                    ch = ITEMS[kind](g)
                    ch.foot = 0.3
                    put(kind, ch, x + float(w[0]), z + float(w[2]), cyaw, check="people")
            break
        extra = int(g.integers(0, 4))
    elif style == "office":
        for _ in range(int(g.integers(1, 4))):
            for x, z in spot(10):
                yaw = g.uniform(-math.pi, math.pi)
                if put("desk", desk(g), x, z, yaw):  # (no office chair at the desk: no chairs in our scenes)
                    break
        extra = int(g.integers(2, 6))
    elif style == "living":
        for kind in ("sofa", "sofa", "table", "cabinet"):
            if kind == "sofa" and out and g.random() < 0.5:
                continue
            for x, z in spot(10):
                if put(kind, ITEMS[kind](g), x, z, g.uniform(-math.pi, math.pi)):
                    break
        extra = int(g.integers(1, 5))
    elif style == "mixed":
        extra = int(g.integers(3, 10))
    else:
        extra = int(g.integers(0, 3))
    kinds = list(ITEMS)
    w = np.array([dict(office_chair=0, side_chair=0, stool=1.5, table=1.5, desk=1, sofa=1, coat_rack=1.5,
                       floor_lamp=1, plant=2, shelf=1, cabinet=1, bin=1, easel=0.7, bag=1, floor_clutter=2)[k] for k in kinds])
    for _ in range(extra):
        kind = kinds[int(g.choice(len(kinds), p=w / w.sum()))]
        for x, z in spot(8):
            if put(kind, ITEMS[kind](g), x, z, g.uniform(-math.pi, math.pi)):
                break
    return out


# ------------------------------------------------------------------ wall-mounted items
# Local frame for wall items: the wall plane is z = 0, the room is +z, x runs along the wall, y up from the floor.
def picture(g):
    m = Mesh()
    w, h, d = g.uniform(0.3, 1.2), g.uniform(0.3, 0.9), g.uniform(0.015, 0.05)
    box(m, [0, g.uniform(1.2, 1.8), d / 2], [w / 2, h / 2, d / 2], float(g.uniform(0.05, 0.9)))
    return m, w


def poster(g):  # flat: changes the IR image only
    m = Mesh()
    w, h = g.uniform(0.4, 1.0), g.uniform(0.5, 1.2)
    box(m, [0, g.uniform(1.1, 1.7), 0.002], [w / 2, h / 2, 0.002], float(g.uniform(0.05, 0.9)))
    return m, w


def whiteboard(g):
    m = Mesh()
    w, h = g.uniform(1.2, 2.4), g.uniform(0.9, 1.2)
    y = g.uniform(1.3, 1.6)
    box(m, [0, y, 0.01], [w / 2, h / 2, 0.01], float(g.uniform(0.6, 0.9)))
    box(m, [0, y - h / 2 - 0.02, 0.04], [w / 2 * 0.8, 0.015, 0.04], metal(g))
    return m, w


def wall_tv(g):
    m = Mesh()
    w = g.uniform(0.9, 1.6)
    box(m, [0, g.uniform(1.2, 1.6), 0.04], [w / 2, w * 0.28, 0.03], screen(g))
    return m, w


def door(g):
    """Door with casing and handle; 35% standing open into the room (a person-height vertical slab)."""
    m = Mesh()
    w, h = g.uniform(0.8, 0.95), g.uniform(2.0, 2.15)
    ca = wood(g)
    for sx in (-1, 1):
        box(m, [sx * (w / 2 + 0.035), h / 2, 0.01], [0.035, h / 2, 0.01], ca)
    box(m, [0, h + 0.035, 0.01], [w / 2 + 0.07, 0.035, 0.01], ca)
    da = wood(g)
    if g.random() < 0.35:
        ang = g.uniform(0.3, 1.5)
        R = _rot_y(-ang)
        hinge = np.array([-w / 2, 0, 0.0], np.float32)
        box(m, hinge + R @ np.array([w / 2, h / 2, 0.02], np.float32), [w / 2, h / 2, 0.02], da, R)
        box(m, [0, h / 2, 0.002], [w / 2, h / 2, 0.002], float(g.uniform(0.01, 0.05)))  # dark opening
    else:
        box(m, [0, h / 2, 0.004], [w / 2, h / 2, 0.004], da)
        cyl(m, [w / 2 - 0.08, 1.0, 0.0], [w / 2 - 0.08, 1.0, 0.07], 0.012, metal(g), n=6)
        box(m, [w / 2 - 0.13, 1.0, 0.075], [0.06, 0.01, 0.01], metal(g))
    return m, w + 0.15


def window(g):
    """Frame and sill around glass; glass returns almost nothing to a ToF camera (invalid depth). Blinds 40%."""
    m = Mesh()
    w, h, y0 = g.uniform(0.8, 2.0), g.uniform(1.0, 1.5), g.uniform(0.8, 1.0)
    fa = wood(g)
    box(m, [0, y0 + h / 2, 0.003], [w / 2, h / 2, 0.003], 0.004)  # glass
    for sx in (-1, 1):
        box(m, [sx * w / 2, y0 + h / 2, 0.03], [0.03, h / 2 + 0.03, 0.03], fa)
    for y in (y0, y0 + h):
        box(m, [0, y, 0.03], [w / 2 + 0.03, 0.03, 0.03], fa)
    box(m, [0, y0 - 0.02, 0.1], [w / 2 + 0.08, 0.02, 0.1], fa)  # sill
    if g.random() < 0.4:  # blinds partly down
        dn = g.uniform(0.2, 1.0) * h
        ba = float(g.uniform(0.2, 0.85))
        for k in range(int(dn / 0.05)):
            box(m, [0, y0 + h - 0.03 - k * 0.05, 0.07], [w / 2 - 0.02, 0.003, 0.025], ba, _rot_x(0.5))
    return m, w + 0.2


def curtain(g):
    """Floor-length curtain: vertical folds, person height and wider (a strong false-positive candidate)."""
    m = Mesh()
    w, h, fd = g.uniform(0.6, 2.4), g.uniform(2.0, 2.6), g.uniform(0.04, 0.12)
    a = fabric(g)
    n = max(3, int(w / g.uniform(0.1, 0.18)))
    pw = w / n
    y0 = g.uniform(0.0, 0.05)
    for k in range(n):
        x0 = -w / 2 + k * pw
        z0, z1 = (0.03, 0.03 + fd) if k % 2 == 0 else (0.03 + fd, 0.03)
        v = [[x0, y0, z0], [x0 + pw, y0, z1], [x0 + pw, y0 + h, z1], [x0, y0 + h, z0]]
        m.add(v, [[0, 1, 2], [0, 2, 3]], a)
    cyl(m, [-w / 2 - 0.1, y0 + h + 0.03, 0.08], [w / 2 + 0.1, y0 + h + 0.03, 0.08], 0.012, metal(g), n=6)
    return m, w + 0.2


def wall_shelf(g):
    m = Mesh()
    w, d, y = g.uniform(0.6, 1.4), g.uniform(0.2, 0.3), g.uniform(1.1, 1.9)
    box(m, [0, y, d / 2], [w / 2, 0.012, d / 2], wood(g))
    x = -w / 2 + 0.03
    while x < w / 2 - 0.1 and g.random() < 0.85:
        bw, bh = g.uniform(0.03, 0.25), g.uniform(0.08, 0.3)
        box(m, [x + bw / 2, y + 0.012 + bh / 2, d / 2], [bw / 2, bh / 2, d / 2 - 0.03], fabric(g))
        x += bw + g.uniform(0.0, 0.15)
    return m, w


def radiator(g):
    m = Mesh()
    w, h = g.uniform(0.5, 1.5), g.uniform(0.4, 0.7)
    a = float(g.uniform(0.5, 0.85))
    for k in range(int(w / 0.06)):
        box(m, [-w / 2 + 0.03 + k * 0.06, 0.12 + h / 2, 0.06], [0.02, h / 2, 0.04], a)
    return m, w


def coat_hooks(g):
    """Hook rail at ~1.7 m with one to three coats hanging flat against the wall."""
    m = Mesh()
    n = int(g.integers(1, 4))
    w = n * g.uniform(0.35, 0.55) + 0.2
    yh = g.uniform(1.6, 1.8)
    box(m, [0, yh, 0.01], [w / 2, 0.04, 0.01], wood(g))
    for k in range(n):
        x = -w / 2 + 0.1 + (k + 0.5) * (w - 0.2) / n
        ca, cw, L = fabric(g), g.uniform(0.38, 0.5), g.uniform(0.6, 1.0)
        box(m, [x, yh - 0.12, 0.07], [cw / 2, 0.08, 0.06], ca)
        box(m, [x, yh - 0.2 - L / 2, 0.06], [cw / 2 * 0.9, L / 2, g.uniform(0.04, 0.08)], ca)
    return m, w


def wall_cabinet(g):
    m = Mesh()
    w = g.uniform(0.6, 1.8)
    box(m, [0, g.uniform(1.75, 1.95), 0.17], [w / 2, g.uniform(0.3, 0.4), 0.17], wood(g))
    return m, w


WALL_ITEMS = dict(picture=(picture, 3), poster=(poster, 1.5), whiteboard=(whiteboard, 1), wall_tv=(wall_tv, 1),
                  door=(door, 1.5), window=(window, 1.5), curtain=(curtain, 1.2), wall_shelf=(wall_shelf, 1),
                  radiator=(radiator, 0.8), coat_hooks=(coat_hooks, 0.8), wall_cabinet=(wall_cabinet, 0.6))


def decorate_walls(g, walls, xlim, zlim):
    """Items on the back wall and the two side walls. ~15% of walls stay bare; baseboards in 60% of rooms.
    walls: (axis, value) as in the simulator (axis 0 = x wall, axis 2 = z wall). Returns furnish()-style dicts."""
    out = []
    kinds = list(WALL_ITEMS)
    wts = np.array([WALL_ITEMS[k][1] for k in kinds])
    base = g.random() < 0.6
    ba = float(g.uniform(0.2, 0.9))
    for axis, val in walls:
        if axis == 2 and val > 0:  # back wall: along x, room toward -z
            lo, hi, yaw = xlim[0], xlim[1], math.pi
            at = lambda s, val=val: (s, val - 0.003)
        elif axis == 0 and val < 0:  # left wall: along z, room toward +x
            lo, hi, yaw = 1.2, zlim[1], math.pi / 2
            at = lambda s, val=val: (val + 0.003, s)
        elif axis == 0 and val > 0:  # right wall
            lo, hi, yaw = 1.2, zlim[1], -math.pi / 2
            at = lambda s, val=val: (val - 0.003, s)
        else:
            continue
        if hi - lo < 0.6:
            continue
        if base:
            m = Mesh()
            box(m, [0, 0.04, 0.008], [(hi - lo) / 2, 0.04, 0.008], ba)
            x, z = at((lo + hi) / 2)
            out.append(dict(kind="wall_base", mesh=m, x=x, z=z, yaw=yaw, foot=0.0))
        if g.random() < 0.15:
            continue  # bare wall
        used = []
        for _ in range(int(g.integers(1, 6))):
            k = kinds[int(g.choice(len(kinds), p=wts / wts.sum()))]
            m, w = WALL_ITEMS[k][0](g)
            if hi - lo < w + 0.2:
                continue
            for _ in range(10):
                c = g.uniform(lo + w / 2 + 0.05, hi - w / 2 - 0.05)
                if all(abs(c - c2) > (w + w2) / 2 + 0.05 for c2, w2 in used):
                    used.append((c, w))
                    x, z = at(c)
                    out.append(dict(kind="wall_" + k, mesh=m, x=x, z=z, yaw=yaw, foot=0.0))
                    break
    return out


# ------------------------------------------------------------------ small clutter (on tops and on the floor)
def _mug(g, m, x, y, z):
    a = float(g.uniform(0.05, 0.85))
    cyl(m, [x, y, z], [x, y + 0.095, z], 0.04, a, n=10)
    box(m, [x + 0.05, y + 0.05, z], [0.012, 0.03, 0.006], a)


def _cup(g, m, x, y, z):
    cyl(m, [x, y, z], [x, y + 0.11, z], 0.03, float(g.uniform(0.3, 0.85)), r1=0.045, n=10)


def _bottle(g, m, x, y, z):
    a = float(g.uniform(0.03, 0.6))  # clear plastic returns little
    h = g.uniform(0.15, 0.25)
    cyl(m, [x, y, z], [x, y + h, z], 0.035, a, n=10)
    cyl(m, [x, y + h, z], [x, y + h + 0.05, z], 0.015, a, n=6)


def _papers(g, m, x, y, z):
    t = g.uniform(0.001, 0.02)
    box(m, [x, y + t / 2, z], [0.105, t / 2, 0.1485], float(g.uniform(0.7, 0.9)), _rot_y(g.uniform(0, math.pi)))


def _book(g, m, x, y, z):
    t = g.uniform(0.01, 0.04)
    box(m, [x, y + t / 2, z], [g.uniform(0.07, 0.12), t / 2, g.uniform(0.1, 0.15)], fabric(g), _rot_y(g.uniform(0, math.pi)))


def _laptop(g, m, x, y, z):
    R = _rot_y(g.uniform(-math.pi, math.pi))
    a = dark(g) if g.random() < 0.6 else metal(g)
    c = np.array([x, y, z], np.float32)
    box(m, c + R @ np.array([0, 0.008, 0], np.float32), [0.16, 0.008, 0.11], a, R)
    op = math.radians(g.uniform(95, 125))
    Rs = R @ _rot_x(-(op - math.pi / 2))
    box(m, c + R @ np.array([0, 0.016, -0.11], np.float32) + Rs @ np.array([0, 0.11, 0], np.float32),
        [0.16, 0.11, 0.004], a, Rs)


def _phone(g, m, x, y, z):
    box(m, [x, y + 0.004, z], [0.037, 0.004, 0.075], dark(g), _rot_y(g.uniform(0, math.pi)))


def _small_plant(g, m, x, y, z):
    cyl(m, [x, y, z], [x, y + 0.1, z], 0.05, fabric(g), r1=0.065, n=8)
    for _ in range(int(g.integers(2, 5))):
        ellipsoid(m, [x + g.uniform(-0.05, 0.05), y + g.uniform(0.12, 0.25), z + g.uniform(-0.05, 0.05)],
                  g.uniform(0.03, 0.08, 3), leaf(g), 3, 6)


def _small_box(g, m, x, y, z):
    s = g.uniform(0.05, 0.15, 3)
    box(m, [x, y + s[1], z], s, float(g.uniform(0.1, 0.85)), _rot_y(g.uniform(0, math.pi)))


TOP_CLUTTER = [(_mug, 3), (_cup, 2), (_bottle, 2), (_papers, 3), (_book, 2), (_laptop, 1.5), (_phone, 1),
               (_small_plant, 0.8), (_small_box, 1)]


def clutter(g, m, h, L, Wd, zoff=0.0, n=None):
    """Scatter small items on a horizontal top at height h, size L (x) by Wd (z), centred at z = zoff."""
    fns = [f for f, _ in TOP_CLUTTER]
    w = np.array([w for _, w in TOP_CLUTTER])
    n = int(g.integers(1, max(2, int(L * Wd * 6)) + 1)) if n is None else n
    for _ in range(n):
        f = fns[int(g.choice(len(fns), p=w / w.sum()))]
        f(g, m, g.uniform(-L / 2 + 0.12, L / 2 - 0.12), h, zoff + g.uniform(-Wd / 2 + 0.1, Wd / 2 - 0.1))


def floor_clutter(g):
    """A small group of floor items: shoes, boxes, a ball, a bag, papers."""
    m = Mesh()
    for _ in range(int(g.integers(1, 4))):
        x, z = g.uniform(-0.35, 0.35), g.uniform(-0.35, 0.35)
        k = g.random()
        if k < 0.3:  # pair of shoes
            a, R = dark(g) if g.random() < 0.5 else fabric(g), _rot_y(g.uniform(0, math.pi))
            for sx in (-0.06, 0.06):
                box(m, np.array([x, 0.045, z], np.float32) + R @ np.array([sx, 0, 0], np.float32), [0.045, 0.045, 0.14], a, R)
        elif k < 0.55:
            _small_box(g, m, x, 0, z)
            if g.random() < 0.5:
                s = g.uniform(0.15, 0.3, 3)
                box(m, [x, s[1], z], s, float(g.uniform(0.15, 0.85)), _rot_y(g.uniform(0, math.pi)))
        elif k < 0.7:  # ball / toy
            r = g.uniform(0.06, 0.15)
            ellipsoid(m, [x, r, z], [r, r, r], float(g.uniform(0.1, 0.85)), 5, 8)
        elif k < 0.85:
            _papers(g, m, x, 0, z)
        else:
            ellipsoid(m, [x, 0.18, z], [0.15, 0.18, 0.09], fabric(g))
    m.foot = 0.45
    return m
