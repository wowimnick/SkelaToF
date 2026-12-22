r"""Strict suit-alignment check for extracted UNIPD takes (two-sided fit, see suit_sync.two_sided).
Per (take, camera): coarse horizontal search + refined shift / turn about vertical, scored on 8 frames.
Accept when the two-sided fit after correction <= ACCEPT_MM. -> <KJT_DATA>\unipd\_check.json
usage: python unipd_check.py [glob=*]"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob, json, os, sys
import numpy as np, torch
from suit_sync import two_sided
from unipd_align import person_points
ACCEPT_MM = 65.0
DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")


def check(z, nf=8):
    ok = np.flatnonzero(np.isfinite(z["suit"][:, 0]).all((1, 2)))
    if len(ok) < 4:
        return None
    idx = ok[np.linspace(0, len(ok) - 1, min(nf, len(ok))).astype(int)]
    P = person_points(z, idx, n=700)
    if P is None:
        return None
    P = torch.tensor(P, dtype=torch.float32)
    S = torch.tensor(z["suit"][idx, 0], dtype=torch.float32)
    camw = torch.tensor(z["T_world_cam"][:3, 3], dtype=torch.float32)
    piv = S[:, 0].mean(0)
    with torch.no_grad():
        b0 = [float(v) * 1000 for v in two_sided(S, P, camw)]
        best = None
        for dx in np.arange(-0.9, 0.91, 0.15):
            for dy in np.arange(-0.9, 0.91, 0.15):
                l = float(two_sided(S + torch.tensor([dx, dy, 0.], dtype=torch.float32), P, camw)[0])
                if best is None or l < best[0]:
                    best = (l, dx, dy)
    t = torch.tensor([best[1], best[2], 0.], dtype=torch.float32, requires_grad=True)
    yaw = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([t, yaw], lr=0.01)

    def moved():
        c, s = torch.cos(yaw), torch.sin(yaw)
        Rm = torch.stack([torch.stack([c, -s, torch.zeros(())]), torch.stack([s, c, torch.zeros(())]), torch.tensor([0., 0., 1.])])
        return (S - piv) @ Rm.T + piv + t
    for _ in range(80):
        opt.zero_grad()
        l = two_sided(moved(), P, camw)[0]
        l.backward()
        opt.step()
    with torch.no_grad():
        b1 = [float(v) * 1000 for v in two_sided(moved(), P, camw)]
    return dict(before_mm=round(b0[0], 1), after_mm=round(b1[0], 1), pts_to_body=round(b1[1], 1), body_to_pts=round(b1[2], 1),
                shift_m=[round(float(v), 3) for v in t.detach()], yaw_deg=round(float(np.degrees(yaw.item())), 2),
                pivot=[round(float(v), 3) for v in piv], accept=bool(b1[0] <= ACCEPT_MM))


def main(pat):
    torch.set_num_threads(3)
    out = os.path.join(DIR, "_check.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    files = sorted(glob.glob(os.path.join(DIR, f"{pat}.npz")))
    for k, f in enumerate(files):
        n = os.path.basename(f)
        if n in res:
            continue
        try:
            z = np.load(f)
            r = check(z)
        except Exception as e:
            r = dict(error=f"{type(e).__name__}: {e}")
        res[n] = r if r is not None else dict(error="too little data")
        if k % 20 == 0:
            json.dump(res, open(out, "w"), indent=0)
            acc = [v.get("accept") for v in res.values() if "accept" in v]
            print(f"{k}/{len(files)} checked, accepted {sum(acc)}/{len(acc)}", flush=True)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "*")
