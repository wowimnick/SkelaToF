"""how much fast motion (faster than ~2 Hz: what is left after a 0.5 s moving average) survives, held-out 30 fps
clips with motion: truth / frame model / temporal, mm.  usage: python temporal_fast.py a.pt [b.pt ...]"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys
import numpy as np
import torch
import temporal_net as T
import temporal_watch as W

C = torch.load(W.CACHE, weights_only=False)


def hp(A, k=15):
    A = np.nan_to_num(A)
    m = np.apply_along_axis(lambda x: np.convolve(x, np.ones(k) / k, "same"), 0, A)
    return np.std((A - m)[k:-k], 0)


def feats(A, ok):
    A = A[ok]
    pel = A[:, [9, 10]].mean(1, keepdims=True)
    return np.array([hp(A[:, [13, 14], 1]).mean(), hp(A[:, [11, 12], 1]).mean(),
                     hp((A[:, [21, 22]] - pel).reshape(len(A), -1)).mean()]) * 1000


for name in sys.argv[1:]:
    net = T.TemporalNet().eval()
    net.load_state_dict(torch.load(name, map_location="cpu")["model"])
    R = []
    for tk in C["takes"]:
        if not any(s in tk["name"] for s in ("jog", "walk")):
            continue
        Q = T.run_causal(net, tk["P"], tk["V"], tk["pres"], tk["cam"])
        ok = np.isfinite(tk["G"]).all((1, 2))
        R.append([feats(tk["G"], ok), feats(tk["P"], ok), feats(Q, ok)])
    g, p, q = np.mean(R, 0)
    print(f"{name}: jog/walk fast motion kept by the temporal net (truth = 100%): feet {q[0] / g[0]:.0%}, knees "
          f"{q[1] / g[1]:.0%}, wrists {q[2] / g[2]:.0%}   (frame model: {p[0] / g[0]:.0%} / {p[1] / g[1]:.0%} / {p[2] / g[2]:.0%})")
