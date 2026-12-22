"""score temporal checkpoints on the held-out 30 fps clips (temporal_watch cache): all frames, wrong foot, jitter, jog
usage: python temporal_score.py a.pt [b.pt ...]"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import sys
import numpy as np
import torch
import temporal_net as T
import temporal_watch as W

C = torch.load(W.CACHE, weights_only=False)
torch.set_num_threads(4)
for name in sys.argv[1:]:
    net = T.TemporalNet().eval()
    net.load_state_dict(torch.load(name, map_location="cpu")["model"])
    res, _ = W.evaluate(net, C["takes"], [])
    m, r = res["real_mean"], res["real"]
    jog = [v for k, v in r.items() if "jog" in k]
    print(f"{name}: all frames {m['raw_all']:.1f} -> {m['temporal_all']:.1f} mm (Azure {m['azure_all']:.1f}) | good frames "
          f"{m['raw']:.1f} -> {m['temporal']:.1f} | wrong foot {m['wf_raw']:.1%} -> {m['wf_tmp']:.1%} (Azure {m['wf_az']:.1%}) | "
          f"jitter {m['j_raw']:.0f} -> {m['j_tmp']:.0f} (truth {m['j_truth']:.0f}) | jog {np.mean([v['raw_all'] for v in jog]):.0f} -> "
          f"{np.mean([v['temporal_all'] for v in jog]):.0f}", flush=True)
