"""Simulated EMPTY scenes as a fixed camera sees them: one scene, many frames (fresh sensor noise each frame).
kinds: room (furnished rooms, normal mounts), high (wall/ceiling mounts 2.2-3.2 m looking down steeply),
tramp (trampoline parks: dark mesh beds, pads, safety nets, foam pits; the jumpers removed)
-> <KJT_TEST_OUT>/fp_test/sim_<kind>.npz  depth (S, n, H, W) u16 mm, ir (S, n, H, W) u16, bg (S, H, W) u16, K"""
import os as _os
import copy, math, os, sys
import numpy as np, torch
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
sys.path.insert(0, D); os.chdir(D)
import _bootstrap  # noqa: E402,F401
import depth_sim
from depth_sim import DepthSim
from model_depth import CX, CY, FX, FY
OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\fp_test")
N_FR, CH = 150, 10
kinds = {"room": 10, "high": 6, "tramp": 8}
# empty scenes need no poses (the pose bank is no longer on disk): set the simulator up without one
sim = DepthSim.__new__(DepthSim)
sim.dev = "cuda"
sim.pose = np.zeros((1, 10), np.float32); sim.shape = np.zeros((1, 10), np.float32); sim.air = np.zeros(1, np.float32)
sim.gen_lo = None
sim.body = None
sim.rng = np.random.default_rng(1234)
sim.gen = torch.Generator(device="cuda"); sim.gen.manual_seed(99)
sim.ir_rng = np.random.default_rng(1234 + 7919)
sim.ir_gen = torch.Generator(device="cuda"); sim.ir_gen.manual_seed(77)
sim.n_people = 0
orig = sim.sample_scene
for kind, ns in kinds.items():
    dep, irs, bgs, meta = [], [], [], []
    tries = 0
    while len(dep) < ns:
        tries += 1
        depth_sim.CAM_WIDE = 1 if kind == "high" else 0
        sim.force = "tramp" if kind == "tramp" else None
        sc = orig()
        sc["people"] = []
        h = float(sc["cam"][1])
        R = sc["Rwc"]
        pitch = math.degrees(math.asin(max(-1, min(1, float(-R[1, 2]) if False else 0))))  # (not used)
        if kind == "high" and h < 2.2:
            continue
        sim.sample_scene = lambda sc=sc: copy.deepcopy(sc)
        d_, i_, b_ = [], [], None
        for c in range(N_FR // CH):
            x, t, raw = sim.batch(CH, bg_p=1.0)
            d_.append((raw["noisy"].clamp(0, 65.535) * 1000).round().cpu().numpy().astype(np.uint16))
            i_.append(raw["ir"].clamp(0, 65535).round().cpu().numpy().astype(np.uint16))
            if b_ is None:
                b_ = (raw["bg"][0].clamp(0, 65.535) * 1000).round().cpu().numpy().astype(np.uint16)
        sim.sample_scene = orig
        torch.cuda.empty_cache()
        dep.append(np.concatenate(d_)); irs.append(np.concatenate(i_)); bgs.append(b_)
        meta.append(dict(h=round(h, 2), furn=len(sc["room"].get("furn", [])), boxes=len(sc["room"].get("boxes", [])),
                         nets=len(sc.get("nets", []))))
        print(kind, len(dep), meta[-1], flush=True)
    np.savez(os.path.join(OUT, f"sim_{kind}.npz"), depth=np.stack(dep), ir=np.stack(irs), bg=np.stack(bgs),
             K=np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]]), meta=np.array([str(m) for m in meta]))
