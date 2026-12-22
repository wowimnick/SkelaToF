"""Generated leg / jump pose bank for training (depth_sim GEN_P): real_data/gen_bank.npz with pose, shape, air, kind.

Half single poses (leg_poses.CATS, all categories equally often; "both feet off floor" gets a random height), half
frames from the movement progressions (leg_poses.sequence: jumps, trampoline bounces, hops, high knees, kicks, ...),
every second frame at 15 fps, with the jump heights scaled 0.6-1.4x so heights are spread out. Bases: standing poses
of the training bank (their upper body and body shape); jumps blend the arms towards an arms-up pose in flight.
Children come from the simulator itself (CHILD_P reshapes any body), so no child-specific rows are needed here.

usage: python build_gen_bank.py [n=40000]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys

import numpy as np

from leg_poses import CATS, make, render_keys, sequence, standing_rows

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "..", "real_data", "gen_bank.npz")
KP_CACHE = os.path.join(HERE, "previews", "videos", "_bank_kp.npy")  # body keypoints of the training bank (leg_videos.py)
SEQS = ["vertical jumps, growing height", "tuck jumps", "star jumps", "trampoline bounces", "trampoline seat drop",
        "hops on one foot", "split leaps", "high knees, getting higher", "front kicks, getting higher"]


def main(n):
    import pickle, glob
    recs = []
    for f in sorted(glob.glob(os.path.join(HERE, "data", "full", "v2", "*.pkl"))):
        recs += pickle.load(open(f, "rb"))
    pose = np.concatenate([r["pose"] for r in recs if not bool(r["val"])]).astype(np.float32)
    shape = np.concatenate([r["shape"] for r in recs if not bool(r["val"])]).astype(np.float32)
    pose[:, :6] = 0
    kp = np.load(KP_CACHE)
    assert len(kp) == len(pose), "keypoint cache does not match the training bank (re-run leg_videos.py generated)"
    st = standing_rows(kp)
    raised = np.flatnonzero((kp[:, 21, 1] > kp[:, 0, 1]) & (kp[:, 22, 1] > kp[:, 0, 1]))
    g = np.random.default_rng(12345)
    P, S, A, K = [], [], [], []
    cats = list(CATS)
    while len(P) < n // 2:  # single poses
        ia = int(st[g.integers(len(st))])
        c = cats[len(P) % len(cats)]
        P.append(make(pose[ia], c, g))
        S.append(shape[ia])
        A.append(float(g.uniform(0.05, 0.5)) if c == "both feet off floor" else 0.0)
        K.append(c)
    while len(P) < n:  # frames of progressions
        ia = int(st[g.integers(len(st))])
        ib = int(raised[g.integers(len(raised))])
        kind = SEQS[int(g.integers(len(SEQS)))]
        seq, air = render_keys(sequence(kind, g), pose[ia], pose[ib])
        air = air * float(g.uniform(0.6, 1.4))
        for t in range(int(g.integers(2)), len(seq), 2):
            P.append(seq[t])
            S.append(shape[ia])
            A.append(float(air[t]))
            K.append(kind)
    P, S, A, K = np.array(P[:n], np.float32), np.array(S[:n], np.float32), np.array(A[:n], np.float32), np.array(K[:n])
    np.savez(OUT, pose=P, shape=S, air=A, kind=K)
    up = A > 0.05
    print(f"{len(P)} generated poses -> {OUT}: {up.sum()} in the air ({up.mean() * 100:.0f}%), heights up to {A.max():.2f} m")
    for k in np.unique(K):
        print(f"  {k:32s} {np.sum(K == k):6d}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40000)
