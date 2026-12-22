"""Full-rate (15 fps) 3D-viewer clips of UNIPD subjects 3 and 4 -- the people that would be added as real training data
(never trained on so far). Same pipeline as viewer_real.build_full (corrected suit truth, per-frame truth check, Azure
SDK skeleton for comparison), but the recordings are not on this disk: each take is downloaded from the UNIPD-BPE share
(CC0), extracted at every 2nd frame (15 fps, first MAX_S seconds) to <KJT_DATA>\\unipd_full34\\<take>__<cam>.npz, and
the downloaded .bag is deleted (only the file this script downloaded).

usage: python viewer_real34.py fetch    -> download + extract the TAKES
       python viewer_real34.py build    -> <KJT_DATA>\\unipd_viewer34.pt
       python viewer_real34.py write ckpt.pt   -> clips/real_unipd34_*.json + viewer_extra.json entries
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
RAW = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_full34")
OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_viewer34.pt")
EVERY, MAX_S = 2, 12.0
# 10 takes accepted by the suit check, different motions, both people, several camera viewpoints
TAKES = ["sbj04_jump1__k04", "sbj03_throw1__k01", "sbj03_throw2__k03", "sbj03_wave1__k05", "sbj03_wave2__k02",
         "sbj03_point4__k03", "sbj03_cross_arms1__k01", "sbj04_cross_arms1__k01", "sbj03_t_pose3__k01", "sbj04_n_pose1__k01"]


def fetch():
    import unipd_io as U
    from unipd_fetch import STAGE, Fetch
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)
    f = Fetch("v34")
    for tc in TAKES:
        out = os.path.join(RAW, tc + ".npz")
        if os.path.exists(out):
            continue
        take, cam = tc.split("__")
        sb = take.split("_")[0]
        mv = os.path.join(STAGE, f"v34_{take}.mvnx")
        bag = os.path.join(STAGE, f"v34_{tc}.bag")
        if not os.path.exists(mv) and not f.get(f"single_person/{sb}/xsens/{take}.mvnx", mv):
            print(tc, "no suit file");
            continue
        if not f.get(f"single_person/{sb}/{cam}/{take}.bag", bag):
            print(tc, "no recording");
            continue
        try:
            B = U.read_bag(bag, cam=cam, every=EVERY)
            X = U.read_mvnx(mv)
            n = min(len(B["t"]), int(MAX_S * 30 / EVERY))
            suit = np.full((n, 1, 23, 3), np.nan, np.float32)
            az = np.full((n, 6, 32, 3), np.nan, np.float32)
            for i in range(n):
                k = int(np.argmin(np.abs(X["t"] - B["t"][i])))
                if abs(X["t"][k] - B["t"][i]) < 0.02:
                    suit[i, 0] = X["pos"][k]
                j = int(np.argmin(np.abs(B["t_azure"] - B["t"][i])))
                if abs(B["t_azure"][j] - B["t"][i]) < 0.04:
                    for q, J in enumerate(list(B["azure"][j].values())[:6]):
                        az[i, q] = J
            np.savez_compressed(out, depth=B["depth"][:n], t=B["t"][:n], K=B["K"], T_world_cam=B["T_world_cam"],
                                suit=suit, azure=az)
            print(f"{tc}: {os.path.getsize(bag) / 1e6:.0f} MB -> {n} frames", flush=True)
        finally:
            os.remove(bag)  # only the recording this script downloaded
    for p in os.listdir(STAGE):
        if p.startswith("v34_") and p.endswith(".mvnx"):
            os.remove(os.path.join(STAGE, p))


def build():
    from real_ha4m import SDK_TO_OURS
    from unipd_eval import XS, XS_TO_OURS, to_model
    from unipd_frames import good_frame, truth
    import unipd_io as U
    from unipd_fetch import MVNX
    from unipd_sync import OUT as SYNC, interp_suit
    chk = json.load(open(os.path.join(SYNC, "_check.json")))  # suit check redone on the re-timed suit
    lags = json.load(open(os.path.join(SYNC, "_lags.json")))
    takes = []
    for tc in TAKES:
        p = os.path.join(RAW, tc + ".npz")
        take = tc.split("__")[0]
        if not os.path.exists(p) or tc + ".npz" not in chk or "used" not in lags.get(take, {}):
            print(tc, ": no re-timed suit check yet, skipped")
            continue
        z = dict(np.load(p))
        z["suit"] = interp_suit(U.read_mvnx(os.path.join(MVNX, take + ".mvnx")), z["t"] + lags[take]["used"])[:, None]
        c = chk[tc + ".npz"]
        D, G30, G12, AZ30, good = [], [], [], [], []
        for i in range(len(z["t"])):
            if not np.isfinite(z["suit"][i, 0]).all():
                continue
            G = truth(z, c, i)
            D.append(torch.from_numpy(to_model(z["depth"][i], z["K"])).half())
            G30.append(G[XS_TO_OURS].astype(np.float32))
            G12.append(G[XS].astype(np.float32))
            az = [J[SDK_TO_OURS] for J in z["azure"][i]
                  if np.isfinite(J).all() and np.linalg.norm(J[[18, 22]].mean(0) - G[XS][:2].mean(0)) < 0.6]
            AZ30.append(az[0].astype(np.float32) if az else np.full((30, 3), np.nan, np.float32))
            good.append(good_frame(z, c, i, XS))
        takes.append(dict(name=tc, depth=torch.stack(D), g30=np.stack(G30), g12=np.stack(G12), az=np.stack(AZ30),
                          good=np.array(good), fps=30.0 / EVERY))
        print(f"{tc}: {len(D)} frames, {np.mean(good):.0%} pass the truth check", flush=True)
    torch.save(takes, OUT)


def write(ckpt):
    import viewer_real as vr
    from model_depth import OneStageDepth
    dev = "cuda"
    m = OneStageDepth().to(dev)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    step = ck.get("step", "?") if isinstance(ck, dict) else "?"
    del ck
    takes = torch.load(OUT, weights_only=False)
    for e in vr.write(m, takes, step, dev, prefix="real_unipd34_", label="NEW person"):
        print(e["name"])


if __name__ == "__main__":
    write(sys.argv[2]) if sys.argv[1] == "write" else {"fetch": fetch, "build": build}[sys.argv[1]]()
