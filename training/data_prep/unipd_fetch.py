"""Download + extract UNIPD-BPE (CC0) for training / testing, one recording at a time, onto <KJT_DATA>\\unipd.

Per (take, camera) -> <OUT>/<take>__<cam>.npz (compressed):
  depth (T, 576, 640) uint16 mm, rectified native NFOV, every EVERY-th frame (30 fps / 6 = 5 fps)
  t (T,) s, K (3, 3), T_world_cam (4, 4)
  suit (T, P, 23, 3) Xsens segment origins in the world frame at the frame times (P = suited people, 1 or 2)
  azure (T, 6, 32, 3) Azure SDK bodies in the camera frame (NaN padded) -- kept for comparison only, never trained on
The downloaded .bag (mostly HD colour video) is deleted right after extraction; nothing else in the folders is touched.
A take is skipped when its npz already exists, so the script can be restarted.

usage: python unipd_fetch.py <worker> <n_workers>
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import glob
import os
import subprocess
import sys
import time

import numpy as np

import unipd_io as U

OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd")
STAGE = (_os.environ.get("KJT_DATA", "kjt_data") + r"\_staging")
MVNX = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_mvnx")
EVERY = 6
SHARE = "https://unipdit-my.sharepoint.com/:f:/g/personal/monica_reggiani_unipd_it/IgCHjX-HIRWxQreIN6J_PbHFAfdRy_FqW30fdjzsa2OACTw"
DL = ("https://unipdit-my.sharepoint.com/personal/monica_reggiani_unipd_it/_layouts/15/download.aspx?SourceUrl="
      "%2Fpersonal%2Fmonica_reggiani_unipd_it%2FDocuments%2FResearch%20Data%2FUNIPD-BPE%2F")
ACTIONS = ["n_pose", "t_pose", "cross_arms", "jump", "jog", "bend", "squat", "throw", "wave", "walk", "sit", "point"]
CAMS = ["k01", "k02", "k03", "k04", "k05"]
MULTI2 = ["2people_free_static", "2people_in_out", "2people_static", "2people_free_dynamic", "2people_circle", "2people_cross"]


def jobs():
    J = []
    # training subjects first, then the held-out test subjects' other cameras, then the 2-person scenes
    for s in [1, 2] + list(range(3, 16)):  # held-out test people first (synthetic-first plan: real data = test set)
        sb = f"sbj{s:02d}"
        for a in ACTIONS:
            for r in (1, 2, 3, 4):
                for c in CAMS:
                    J.append(("single", sb, f"{sb}_{a}{r}", c))
    for t in MULTI2:
        for c in CAMS:
            J.append(("multi", "2people", t, c))
    return J


class Fetch:
    def __init__(self, tag):
        self.jar = os.path.join(STAGE, f"jar_{tag}.txt")
        self.refresh()

    def refresh(self):
        subprocess.run(["curl", "-s", "-L", "-c", self.jar, "-b", self.jar, "-o", os.devnull, SHARE], check=False)

    def get(self, rel, dst):
        """rel: path under UNIPD-BPE/ -> dst; False when the file does not exist."""
        url = DL + rel.replace("/", "%2F")
        busy = 0
        attempt = 0
        while attempt < 4:
            res = subprocess.run(["curl", "-s", "-L", "-b", self.jar, "-o", dst, "-D", dst + ".hdr", "-w", "%{http_code}", url],
                                 capture_output=True, text=True, check=False)
            code = res.stdout.strip()[-3:]
            if code in ("429", "503"):  # SharePoint rate limiting: wait (Retry-After if given, else 10 min, growing)
                hdr = open(dst + ".hdr", errors="ignore").read() if os.path.exists(dst + ".hdr") else ""
                import re as _re
                ra = _re.findall(r"(?i)retry-after:\s*(\d+)", hdr)
                wait = max(int(ra[-1]) if ra else 0, 600 * (1 + min(busy, 3)))
                busy += 1
                print(f"{time.strftime('%H:%M:%S')} rate limited ({code}), waiting {wait} s", flush=True)
                for p in (dst, dst + ".hdr"):
                    if os.path.exists(p):
                        os.remove(p)
                time.sleep(wait)
                self.refresh()
                continue  # does not count as an attempt
            attempt += 1
            if os.path.exists(dst + ".hdr"):
                os.remove(dst + ".hdr")
            if code != "200":
                if os.path.exists(dst):
                    os.remove(dst)
                self.refresh()
                time.sleep(5)
                continue
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                head = open(dst, "rb").read(200).lstrip()
                if not (head.startswith(b"<!DOCTYPE") or head.startswith(b"<html")):
                    return True
                if attempt >= 1:  # an error page twice in a row (also after a fresh share cookie): file does not exist
                    os.remove(dst)
                    return False
            if os.path.exists(dst):
                os.remove(dst)
            self.refresh()
            time.sleep(5)
        return False


def suit_ids(fetch, folder):
    """2-person scenes: subject ids from <folder>_info.yaml (ordered as seen from k01)"""
    dst = os.path.join(STAGE, f"{folder}_info.yaml")
    if not os.path.exists(dst) and not fetch.get(f"multi_person/{folder}/{folder}_info.yaml", dst):
        return []
    import re
    return re.findall(r"id:\s*(\d+)", open(dst).read())[:2]  # "subjects: - id: 01 - id: 09"


def extract(bag, mvnx_paths, out, cam="k01"):
    B = U.read_bag(bag, cam=cam, every=EVERY)
    suits = []
    for p in mvnx_paths:
        X = U.read_mvnx(p)
        idx = np.clip(np.searchsorted(X["t"], B["t"]), 1, len(X["t"]) - 1)
        prev = idx - 1
        pick = np.where(np.abs(X["t"][prev] - B["t"]) < np.abs(X["t"][idx] - B["t"]), prev, idx)
        S = X["pos"][pick].astype(np.float32)
        S[np.abs(X["t"][pick] - B["t"]) > 0.02] = np.nan
        suits.append(S)
    suit = np.stack(suits, 1) if suits else np.zeros((len(B["t"]), 0, 23, 3), np.float32)
    az = np.full((len(B["t"]), 6, 32, 3), np.nan, np.float32)
    for i, t in enumerate(B["t"]):
        j = int(np.argmin(np.abs(B["t_azure"] - t)))
        if abs(B["t_azure"][j] - t) < 0.04:
            for k, J in enumerate(list(B["azure"][j].values())[:6]):
                az[i, k] = J
    np.savez_compressed(out, depth=B["depth"], t=B["t"], K=B["K"], T_world_cam=B["T_world_cam"], suit=suit, azure=az)


def main(worker, n):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)
    f = Fetch(worker)
    log = open(os.path.join(OUT, f"_log_{worker}.txt"), "a")
    have_mvnx = {}
    J = jobs()
    order = list(dict.fromkeys(j[2] for j in J))
    bad = set()  # (take, cam) whose real recording could not be read in an earlier run (0 MB = error page: retried)
    import re as _re
    for lp in glob.glob(os.path.join(OUT, "_log_*.txt")):
        for ln in open(lp, errors="ignore"):
            mm = _re.match(r"\S+ (\S+) (k0\d): [1-9]\d* MB .*FAILED", ln)
            if mm and "camera_base" not in ln:  # camera-pose KeyErrors (subjects 6-9) are fixed in unipd_io
                bad.add((mm.group(1), mm.group(2)))
    for kind, folder, take, cam in J:
        if order.index(take) % n != worker:  # all cameras of a take on one worker (they share the suit files)
            continue
        out = os.path.join(OUT, f"{take}__{cam}.npz")
        if os.path.exists(out) or (take, cam) in bad:
            continue
        t0 = time.time()
        # suit files (shared by the 5 cameras of a take; kept in staging until the take's last camera is done)
        if kind == "single":
            names = [f"{take}.mvnx"]
            rels = [f"single_person/{folder}/xsens/{take}.mvnx"]
        else:
            ids = suit_ids(f, folder)
            names = [f"{take}_sbj{int(i):02d}.mvnx" for i in ids]
            rels = [f"multi_person/{folder}/xsens/{nm}" for nm in names]
        mv = []
        for nm, rel in zip(names, rels):
            dst = os.path.join(STAGE, nm)
            if os.path.exists(os.path.join(MVNX, nm)):
                mv.append(os.path.join(MVNX, nm))
                continue
            if not os.path.exists(dst) and not f.get(rel, dst):
                continue
            mv.append(dst)
        if not mv:
            log.write(f"{time.strftime('%H:%M:%S')} {take} {cam}: no suit file, skipped\n")
            log.flush()
            continue
        if kind == "single" and not os.path.exists(os.path.join(OUT, f"{folder}_info.yaml")):
            f.get(f"single_person/{folder}/{folder}_info.yaml", os.path.join(OUT, f"{folder}_info.yaml"))
        bag = os.path.join(STAGE, f"{take}__{cam}.bag")
        rel = (f"single_person/{folder}/{cam}/{take}.bag" if kind == "single" else f"multi_person/{folder}/{cam}/{take}.bag")
        if not f.get(rel, bag):
            log.write(f"{time.strftime('%H:%M:%S')} {take} {cam}: no recording, skipped\n")
            log.flush()
            continue
        size = os.path.getsize(bag)
        time.sleep(4)  # pacing: SharePoint rate-limits bursts (429 seen after ~1 h of back-to-back downloads)
        try:
            extract(bag, mv, out, cam)
            msg = "ok"
        except Exception as e:  # keep going; a bad file is reported, not fatal
            msg = f"FAILED {type(e).__name__}: {e}"
        os.remove(bag)  # only the recording this script downloaded
        if cam == CAMS[-1]:  # keep the suit files (small): unipd_sync.py re-times the suit from them
            os.makedirs(MVNX, exist_ok=True)
            for p in mv:
                if os.path.exists(p) and os.path.dirname(p) == STAGE:
                    os.replace(p, os.path.join(MVNX, os.path.basename(p)))
        log.write(f"{time.strftime('%H:%M:%S')} {take} {cam}: {size / 1e6:.0f} MB -> "
                  f"{os.path.getsize(out) / 1e6 if os.path.exists(out) else 0:.0f} MB in {time.time() - t0:.0f} s, {msg}\n")
        log.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
