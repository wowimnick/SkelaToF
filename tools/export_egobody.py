r"""Real multi-person recordings from EgoBody (Azure Kinect depth, 2 people interacting, several fixed Kinects).

Reads kinect_depth.zip sequentially through its local file headers, so it also works on a zip that is still downloading
(only complete entries are used). EgoBody stores depth PNGs as mm * 8 (65535 = invalid). Each recording keeps the raw
sensor image with its own lens calibration (kinect_cam_params/<view>/IR.json), so the engine undistorts it exactly like
live Femto / Azure frames.

usage: python export_egobody.py <kinect_depth.zip or .crdownload> [max_frames=600] [count=5]
-> <KJT_DATA>\kjt_recordings\egobody_<seq>_<view>.kjrec
"""
import os as _os
import json
import os
import struct
import sys
import zlib
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
from sources import write_kjrec  # noqa: E402

OUT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\kjt_recordings")
PARAMS = (_os.environ.get("KJT_DATA", "kjt_data") + r"\egobody_meta\kinect_cam_params")


def scan(path):
    """-> {(seq, view): [(frame_no, offset, comp_size, method)]} for complete entries"""
    size = os.path.getsize(path)
    idx = defaultdict(list)
    with open(path, "rb") as f:
        pos = 0
        while pos + 30 <= size:
            f.seek(pos)
            h = f.read(30)
            if h[:4] != b"PK\x03\x04":
                break
            _, flag, meth, _, _, _, cs, us, nl, el = struct.unpack("<HHHHHIIIHH", h[4:])
            name = f.read(nl).decode(errors="replace")
            ex = f.read(el)
            if cs == 0xFFFFFFFF:
                i = 0
                while i < len(ex):
                    hid, hs = struct.unpack("<HH", ex[i:i + 4])
                    if hid == 1:
                        us, cs = struct.unpack("<QQ", ex[i + 4:i + 20])
                    i += 4 + hs
            data_at = pos + 30 + nl + el
            if data_at + cs > size:
                break  # entry not fully downloaded yet
            p = name.split("/")
            if name.endswith(".png") and len(p) == 4:
                idx[(p[1], p[2])].append((int(p[3][6:-4]), data_at, cs, meth))
            pos = data_at + cs
    return idx


def read_png(f, off, cs, meth):
    f.seek(off)
    raw = f.read(cs)
    if meth == 8:
        raw = zlib.decompress(raw, -15)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)


def main(path, max_frames=600, count=5):
    idx = scan(path)
    seqs = sorted({s for s, _ in idx})
    print(len(seqs), "complete sequences in the zip so far")
    picks = []
    for s in seqs:  # the master camera of each sequence, plus a second view of the first one
        if (s, "master") in idx:
            picks.append((s, "master"))
    if picks and (picks[0][0], "sub_1") in idx:
        picks.insert(1, (picks[0][0], "sub_1"))
    picks = picks[:count]
    os.makedirs(OUT, exist_ok=True)
    with open(path, "rb") as f:
        for seq, view in picks:
            cam = json.load(open(os.path.join(PARAMS, f"kinect_{view}", "IR.json")))
            K = np.array(cam["camera_mtx"], float)
            dist = np.array(cam["k"], float)
            fr = sorted(idx[(seq, view)])
            nums = np.array([n for n, *_ in fr])
            step = int(np.median(np.diff(nums))) if len(nums) > 1 else 1
            fps = 30.0 / step
            # skip the first 10% (setup) and keep a contiguous stretch
            start = len(fr) // 10
            fr = fr[start:start + max_frames]
            D = np.zeros((len(fr), 576, 640), np.uint16)
            for i, (_, off, cs, meth) in enumerate(fr):
                im = read_png(f, off, cs, meth)
                d = np.where(im == 65535, 0, im // 8).astype(np.uint16)
                D[i] = d
            subj = seq.split("_")[2:4]
            title = f"EgoBody {seq.split('_')[1]} {'+'.join(subj)} · {view} camera (2 people)"
            fn = os.path.join(OUT, f"egobody_{seq}_{view}.kjrec")
            write_kjrec(fn, title, fps, D, None, K, dist,
                        note="real Azure Kinect depth, 2 people interacting, no IR (EgoBody, research licence)")
            print(title, len(D), "frames at", fps, "fps ->", fn, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:4]))
