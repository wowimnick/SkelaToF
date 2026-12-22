"""Extract depth (mm), active IR and a few colour frames plus the factory calibration from an Azure Kinect .mkv.

usage: python -I real_extract.py <recording.mkv> <out_dir>
writes <out_dir>/frames.npz (depth uint16 mm, ir uint16, both (T, 576, 640)), colour_<i>.jpg, calibration.json
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import re
import sys

import av
import numpy as np

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

# Calibration: k4arecorder stores it as a JSON attachment; find it in the file bytes.
blob = open(src, "rb").read()
i = blob.find(b'{"CalibrationInformation"')
if i >= 0:
    depth, j = 0, i
    while True:
        c = blob[j:j + 1]
        depth += {b"{": 1, b"}": -1}.get(c, 0)
        j += 1
        if depth == 0:
            break
    cal = json.loads(blob[i:j].decode())
    json.dump(cal, open(os.path.join(out, "calibration.json"), "w"), indent=1)
    print("calibration found")
del blob


def plane16(fr):
    p = fr.planes[0]
    a = np.frombuffer(bytes(p), np.uint8).reshape(fr.height, p.line_size)[:, :fr.width * 2]
    return a.view(">u2").astype(np.uint16) if fr.format.name.endswith("be") else a.view("<u2").astype(np.uint16)


c = av.open(src)
streams = {s.metadata.get("title"): s for s in c.streams}
D, I, col = [], [], 0
for pkt in c.demux(*streams.values()):
    t = pkt.stream.metadata.get("title")
    if pkt.size == 0:
        continue
    if t in ("DEPTH", "IR"):  # 'b16g' = raw 16-bit grey, big-endian; FFmpeg has no decoder for the tag
        a = np.frombuffer(bytes(pkt), ">u2")
        if a.size == 576 * 640:
            (D if t == "DEPTH" else I).append(a.reshape(576, 640).astype(np.uint16))
    elif t == "COLOR":
        if col < 300 and col % 60 == 0:
            open(os.path.join(out, f"colour_{col // 60}.jpg"), "wb").write(bytes(pkt))  # MJPG packet = a JPEG
        col += 1
n = min(len(D), len(I))
np.savez_compressed(os.path.join(out, "frames.npz"), depth=np.stack(D[:n]), ir=np.stack(I[:n]))
d = np.stack(D[:n]).astype(np.float32)
print(f"{n} depth+IR frames; depth valid {np.mean(d > 0) * 100:.0f}%, median {np.median(d[d > 0]):.0f} mm, "
      f"IR median {np.median(np.stack(I[:n])):.0f}, 99% {np.percentile(np.stack(I[:n]), 99):.0f}")
