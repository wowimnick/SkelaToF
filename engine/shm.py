"""Preview for the UI through named shared memory "KJT_Preview_v1_<control port>" (the UI maps it read-only; one per
engine, so a second engine on another port cannot draw into the app's preview).

Layout (little endian):
  0  u32 magic 'KJTP'   4 u32 version (1)   8 u64 seq (odd while writing)   16 u64 frame   24 u64 time (us)
  32 u32 width  36 u32 height  40 u32 flags (1 = depth, 2 = IR)  44 u32 json length   48..63 reserved
  64                      depth  uint16[h * w]  (model grid, mounting orientation applied, mm)
  64 + 2hw                IR     uint16[h * w]
  64 + 4hw                JSON   (people with 2D + 3D joints, matrices; max JSON_MAX bytes)
"""
import json
import mmap
import struct
import time

import numpy as np

from skeleton import H, W

NAME = "KJT_Preview_v1"
JSON_MAX = 1 << 20
HDR = 64
SIZE = HDR + 4 * H * W + JSON_MAX


class PreviewWriter:
    def __init__(self, port):
        self.m = mmap.mmap(-1, SIZE, tagname=f"{NAME}_{port}")
        self.seq = 0
        self.m[0:8] = struct.pack("<II", 0x504A544B, 1)

    def write(self, depth, ir, meta, frame):
        js = json.dumps(meta, separators=(",", ":")).encode()[:JSON_MAX]
        d = depth.cpu().numpy() if hasattr(depth, "cpu") else depth
        self.seq += 1
        self.m[8:16] = struct.pack("<Q", 2 * self.seq - 1)  # odd: writing
        self.m[HDR:HDR + 2 * H * W] = np.ascontiguousarray(d).view(np.uint16).tobytes()
        flags = 1
        if ir is not None:
            i = ir.cpu().numpy() if hasattr(ir, "cpu") else ir
            self.m[HDR + 2 * H * W:HDR + 4 * H * W] = np.ascontiguousarray(i).view(np.uint16).tobytes()
            flags |= 2
        o = HDR + 4 * H * W
        self.m[o:o + len(js)] = js
        self.m[16:48] = struct.pack("<QQIIII", frame, int(time.time() * 1e6), W, H, flags, len(js))
        self.m[8:16] = struct.pack("<Q", 2 * self.seq)  # even: complete
