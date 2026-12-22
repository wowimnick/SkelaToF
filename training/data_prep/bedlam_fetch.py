"""Stream BEDLAM 2.0 depth archives from the Hugging Face mirror and keep only what we train on (non-commercial
licence; personal use). Nothing but the extracted frames is written: archives (25-30 GB) are read as a stream.

Per kept frame (every 5th = 6 fps, matching the released 6 fps labels; test-set sequences skipped), converted to our
sensor's pinhole camera (model_depth FX, FY, CX, CY at 640x576, nearest-neighbour, BEDLAM's wider view cropped):
  depth uint16 mm (0 = nothing / out of view / sky)
  lum   uint8 luminance of the clean colour image (raw material for a pseudo active-IR image)
  actor uint8 person index + 1 per pixel (body or clothing, from the Cryptomatte masks; 0 = background)
-> <KJT_DATA>\\bedlam2\\frames\\<job>\\<seq>.npz (frame ids, the above, source focal length px, camera pose)

usage: python bedlam_fetch.py   (resumes: finished archives are listed in frames/_done.txt)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import io
import json
import os
import re
import sqlite3
import struct
import sys
import tarfile
import time

import cv2
import numpy as np
import OpenEXR
import Imath
import requests
from huggingface_hub import get_token, hf_hub_url

from model_depth import CX, CY, FX, FY, H, W

ROOT = (_os.environ.get("KJT_DATA", "kjt_data") + r"\bedlam2")
OUT = os.path.join(ROOT, "frames")
REPO = "Intelligent-Systems/BEDLAM2-depth"
EVERY = 5
# (job, archive indices): landscape, whole bodies, fixed / slow cameras; single people for clothing variety and crowds
# Only frames whose lens is at least as wide as ours (hfov >= 60 deg; ours is 65) and landscape are kept: zoomed
# frames turn into a tiny person in an empty frame once converted to our sensor's view. Jobs chosen by that share.
MIN_HFOV = 0.0  # all lenses: people are reprojected into our camera as 3D surfaces (see the sprite builder), not used as whole frames
PLAN = [
    ("20241210_5-10_250_rome_dollyz_zoom", [0, 5]),          # 5-10 people, camera ~4 m up looking down ~24 deg
    ("20241219_5_250_chemicalplant_dollyz_zoom", [0, 5]),    # 5 people, camera ~3.5 m up looking down ~27 deg
    ("20250114_4-5_250_chemicalplant_dolly_zoom", [0, 5]),   # 4-5 people
    ("20241212_5-10_250_rome_dolly_zoom", [0]),              # 5-10 people
    ("20241213_1_250_rome_tracking", [0, 5]),                # 1 person, front +-90 deg (side views), shoes
    ("20250113_1_250_rome_vcam", [0]),                       # approaching the camera
    ("20240808_1_250_ai1105_vcam", [0, 5]),                  # indoor room
    ("20240813_1_250_ai1004_tracking", [0]),                 # indoor room
    ("20241114_1_4619_hdri", [0, 90]),                       # clothing / hair / body variety (43% wide frames)
    ("20250206_4-7_250_yakohama_vcamego_approach", [0]),     # 4-7 people approaching
]
FT = Imath.PixelType(Imath.PixelType.FLOAT)


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests, so tarfile can jump over the members we
    skip (4 of every 5 frames) instead of downloading them. Small reads (tar headers) fetch a 64 KB block."""

    def __init__(self, url, token):
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {token}"
        self.url0 = url
        self._resolve()
        self.pos = 0
        self.cache = (0, b"")

    def _resolve(self):
        r = self.s.head(self.url0, allow_redirects=True, timeout=60)
        self.url = r.url
        self.size = int(r.headers.get("Content-Length") or r.headers.get("x-linked-size") or 0)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, a, b):
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
                if r.status_code in (401, 403):  # signed CDN link expired: resolve again
                    self._resolve()
                    continue
                if r.status_code == 206:
                    return r.content
                if r.status_code == 200:  # server ignored the range
                    return r.content[a:b]
            except requests.RequestException:
                pass
            time.sleep(5 * (attempt + 1))
        raise IOError(f"range {a}-{b} failed")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        c0, cb = self.cache
        if c0 <= self.pos and self.pos + n <= c0 + len(cb):
            out = cb[self.pos - c0:self.pos - c0 + n]
        else:
            blk = self._get(self.pos, min(self.pos + max(n, 65536), self.size))
            self.cache = (self.pos, blk)
            out = blk[:n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def target_maps(fx_src, w_src=1280, h_src=720):
    vs, us = np.mgrid[0:H, 0:W].astype(np.float32)
    mx = (us - CX) / FX * fx_src + w_src / 2
    my = (vs - CY) / FY * fx_src + h_src / 2
    return mx, my


def hash_to_float(hexs):
    return struct.unpack("<f", struct.pack("<I", int(hexs, 16)))[0]


def decode(buf):
    tmp = os.path.join(ROOT, "_tmp.exr")
    open(tmp, "wb").write(buf)
    f = OpenEXR.InputFile(tmp)
    h = f.header()
    dw = h["dataWindow"]
    w, hh = dw.max.x + 1, dw.max.y + 1
    ch = lambda c: np.frombuffer(f.channel(c, FT), np.float32).reshape(hh, w)
    depth = ch("FinalImageMovieRenderQueue_WorldDepth.R") / 100.0  # cm -> m
    lum = 0.2126 * ch("R") + 0.7152 * ch("G") + 0.0722 * ch("B")
    # Cryptomatte: per rank an (id, coverage) pair; take the id with the largest coverage
    ids, cov = [], []
    for k in range(3):
        for a, b in (("R", "G"), ("B", "A")):
            ids.append(ch(f"ActorHitProxyMask0{k}.{a}"))
            cov.append(ch(f"ActorHitProxyMask0{k}.{b}"))
    ids, cov = np.stack(ids), np.stack(cov)
    top = np.take_along_axis(ids, cov.argmax(0)[None], 0)[0]
    man = json.loads(h[[k for k in h if k.endswith("/manifest")][0]])
    actor = np.zeros(top.shape, np.uint8)
    for name, hx in man.items():
        m = re.match(r"be_actor_(\d+)_(body|clothing)", name)
        if m:
            actor[top == np.float32(hash_to_float(hx))] = int(m.group(1)) + 1
    g = lambda k: float(h[k].decode() if isinstance(h[k], bytes) else h[k])
    fl, sw = g("unreal/camera/FinalImage/focalLength"), g("unreal/camera/FinalImage/sensorWidth")
    cam = [g(f"unreal/camera/curPos/{a}") for a in "xyz"] + [g(f"unreal/camera/curRot/{a}") for a in ("pitch", "yaw", "roll")]
    return depth, lum, actor, fl / sw * w, cam, (w, hh)


def to_sensor(depth, lum, actor, fx_src, size):
    if size != (1280, 720):
        return None  # portrait frames are not used
    mx, my = target_maps(fx_src)
    rm = lambda a, fill: cv2.remap(a, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    d = rm(depth.astype(np.float32), 0.0)
    d[(d < 0.3) | (d > 6.5)] = 0  # sky / far background beyond the sensor's range
    li = np.clip(rm(lum.astype(np.float32), 0.0), 0, 4)
    return ((d * 1000).round().astype(np.uint16), (np.clip(li, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8),
            rm(actor, 0))


def main():
    os.makedirs(OUT, exist_ok=True)
    done_path = os.path.join(OUT, "_done.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    db = sqlite3.connect(os.path.join(ROOT, "bedlam2.sqlite"))
    test = {(r[0], r[1]) for r in db.execute(
        "select r.name, s.sequence_id from sequence s join renderjob r on r.id = s.renderjob where s.testset = 1")}
    log = open(os.path.join(OUT, "_log.txt"), "a")
    tok = get_token()
    for job, idx in PLAN:
        keep = {r[0][:-4] for r in db.execute(
            "select name from gt_camera where renderjob = ? and image_id % ? = 0 and hfov >= ? and portrait_orientation = 0",
            (job, EVERY, MIN_HFOV))}  # e.g. "seq_000012_0035"
        for i in idx:
            name = f"{job}/exr_depth/{job}_exr_depth.{i}.tar"
            if name in done:
                continue
            t0, kept, skipped = time.time(), 0, 0
            url = hf_hub_url(REPO, name, repo_type="dataset")
            try:
                rf = RangeFile(url, tok)
            except Exception as e:
                log.write(f"{time.strftime('%H:%M:%S')} {name}: {type(e).__name__} {e}\n")
                log.flush()
                continue
            cur, buf = None, {}

            def flush():
                if cur and buf.get("frame"):
                    os.makedirs(os.path.join(OUT, job), exist_ok=True)
                    np.savez_compressed(os.path.join(OUT, job, f"{cur}.npz"), **{k: np.array(v) for k, v in buf.items()})
            with tarfile.open(fileobj=io.BufferedReader(rf, buffer_size=65536), mode="r:") as tf:
                for m in tf:
                    mm = re.search(r"(seq_\d+)_(\d+)\.exr$", m.name)
                    if not mm:
                        continue
                    seq, fr = mm.group(1), int(mm.group(2))
                    if seq != cur:
                        flush()
                        cur, buf = seq, dict(frame=[], depth=[], lum=[], actor=[], fx_src=[], cam=[])
                    if fr % EVERY or (job, int(seq[4:])) in test or f"{seq}_{fr:04d}" not in keep:
                        skipped += 1
                        continue
                    depth, lum, actor, fx, cam, size = decode(tf.extractfile(m).read())
                    conv = to_sensor(depth, lum, actor, fx, size)
                    if conv is None:
                        continue
                    for k, v in zip(("frame", "depth", "lum", "actor", "fx_src", "cam"), (fr,) + conv + (fx, cam)):
                        buf[k].append(v)
                    kept += 1
                flush()
            done.add(name)
            open(done_path, "a").write(name + "\n")
            log.write(f"{time.strftime('%H:%M:%S')} {name}: kept {kept} frames, skipped {skipped}, {time.time() - t0:.0f} s\n")
            log.flush()


if __name__ == "__main__":
    main()
