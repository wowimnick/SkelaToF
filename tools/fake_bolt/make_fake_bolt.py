"""Set up a simulated Femto Bolt (fake k4a.dll, see fake_k4a.c) that plays a .kjrec recording as a live sensor.

usage: python make_fake_bolt.py --rec <recording.kjrec> --out <folder> [--up x y z] [--no-imu] [--serial S]
Writes <folder>/k4a.dll (built from fake_k4a.c, or copied when already built) and <folder>/fake_bolt.cfg.
--up: the up direction in the depth camera frame (y points down in the image); gives the simulated accelerometer.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "engine"))
from sources import read_header  # noqa: E402

MSVC = r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\14.29.30133"
SDK, SDKV = r"C:\Program Files (x86)\Windows Kits\10", "10.0.22621.0"


def build():
    dll = os.path.join(HERE, "build", "k4a.dll")
    src = os.path.join(HERE, "fake_k4a.c")
    if not os.path.exists(dll) or os.path.getmtime(dll) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(dll), exist_ok=True)
        env = dict(os.environ,
                   INCLUDE=";".join([os.path.join(MSVC, "include")] +
                                    [os.path.join(SDK, "Include", SDKV, x) for x in ("ucrt", "um", "shared")]),
                   LIB=";".join([os.path.join(MSVC, "lib", "x64")] +
                                [os.path.join(SDK, "Lib", SDKV, x, "x64") for x in ("ucrt", "um")]))
        r = subprocess.run([os.path.join(MSVC, "bin", "Hostx64", "x64", "cl.exe"), "/nologo", "/O2", "/W3", "/LD", src,
                            "/Fe:" + dll], cwd=os.path.dirname(dll), env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
    return dll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--up", type=float, nargs=3)
    ap.add_argument("--no-imu", action="store_true")
    ap.add_argument("--serial", default="SIM-BOLT-0001")
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    rec = os.path.abspath(a.rec)
    h, off = read_header(rec)
    K = np.array(h["K"])
    d = h.get("dist") or [0] * 8  # OpenCV rational order: k1 k2 p1 p2 k3 k4 k5 k6
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    params = [K[0, 2], K[1, 2], K[0, 0], K[1, 1], k1, k2, k3, k4, k5, k6, 0, 0, p2, p1, 0]
    if a.up is None and h.get("floor"):
        a.up = h["floor"]["n"]  # floor normal (points up) in the depth camera frame
    imu = not a.no_imu and a.up is not None
    up = np.array(a.up if imu else [0, -1, 0], float)
    up /= np.linalg.norm(up)
    acc = 9.81 * up  # accelerometer frame = depth frame (R_acc identity)
    cfg = (b"FAKEBOLT" + rec.encode("utf-16-le").ljust(1040, b"\0")
           + struct.pack("<Q4i2f", off, h["w"], h["h"], h["n"], int(h["has_ir"]), h["fps"], a.fps)
           + struct.pack("<15f", *params) + struct.pack("<f", 1.7)
           + struct.pack("<9f", *np.eye(3).ravel()) + struct.pack("<3f", *acc)
           + struct.pack("<i", int(imu)) + a.serial.encode().ljust(32, b"\0"))
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(build(), os.path.join(a.out, "k4a.dll"))
    with open(os.path.join(a.out, "fake_bolt.cfg"), "wb") as f:
        f.write(cfg)
    print(json.dumps(dict(out=a.out, rec=rec, fps_rec=h["fps"], has_ir=h["has_ir"], imu=imu, up=up.round(3).tolist(),
                          serial=a.serial)))


if __name__ == "__main__":
    main()
