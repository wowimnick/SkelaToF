"""UNIPD-BPE (CC0; real Azure Kinect + Xsens MVN inertial ground truth) readers. Data in real_data/unipd_bpe/.

Bags (ROS1, camera k01): /k01/depth/image_rect/compressedDepth (16UC1 RVL-compressed, rectified native 640x576 NFOV
depth, mm), /k01/depth/camera_info (K of the rectified depth image), /k01/body_tracking_data (Azure Kinect Body
Tracking SDK output, run live on the real depth + IR), /tf_static (world -> k01_camera_base -> k01_depth_camera_link).
Xsens .mvnx (60 Hz): segment origin positions in the same world frame (aligned to the cameras before each take).
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def rvl_decode(buf, n):
    """RVL (Wilson 2017) as in ROS compressed_depth_image_transport: 32-bit words, read nibble by nibble from the most
    significant end; variable-length values in 3-bit groups (low group first), high bit = more groups follow; stream of
    (zero run, nonzero run, zigzag deltas...) with the delta base carried across runs."""
    words = np.frombuffer(buf[: len(buf) // 4 * 4], dtype="<u4")
    nib = ((words[:, None] >> np.arange(28, -4, -4, dtype=np.uint32)[None]) & 0xF).astype(np.int64).ravel()
    term = (nib & 8) == 0
    # value index of every nibble: values end at terminating nibbles
    vid = np.concatenate([[0], np.cumsum(term)[:-1]])
    pos = np.arange(len(nib)) - np.concatenate([[0], np.flatnonzero(term) + 1])[vid]  # group index within the value
    vals = np.zeros(int(term.sum()) + 1, np.int64)
    np.add.at(vals, vid, (nib & 7) << (3 * pos))
    out = np.zeros(n, np.int64)
    p = o = 0
    prev = 0
    deltas_at, deltas = [], []
    while o < n and p < len(vals):
        z = int(vals[p]); nz = int(vals[p + 1]); p += 2
        o += z
        if nz:
            dz = vals[p:p + nz]
            d = (dz >> 1) ^ -(dz & 1)
            deltas_at.append(np.arange(o, o + nz))
            deltas.append(d)
            o += nz
            p += nz
    if deltas:
        idx = np.concatenate(deltas_at)
        out[idx] = np.cumsum(np.concatenate(deltas))
    return out.astype(np.uint16)


def decode_depth(msg):
    b = bytes(msg.data)
    w, h = np.frombuffer(b[12:20], "<i4")
    return rvl_decode(b[20:], int(w) * int(h)).reshape(int(h), int(w))


def _tf(tr):
    q, t = tr.transform.rotation, tr.transform.translation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def read_bag(path, cam="k01", every=1, max_frames=None):
    """-> dict(depth (T, H, W) uint16 mm, t (T,) s, K (3, 3), T_world_cam (4, 4), azure: list of (T) dicts
    {body_id: (32, 3) camera-frame metres}, t_azure (T,) s)"""
    from rosbags.highlevel import AnyReader
    topics = {f"/{cam}/depth/image_rect/compressedDepth", f"/{cam}/depth/camera_info", f"/{cam}/body_tracking_data",
              "/tf_static"}
    D, ts, az, tz, K, tfs = [], [], [], [], None, {}
    k = 0
    with AnyReader([Path(path)]) as r:
        conns = [c for c in r.connections if c.topic in topics]
        for c, t, raw in r.messages(connections=conns):
            if c.topic == "/tf_static":
                for tr in r.deserialize(raw, c.msgtype).transforms:
                    tfs[(tr.header.frame_id, tr.child_frame_id)] = _tf(tr)
                continue
            if c.topic.endswith("camera_info"):
                if K is None:
                    K = np.array(r.deserialize(raw, c.msgtype).K, float).reshape(3, 3)
                continue
            if c.topic.endswith("compressedDepth"):
                k += 1
                if (k - 1) % every or (max_frames and len(D) >= max_frames):
                    continue
                m = r.deserialize(raw, c.msgtype)
                D.append(decode_depth(m))
                ts.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                continue
            m = r.deserialize(raw, c.msgtype)  # body tracking: one marker per joint, id = body * 100 + joint
            bodies = {}
            for mk in m.markers:
                bodies.setdefault(mk.id // 100, {})[mk.id % 100] = (mk.pose.position.x, mk.pose.position.y, mk.pose.position.z)
            az.append({b: np.array([j.get(i, (np.nan,) * 3) for i in range(32)]) for b, j in bodies.items()})
            st = m.markers[0].header.stamp if m.markers else None
            tz.append(st.sec + st.nanosec * 1e-9 if st else t * 1e-9)
    if ("world", f"{cam}_camera_base") in tfs:  # some sessions (subjects 6-9) place every camera in the world directly
        base = tfs[("world", f"{cam}_camera_base")]
    else:  # others calibrate the other cameras relative to k01
        base = tfs[("world", "k01_camera_base")] @ tfs[("k01_camera_base", f"{cam}_camera_base")]
    T = base @ tfs[(f"{cam}_camera_base", f"{cam}_depth_camera_link")]
    return dict(depth=np.stack(D), t=np.array(ts), K=K, T_world_cam=T, azure=az, t_azure=np.array(tz))


def read_mvnx(path):
    """-> dict(names [23], pos (F, 23, 3) world metres, t (F,) s absolute, fps)"""
    ns = {"m": "http://www.xsens.com/mvn/mvnx"}
    root = ET.parse(path).getroot()
    subj = root.find("m:subject", ns)
    fps = float(subj.get("frameRate"))
    t0 = float(subj.get("recDateMSecsSinceEpoch")) / 1000
    names = [s.get("label") for s in subj.find("m:segments", ns).findall("m:segment", ns)]
    P, T = [], []
    for fr in subj.find("m:frames", ns).findall("m:frame", ns):
        if fr.get("type") != "normal":
            continue
        P.append(np.array(fr.find("m:position", ns).text.split(), float).reshape(-1, 3))
        T.append(t0 + float(fr.get("time")) / 1000)
    return dict(names=names, pos=np.stack(P), t=np.array(T), fps=fps)
