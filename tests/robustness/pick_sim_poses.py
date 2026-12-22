"""All mocap / generated poses through the body model -> 30 joints (y up, facing +z) -> categories -> 10 per category,
spread over different source clips. -> <KJT_TEST_OUT>/pose_test/sim_picks.json + stick-figure sheet"""
import os as _os
import json, os, sys
import numpy as np, torch, cv2
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "training"))
sys.path.insert(0, D); import _bootstrap  # noqa: E401,E402,F401

from mhr_body import MHRBody
from model_depth import BODY
from scipy.spatial.transform import Rotation as Rot
import poses as PZ
OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\pose_test")
os.makedirs(OUT, exist_ok=True)
cm = np.load(os.path.join(D, "..", "real_data", "cmu_mocap", "bank.npz"))
gb = np.load(os.path.join(D, "..", "real_data", "gen_bank.npz"))
pose = np.concatenate([cm["pose"], gb["pose"]]).astype(np.float32)
shape = np.concatenate([cm["shape"], gb["shape"]]).astype(np.float32)
src = np.concatenate([np.array([f"cmu:{c}" for c in cm["clip"]]), np.array([f"gen:{k}" for k in gb["kind"]])])
body = MHRBody("cuda")
J = np.zeros((len(pose), 30, 3), np.float32)
with torch.no_grad():
    for i in range(0, len(pose), 1024):
        pz = pose[i:i + 1024].copy()
        tilt = pz[:, 3:6].copy()
        pz[:, :6] = 0
        _, kp, _ = body(pz, shape[i:i + 1024])
        kp = kp[:, BODY].float().cpu().numpy()
        R = Rot.from_rotvec(tilt).as_matrix().astype(np.float32)
        J[i:i + 1024] = np.einsum("bij,bnj->bni", R, kp)
print("joints done", len(J), flush=True)
cats = {c: [] for c in PZ.CATS}
for i in range(len(J)):
    for c in PZ.classify(J[i], up=(0, 1, 0)):
        cats[c].append(i)
print({c: len(v) for c, v in cats.items()}, flush=True)
rng = np.random.default_rng(3)
_old = os.path.join(OUT, "sim_picks.json")
picks = json.load(open(_old))["picks"] if os.path.exists(_old) else {}
for c, ids in cats.items():
    if c in picks:
        continue
    ids = np.array(ids)
    rng.shuffle(ids)
    chosen, used = [], set()
    for i in ids:  # different source clips first
        if src[i] not in used:
            chosen.append(int(i)); used.add(src[i])
        if len(chosen) == 10:
            break
    for i in ids:
        if len(chosen) >= 10:
            break
        if int(i) not in chosen and all(abs(int(i) - j) > 30 for j in chosen):
            chosen.append(int(i))
    picks[c] = chosen
json.dump(dict(picks=picks, src={str(i): str(src[i]) for v in picks.values() for i in v}), open(os.path.join(OUT, "sim_picks.json"), "w"), indent=1)
# stick figures (front view: x right, y up)
BONES = [(29, 0), (5, 6), (5, 7), (7, 22), (6, 8), (8, 21), (5, 9), (6, 10), (9, 10), (9, 11), (11, 13), (10, 12), (12, 14), (29, 5), (29, 6)]
rows = []
for c in PZ.CATS:
    tiles = []
    for i in picks[c]:
        img = np.full((160, 120, 3), 255, np.uint8)
        P = J[i] - (J[i][9] + J[i][10]) / 2
        # view from the front-left (30 deg) so forward-pointing limbs show
        a = np.radians(30)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        P = P @ Ry.T
        uv = np.stack([60 - P[:, 0] * 55, 95 - P[:, 1] * 55], -1).astype(int)
        for a_, b_ in BONES:
            cv2.line(img, tuple(uv[a_]), tuple(uv[b_]), (40, 40, 200) if a_ in (5, 7, 9, 11) or b_ in (22, 13) else (200, 80, 40), 2)
        tiles.append(img)
    while len(tiles) < 10:
        tiles.append(np.full((160, 120, 3), 230, np.uint8))
    row = np.concatenate(tiles, 1)
    cv2.putText(row, c, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    rows.append(row)
cv2.imwrite(os.path.join(OUT, "sim_picks.jpg"), np.concatenate(rows, 0))
