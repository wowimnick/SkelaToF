"""BEDLAM 2.0 labels -> our joint layout in our sensor's camera frame.

Labels (bedlam2_labels_processed/<job>.npz, one row per person per 6 fps image): SMPL-X (neutral, locked head, 16 betas)
pose_cam / shape, and the person's position = trans_cam + cam_ext[:3, 3] in the BEDLAM camera frame (OpenCV axes).
Checked: our SMPL-X joints projected with cam_int reproduce BEDLAM's own keypoints (gtkps[:, 44:]) to 0.0 px.
Our sensor frames (bedlam_fetch.py) share the camera centre and axes, so 3D camera coordinates carry over unchanged.

Joint mapping SMPL-X -> our 30 (model_depth.BODY order). SMPL-X joints use SMPL-X's skeleton definition (e.g. hip
centres); the per-source definition offsets are learned / corrected in training like for the other sources.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os

import numpy as np
import torch

LAB = (_os.environ.get("KJT_DATA", "kjt_data") + r"\bedlam2\labels")
MODELS = (_os.environ.get("KJT_DATA", "kjt_data") + r"\models\models_lockedhead")
# ours: nose, L eye, R eye, L ear, R ear, L sh, R sh, L elb, R elb, L hip, R hip, L knee, R knee, L ankle, R ankle,
#       L big toe, L small toe, L heel, R big toe, R small toe, R heel, R wrist, L wrist, (elbow / shoulder extras), neck
SX_TO_OURS = [55, 57, 56, 59, 58, 16, 17, 18, 19, 1, 2, 4, 5, 7, 8, 60, 61, 62, 63, 64, 65, 21, 20, 18, 19, 18, 19, 16, 17, 12]
_model = None


def model():
    global _model
    if _model is None:
        import smplx
        _model = smplx.create(MODELS, model_type="smplx", gender="neutral", num_betas=16, use_pca=False, flat_hand_mean=True)
    return _model


class Labels:
    def __init__(self, job):
        z = np.load(os.path.join(LAB, job + ".npz"), allow_pickle=True)
        self.z = {k: z[k] for k in ("imgname", "pose_cam", "shape", "trans_cam", "cam_ext")}
        self.rows = {}
        for r, n in enumerate(self.z["imgname"]):
            self.rows.setdefault(str(n).split("/")[-1][:-4], []).append(r)  # "seq_000012_0035" -> rows (people)

    @torch.no_grad()
    def people(self, seq, frame, verts=False):
        """-> (P, 30, 3) joints in camera metres (and (P, V, 3) vertices if verts)"""
        rows = self.rows.get(f"{seq}_{frame:04d}", [])
        if not rows:
            return np.zeros((0, 30, 3), np.float32) if not verts else (np.zeros((0, 30, 3)), None)
        p = torch.tensor(self.z["pose_cam"][rows], dtype=torch.float32)
        o = model()(global_orient=p[:, :3], body_pose=p[:, 3:66], jaw_pose=p[:, 66:69], leye_pose=p[:, 69:72],
                    reye_pose=p[:, 72:75], left_hand_pose=p[:, 75:120], right_hand_pose=p[:, 120:165],
                    betas=torch.tensor(self.z["shape"][rows], dtype=torch.float32), expression=torch.zeros(len(rows), 10))
        t = (self.z["trans_cam"][rows] + self.z["cam_ext"][rows][:, :3, 3])[:, None]
        J = (o.joints.numpy() + t)[:, SX_TO_OURS].astype(np.float32)
        return (J, (o.vertices.numpy() + t).astype(np.float32)) if verts else J
