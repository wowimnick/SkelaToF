"""crops -> one sheet per pose category: rows = (sim, real) x noise level, 10 examples per row"""
import os as _os
import glob, os, sys
import numpy as np, cv2
import poses as PZ
OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\pose_test")
SHEETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_previews")
os.makedirs(SHEETS, exist_ok=True)
for c in PZ.CATS:
    rows = []
    for kind in ("sim", "real"):
        for lv in (0, 1, 2):
            tiles = [cv2.imread(os.path.join(OUT, "crops", f"{kind}_{c}_{n}_{lv}.png")) for n in range(10)]
            tiles = [t if t is not None else np.full((240, 180, 3), 40, np.uint8) for t in tiles]
            if all(t.mean() == 40 for t in tiles):
                continue
            rows.append(np.concatenate(tiles, 1))
    if not rows:
        continue
    head = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{PZ.TITLES[c]}   (green = true pose, red = tracker output, orange = other output people)",
                (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(SHEETS, f"{c}.jpg"), np.concatenate([head] + rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(c, len(rows), "rows")
