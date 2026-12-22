"""Real empty-room frames from the UNIPD recordings (front camera k01): per-pixel background = 90th percentile of depth
over every frame of every take with the same camera pose (the person stands in different places in different takes),
then every frame has the person (anything >12 cm nearer than the background, dilated) replaced by the background.
Everything else keeps the frame's real sensor noise and dropouts.
-> <KJT_TEST_OUT>/fp_test/unipd_empty_<group>.npz  depth (n,h,w) u16, bg (h,w) u16, K, dist, fps, takes"""
import os as _os
import glob, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "engine"))
from sources import read_header
OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\fp_test")
os.makedirs(OUT, exist_ok=True)
recs = sorted(glob.glob((_os.environ.get("KJT_DATA", "kjt_data") + r"\kjt_recordings\unipd_*.kjrec")))
bgs = {}
for r in recs:
    h, off = read_header(r)
    d = np.memmap(r, np.uint16, "r", offset=off, shape=(h["n"], 2 if h["has_ir"] else 1, h["h"], h["w"]))[:, 0]
    D = d.astype(np.float32); D[D == 0] = np.nan
    bgs[r] = (np.nan_to_num(np.nanpercentile(D, 90, axis=0)), h, off)
    print(os.path.basename(r), h["n"], h["fps"], flush=True)
# group takes by camera pose: median abs difference of their backgrounds
names = list(bgs)
groups = []
for r in names:
    for gr in groups:
        a, b = bgs[r][0], bgs[gr[0]][0]
        m = (a > 0) & (b > 0)
        if np.median(np.abs(a[m] - b[m])) < 30:
            gr.append(r); break
    else:
        groups.append([r])
print("groups:", [[os.path.basename(x) for x in g] for g in groups])
for gi, gr in enumerate(groups):
    allD = []
    for r in gr:
        h, off = bgs[r][1], bgs[r][2]
        allD.append(np.memmap(r, np.uint16, "r", offset=off, shape=(h["n"], 2 if h["has_ir"] else 1, h["h"], h["w"]))[:, 0])
    # "no reading" counts as far away (open room without a back wall in range): a pixel is background where the
    # person is absent in at least 10% of all pooled frames
    S = np.concatenate(allD).astype(np.float32); S[S == 0] = 1e9
    bg = np.percentile(S, 90, axis=0).astype(np.float32)
    bg[bg >= 1e9] = 0
    S = None
    out, k = [], np.ones((9, 9), np.uint8)
    for d in allD:
        for f in d:
            f = f.astype(np.float32)
            person = ((f > 0) & ((bg == 0) | (f < bg - 120))).astype(np.uint8)
            person = cv2.morphologyEx(person, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            person = cv2.dilate(person, k, iterations=2).astype(bool)
            out.append(np.where(person, bg, f).astype(np.uint16))
    h = bgs[gr[0]][1]
    np.savez(os.path.join(OUT, f"unipd_empty_{gi}.npz"), depth=np.stack(out), bg=bg.astype(np.uint16),
             K=np.array(h["K"]), dist=np.array(h["dist"]), fps=h["fps"], takes=json.dumps([os.path.basename(x) for x in gr]))
    v = lambda a: cv2.applyColorMap(np.clip(a / 6000 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    sheet = np.concatenate([v(bg), v(out[len(out) // 3].astype(np.float32)), v(allD[0][len(allD[0]) // 3].astype(np.float32))], 1)
    cv2.imwrite(os.path.join(OUT, f"unipd_empty_{gi}.jpg"), cv2.resize(sheet, None, fx=0.5, fy=0.5))
    print(f"group {gi}: {len(out)} frames", flush=True)
