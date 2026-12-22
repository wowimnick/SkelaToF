"""Pictures of false people: reruns one (setting, clip) through the engine and saves frames where the output has more
people than are really there (red = sent to the game, yellow = frame-model detection not confirmed by the tracker).
usage: python fp_viz.py <setting> <clip name prefix> [<setting> <clip> ...]  -> <KJT_TEST_OUT>/fp_test/viz/"""
import os, sys
import numpy as np, cv2
import fp_test as T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "engine"))
from skeleton import CX, CY, FX, FY  # noqa: E402

OUT = os.path.join(T.W, "viz")
os.makedirs(OUT, exist_ok=True)
BONES = [(9, 11), (11, 13), (10, 12), (12, 14), (5, 7), (7, 17), (6, 8), (8, 18), (5, 6), (9, 10), (5, 9), (6, 10), (0, 5), (0, 6)]


def draw(img, P, col):
    z = np.clip(P[:, 2], 0.1, None)
    uv = np.stack([P[:, 0] / z * FX + CX, P[:, 1] / z * FY + CY], -1).astype(int)
    for a, b in BONES:
        if a < len(uv) and b < len(uv):
            cv2.line(img, tuple(uv[a]), tuple(uv[b]), col, 2)
    for p in uv:
        cv2.circle(img, tuple(p), 3, col, -1)
    return uv


def main():
    eng = T.KE.Engine(port=47991)
    eng.frame_model = T.FMWrap(eng.frame_model)
    envs = {k: v[0]() for k, v in T.ENVS.items() if k.startswith("mount_")}
    args = sys.argv[1:]
    for s, prefix in zip(args[::2], args[1::2]):
        desc, fn, over = T.SETTINGS[s]
        clip = next(c for cl in envs.values() for c in cl if c["name"].startswith(prefix))
        cc = fn(clip)
        grabs = []

        def wp(dm, irm, people, dets, idx, _orig=eng.write_preview):
            if len(people) > clip["truth"]:
                d = dm.float().cpu().numpy()
                img = cv2.applyColorMap(np.clip(d / 6000 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_BONE)
                ids = {id(p["P_v"]) for p in people}
                for de in dets:
                    if all(np.abs(de["P_v"] - p["P_v"]).max() > 1e-6 for p in people):
                        draw(img, de["P_v"], (0, 220, 255))
                for p in people:
                    uv = draw(img, p["P_v"], (40, 40, 255))
                    cv2.putText(img, f"id {p['id']} {p['conf']:.2f}", tuple(uv[0] + [5, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 255), 2)
                cv2.putText(img, f"{s} | {clip['name']} | frame {idx}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                grabs.append(img)
            return _orig(dm, irm, people, dets, idx)

        eng.write_preview = wp
        T.run_clip(eng, cc, over)
        eng.write_preview = type(eng).write_preview.__get__(eng)
        if grabs:
            pick = [grabs[i] for i in np.linspace(0, len(grabs) - 1, min(4, len(grabs))).astype(int)]
            sheet = np.concatenate(pick, 1)
            p = os.path.join(OUT, f"{s}__{clip['name']}.jpg")
            cv2.imwrite(p, cv2.resize(sheet, None, fx=0.5, fy=0.5))
            print(f"{s} {clip['name']}: {len(grabs)} frames with false output -> {p}", flush=True)
        else:
            print(f"{s} {clip['name']}: no false output", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
