import os as _os
import json, os, collections, numpy as np
import poses as PZ
OUT = (_os.environ.get("KJT_TEST_OUT", "test_out") + r"\pose_test")
JN = {9: "L hip", 10: "R hip", 11: "L knee", 12: "R knee", 13: "L ankle", 14: "R ankle", 5: "L shoulder", 6: "R shoulder",
      7: "L elbow", 8: "R elbow", 22: "L wrist", 21: "R wrist"}
for kind in ("sim", "real"):
    f = os.path.join(OUT, f"{kind}_results.json")
    if not os.path.exists(f):
        continue
    R = json.load(open(f))
    print(f"\n{kind.upper()}: mean joint error cm (pelvis-aligned, 12 joints) | found % | extra people per frame | most-wrong joint")
    print("pose".ljust(22) + "".join(h.rjust(16) for h in ("as recorded", "medium noise", "heavy noise")) + "   found%  extra  worst joint")
    for c in PZ.CATS:
        rs = [r for r in R if r["cat"] == c]
        if not rs:
            continue
        row = PZ.TITLES[c][:21].ljust(22)
        for lv in (0, 1, 2):
            x = [r for r in rs if r["noise"] == lv]
            e = [r["err_pel"] for r in x if r["err_pel"] is not None]
            row += (f"{np.mean(e) * 100:5.1f} (n={len(x)})" if e else "-").rjust(16)
        fd = np.mean([r["found"] for r in rs]) * 100
        ex = np.mean([r["extra"] for r in rs])
        wj = collections.Counter(j for r in rs for j in r["worst_joint"]).most_common(2)
        print(row + f"   {fd:5.0f}  {ex:5.2f}  " + ", ".join(JN.get(j, str(j)) for j, _ in wj))
