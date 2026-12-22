import os as _os
import json, collections, sys
R=[json.loads(l) for l in open((_os.environ.get("KJT_TEST_OUT", "test_out") + r"\fp_test\results.jsonl"))]
agg=collections.defaultdict(lambda: dict(fr=0, rawF=0.0, outFfr=0.0, falseS=0.0, under=0.0, mins=0.0, longest=0.0, n=0))
for r in R:
    a=agg[(r["setting"], r["env"])]
    a["fr"]+=r["frames"]; a["rawF"]+=r["raw_false_per100"]*r["frames"]/100; a["outFfr"]+=r["out_false_frames_pct"]*r["frames"]/100
    a["falseS"]+=r["out_false_person_s"]; a["mins"]+=r["minutes"]; a["under"]+=(r["under_frames_pct"] or 0)*r["frames"]/100
    a["longest"]=max(a["longest"], r["longest_false_s"] or 0); a["n"]+=1
envs=[e for e in dict.fromkeys(r["env"] for r in R) if (len(sys.argv) < 2 or e.startswith(sys.argv[1]))]
sets=list(dict.fromkeys(r["setting"] for r in R))
print("false output person-seconds per minute (raw false detections per 100 frames)")
print("setting".ljust(25)+"".join(e[:13].rjust(15) for e in envs))
for s in sets:
    row=s.ljust(25)
    for e in envs:
        a=agg.get((s,e))
        row+= ("-".rjust(15) if not a or not a["fr"] else f"{a['falseS']/a['mins']:5.1f} ({a['rawF']/a['fr']*100:4.1f})".rjust(15))
    print(row)
print("\nmissed-person frames % (people scenes)")
for s in sets:
    row=s.ljust(25)
    for e in ["hall_1person","workshop_1person","room_2people"]:
        a=agg.get((s,e)); row+=("-".rjust(15) if not a else f"{a['under']/a['fr']*100:5.1f}".rjust(15))
    print(row)
