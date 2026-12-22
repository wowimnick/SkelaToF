"""ID-tracking check on the crossing recordings, through the running engine and its real UDP output.

Plays each recording once (no loop, 4x speed), collects the UDP packets and reports per recording:
  IDs        distinct IDs output (ideal = number of people)
  slots      distinct player slots used
  jumps      frames where an ID's pelvis moved > 0.45 m between consecutive frames (an ID hopping to another person)
  crossing   for the movers that cross the base person: does the ID that started on one side end on the other side
             (i.e. kept its identity through the crossing)?
  uncertain  share of person-frames flagged uncertain (crossing)
usage: python eval_tracking.py   (engine must be running and licensed; nothing else may listen on UDP 9100)
"""
import os as _os
import json
import socket
import time

from engine_cli import call

RECS = {"cross2_jump_walk": 2, "cross2_same_depth": 2, "cross3_mixed": 3}


def run(name, n_people):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 9100))
    s.settimeout(0.5)
    call("set_config", {"playback": {"loop": False}})
    call("set_speed", {"speed": 4.0})
    call("open_recording", {"path": (_os.environ.get("KJT_DATA", "kjt_data") + f"/kjt_recordings/{name}.kjrec"), "play": True})
    frames, t0, idle = {}, time.time(), 0
    while time.time() - t0 < 30 and idle < 6:
        try:
            m = json.loads(s.recv(65536))
            idle = 0
        except socket.timeout:
            idle += 1
            continue
        frames[m["frame"]] = m["people"]
    s.close()
    call("set_speed", {"speed": 1.0})
    call("set_config", {"playback": {"loop": True}})
    traj, unc, pf = {}, 0, 0
    for f in sorted(frames):
        for p in frames[f]:
            j = p["joints"]
            pel = ((j[9][0] + j[10][0]) / 2, (j[9][2] + j[10][2]) / 2)
            traj.setdefault(p["id"], []).append((f, pel, p["slot"]))
            unc += p["uncertain"]
            pf += 1
    jumps = 0
    for tid, tr in traj.items():
        for (f0, a, _), (f1, b, _) in zip(tr, tr[1:]):
            if f1 - f0 == 1 and ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 > 0.45:
                jumps += 1
    long_ids = {k: v for k, v in traj.items() if len(v) > 20}
    # crossing check: an ID that spans the whole crossing should end on the opposite side (x) of where it started,
    # relative to the others' mean
    side = []
    for tid, tr in long_ids.items():
        x0, x1 = tr[0][1][0], tr[-1][1][0]
        side.append((tid, len(tr), round(x0, 2), round(x1, 2), tr[0][2]))
    return dict(frames=len(frames), ids=len(traj), ids_long=len(long_ids), slots=len({p[2] for v in traj.values() for p in v}),
                jumps=jumps, uncertain=round(unc / max(pf, 1), 3), tracks=side, expected_people=n_people)


if __name__ == "__main__":
    for name, n in RECS.items():
        r = run(name, n)
        print(name, json.dumps(r))
