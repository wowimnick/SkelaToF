"""Tiny command-line client for the engine's control port (testing / scripting).

usage: python engine_cli.py <cmd> [json-args]      e.g.  engine_cli.py open_recording '{"path": "G:/.../x.kjrec"}'
       python engine_cli.py udp [seconds]           listen on the UDP output port and summarise packets
"""
import json
import socket
import sys
import time


def call(cmd, args=None, port=47800, timeout=180):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    f = s.makefile("rwb")
    f.write((json.dumps(dict(id=1, cmd=cmd, args=args or {})) + "\n").encode())
    f.flush()
    for line in f:
        m = json.loads(line)
        if m.get("id") == 1:
            s.close()
            return m
    return None


def udp(seconds=5.0, port=9100):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
    s.settimeout(1.0)
    n, ids, t0, last = 0, {}, time.time(), None
    while time.time() - t0 < seconds:
        try:
            m = json.loads(s.recv(65536))
        except socket.timeout:
            continue
        n += 1
        last = m
        for p in m["people"]:
            ids[p["id"]] = ids.get(p["id"], 0) + 1
    print(f"{n} packets in {seconds:.0f} s ({n / seconds:.1f}/s); IDs seen (frames): {ids}")
    if last and last["people"]:
        p = last["people"][0]
        print("last packet, first person:", {k: v for k, v in p.items() if k != "joints"}, "joints[0..2]:", p["joints"][:3])


if __name__ == "__main__":
    if sys.argv[1] == "udp":
        udp(float(sys.argv[2]) if len(sys.argv) > 2 else 5.0)
    else:
        r = call(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else None)
        print(json.dumps(r, indent=1)[:4000])
