"""Download a subset of HA4M (CC BY 4.0, https://baltig.cnr.it/ISP/ha4m): every STEP-th frame of Depth, Infrared and
Skeletons for a few sequences, from the public ownCloud share (WebDAV).

usage: python ha4m_fetch.py <out_dir> SEQ [SEQ ...]      e.g. IDU001V001 IDU023V001 IDU035V001
       CLIP=900:300:2 python ha4m_fetch.py <out_dir> SEQ    one continuous stretch (frames 900-1199, every 2nd)
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import base64
import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://cloud.cnr.it/owncloud/public.php/webdav"
AUTH = "Basic " + base64.b64encode(b"j5BZvG1sXPzh6x1:").decode()
STEP = int(os.environ.get("STEP", 10))
INTR = "https://baltig.cnr.it/ISP/ha4m/-/raw/master/Camera%20Intrinsics%20-%20{}.txt"


def req(url, method="GET", depth=None):
    r = urllib.request.Request(url, method=method, headers={"Authorization": AUTH, **({"Depth": depth} if depth else {})})
    return urllib.request.urlopen(r, timeout=120).read()


def ls(path):
    for attempt in range(5):
        try:
            xml = req(BASE + urllib.parse.quote(path), "PROPFIND", "1").decode()
            break
        except Exception:
            if attempt == 4:
                raise
            import time
            time.sleep(5)
    hrefs = re.findall(r"<d:href>([^<]*)</d:href>", xml)
    return [urllib.parse.unquote(h).split("/webdav", 1)[1] for h in hrefs[1:]]


def get(src, dst):
    if os.path.exists(dst):
        return
    for attempt in range(5):  # the server drops connections now and then
        try:
            data = req(BASE + urllib.parse.quote(src))
            break
        except Exception as e:
            if attempt == 4:
                print("  failed:", src, e, flush=True)
                return
            import time
            time.sleep(3 * (attempt + 1))
    with open(dst + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dst + ".tmp", dst)


out = sys.argv[1]
for seq in sys.argv[2:]:
  try:
    cam = ls(f"/{seq}/Depth")[0].rstrip("/").split("/")[-1]
    names = sorted(os.path.basename(p) for p in ls(f"/{seq}/Depth/{cam}/"))
    keep = [n[:-4] for n in names if n.endswith(".png")][::STEP]
    dest = seq
    if os.environ.get("CLIP"):  # CLIP=start:count:step -> one continuous stretch, saved as <seq>_clip
        a, n, s = (int(v) for v in os.environ["CLIP"].split(":"))
        keep = [n_[:-4] for n_ in names if n_.endswith(".png")][a:a + n:s]
        dest = seq + "_clip"
    print(f"{seq}: camera {cam}, {len(names)} frames, fetching {len(keep)}", flush=True)
    jobs = []
    for kind, ext in (("Depth", ".png"), ("Infrared", ".png"), ("Skeletons", ".txt")):
        d = os.path.join(out, dest, kind)
        os.makedirs(d, exist_ok=True)
        jobs += [(f"/{seq}/{kind}/{cam}/{n}{ext}", os.path.join(d, n + ext)) for n in keep]
    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(lambda j: get(*j), jobs)):
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    ip = os.path.join(out, f"intrinsics_{cam}.txt")
    if not os.path.exists(ip):
        with open(ip, "wb") as f:
            f.write(urllib.request.urlopen(INTR.format(cam), timeout=60).read())
    open(os.path.join(out, dest, "camera.txt"), "w").write(cam)
    lp = os.path.join(out, dest, "Labels.txt")
    if not os.path.exists(lp):
        get(f"/{seq}/Labels.txt", lp)
  except Exception as e:  # skip a sequence the server will not list, keep going
    print(f"{seq}: skipped ({e})", flush=True)
print("done")
