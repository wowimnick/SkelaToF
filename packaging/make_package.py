r"""Assembles the ready-to-run folder of SkelaToF and (optionally) compiles the setup exe.

  <OUT>\SkelaToF 0.1.0 Beta\   the app (self-contained), engine\ (code + encrypted model), runtime\ (Python,
                                        CUDA, TensorRT), sensor\ (k4a), Read me.txt, Third-party notices.txt
  <OUT>\Setup\                          SkelaToF_0.1.0_Beta_Setup.exe (+ .bin parts: the setup is over 2 GB)

Never included: the vendor signing key (vendor\keys), license files, model graphs or engines in plain form, training
code, checkpoints, datasets.

usage: python make_package.py [--out <KJT_BUILD>] [--setup]
"""
import os as _os
import argparse
import compileall
import hashlib
import glob
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE = os.path.dirname(HERE)
VERSION = "0.1.0"
NAME = f"SkelaToF {VERSION} Beta"
ISCC = r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
# Orbbec K4A wrapper v2.0.12 (third_party/orbbec_k4a_wrapper, MIT): the Femto Bolt through the Azure Kinect API.
# (Microsoft's Azure Kinect SDK k4a.dll does not see Orbbec cameras.)
SENSOR_SRC = os.path.join(EDGE, "third_party", "orbbec_k4a_wrapper", "bin")
FORBIDDEN_EXT = {".pem", ".key", ".onnx", ".engine", ".plan", ".pt", ".pth", ".ckpt", ".kjtlic", ".kjc"}


def run(cmd, **kw):
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main(a):
    out = os.path.join(a.out, NAME)
    os.makedirs(out, exist_ok=True)
    # runtime (built once by build_runtime.py, ~6 GB)
    rt = os.path.join(out, "runtime")
    if not os.path.exists(rt):
        staged = os.path.join(a.out, "stage", "runtime")
        if not os.path.exists(staged):
            run([sys.executable, os.path.join(HERE, "build_runtime.py"), staged])
            run([os.path.join(staged, "python.exe"), "-E", "-s", "-m", "compileall", "-q", "-j", "0",
                 "--invalidation-mode", "unchecked-hash", os.path.join(staged, "Lib")])
        os.replace(staged, rt)
    # app: self-contained publish (.NET runtime + Windows App SDK inside). Publish of an unpackaged WinUI app leaves
    # out the compiled XAML (*.xbf) and SkelaToF.pri, so those are copied from the build output it was made from.
    keep = {"runtime", "engine", "sensor"}
    for n in os.listdir(out):
        if n not in keep:
            p = os.path.join(out, n)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    proj = os.path.join(EDGE, "app", "SkelaToF")
    run(["dotnet", "publish", os.path.join(proj, "SkelaToF.csproj"), "-c", "Release", "-r", "win-x64",
         "--self-contained", "true", "-p:Platform=x64", "-o", out])
    bo = os.path.join(proj, "bin", "x64", "Release", "net8.0-windows10.0.19041.0", "win-x64")
    for r, _, fs in os.walk(bo):
        for f in fs:
            if f.endswith(".xbf") or f == "SkelaToF.pri":
                d = os.path.join(out, os.path.relpath(r, bo))
                os.makedirs(d, exist_ok=True)
                shutil.copy2(os.path.join(r, f), d)
    # engine: code + encrypted model package only
    eng = os.path.join(out, "engine")
    shutil.rmtree(eng, ignore_errors=True)
    os.makedirs(os.path.join(eng, "models"))
    for f in glob.glob(os.path.join(EDGE, "engine", "*.py")):
        shutil.copy2(f, eng)
    shutil.copy2(os.path.join(EDGE, "engine", "models", "kjt_model.kjm"), os.path.join(eng, "models"))
    # bytecode next to the code (Program Files is read-only for the engine); hash-checked, so never stale
    import py_compile
    compileall.compile_dir(eng, quiet=1, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
    # sensor library
    sen = os.path.join(out, "sensor")
    shutil.rmtree(sen, ignore_errors=True)
    shutil.copytree(SENSOR_SRC, sen, ignore=shutil.ignore_patterns("*.lib", "*.pdb"))
    shutil.copy2(os.path.join(SENSOR_SRC, "..", "LICENSE.txt"), os.path.join(sen, "Orbbec K4A wrapper license.txt"))
    for f in ("Read me.txt", "Third-party notices.txt"):
        shutil.copy2(os.path.join(HERE, f), out)
    # safety: nothing secret or unencrypted in the folder
    bad = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs
           if os.path.splitext(f)[1].lower() in FORBIDDEN_EXT or "vendor" in f.lower() and "sign" in f.lower()]
    bad = [b for b in bad if "site-packages" not in b]  # (library packages may carry test fixtures; checked separately)
    if bad:
        raise SystemExit(f"refusing to package: {bad}")
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    print(f"ready folder: {out} ({total / 1e9:.2f} GB)")
    # runtime ID: an update setup (no runtime inside) only installs over this exact runtime
    listing = sorted(f"{os.path.relpath(os.path.join(r, f), rt)}|{os.path.getsize(os.path.join(r, f))}"
                     for r, _, fs in os.walk(rt) for f in fs if f != "kjt_runtime_id.txt" and not f.endswith(".pyc"))
    rid = hashlib.sha256("\n".join(listing).encode()).hexdigest()[:16]
    with open(os.path.join(rt, "kjt_runtime_id.txt"), "w") as f:
        f.write(rid)
    print(f"runtime ID {rid}")
    iss = [f"/DSrcDir={out}", f"/DOutDir={os.path.join(a.out, 'Setup')}", f"/DAppVersion={VERSION}", f"/DRuntimeId={rid}"]
    if a.setup:
        run([ISCC] + iss + [os.path.join(HERE, "setup.iss")])
    if a.update:
        run([ISCC] + iss + ["/DUpdateOnly=1", os.path.join(HERE, "setup.iss")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=os.path.abspath, default=os.environ.get("KJT_BUILD") or os.path.join(EDGE, "build"))
    ap.add_argument("--setup", action="store_true", help="full setup (runtime included, ~2.9 GB)")
    ap.add_argument("--update", action="store_true", help="update setup without the runtime (small; needs an install)")
    main(ap.parse_args())
