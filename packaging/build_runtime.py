r"""Builds the engine's self-contained Python runtime (no conda, no system Python needed) from the dev environment.

Copies the interpreter, the standard library and only the packages the engine uses (found by recording every import
and every loaded DLL of a real engine run: model load, recording playback, floor, background, benchmark). Trimmed:
  - PyTorch: headers, import libraries, debug symbols and the cuDNN kernel libraries (the engine runs its networks in
    TensorRT; PyTorch only does buffers and simple GPU maths)
  - TensorRT: the data-centre builder resources (sm90 H100, sm100 B200); the PTX resource covers any other GPU
  - the leftover '~ib' folder of an interrupted pip uninstall
Includes the NVIDIA CUDA / cuBLAS / TensorRT runtime DLLs that ship inside the torch and tensorrt wheels
(redistributable under NVIDIA's terms). The NVIDIA display driver is not included (it cannot be redistributed).

usage: python build_runtime.py <out_dir>
"""
import fnmatch
import os
import shutil
import sys

ENV = os.environ.get("KJT_ENV", sys.prefix)  # the conda environment to copy the runtime from
SP = os.path.join(ENV, "Lib", "site-packages")

ROOT_FILES = ["python.exe", "pythonw.exe", "python311.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll",
              "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
              "msvcp140_codecvt_ids.dll", "concrt140.dll", "ucrtbase.dll", "zlib.dll", "api-ms-win-*.dll",
              "LICENSE_PYTHON.txt"]
LIBRARY_BIN = ["ffi*.dll", "LIBBZ2.dll", "liblzma.dll", "libcrypto-3-x64.dll", "libssl-3-x64.dll", "libexpat.dll",
               "expat.dll", "sqlite3.dll", "mkl_rt.2.dll", "mkl_core.2.dll", "mkl_intel_thread.2.dll",
               "mkl_sequential.2.dll", "mkl_def.2.dll", "mkl_mc3.2.dll", "mkl_avx2.2.dll", "mkl_avx512.2.dll",
               "mkl_vml_*.dll", "libiomp5md.dll", "tbb12.dll", "tbbmalloc.dll"]
STDLIB_SKIP = {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "__pycache__"}
PACKAGES = ["torch", "torchgen", "tensorrt", "tensorrt_bindings", "tensorrt_libs", "numpy", "numpy.libs", "scipy",
            "scipy.libs", "cv2", "cryptography", "cffi", "charset_normalizer", "Cython", "dill", "colorama", "tqdm",
            "filelock", "fsspec", "jinja2", "markupsafe", "networkx", "sympy", "mpmath"]
SINGLE = ["_cffi_backend.cp311-win_amd64.pyd", "typing_extensions.py", "pynvml.py", "cython.py"]
DIST = ["torch-*", "tensorrt_cu12-*", "tensorrt_cu12_bindings-*", "tensorrt_cu12_libs-*", "numpy-*", "scipy-*",
        "opencv_python-5*", "cryptography-*", "cffi-*", "typing_extensions-*", "filelock-*", "fsspec-*", "jinja2-*",
        "markupsafe-3.0.4*", "networkx-*", "sympy-*", "mpmath-*", "nvidia_ml_py-*", "charset_normalizer-*",
        "tqdm-*", "colorama-*", "dill-*", "Cython-*"]
SKIP = ["*.lib", "*.pdb", "*.pyi", "include", "~ib", "test", "tests", "__pycache__",
        "cudnn_adv64_9.dll", "cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
        "cudnn_heuristic64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll", "cudnn_graph64_9.dll",
        "nvinfer_builder_resource_sm90_11.dll", "nvinfer_builder_resource_sm100_11.dll"]


def ignore(_d, names):
    return {n for n in names if any(fnmatch.fnmatch(n, p) for p in SKIP)}


def glob_copy(src_dir, patterns, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for n in os.listdir(src_dir):
        if any(fnmatch.fnmatch(n.lower(), p.lower()) for p in patterns):
            p = os.path.join(src_dir, n)
            if os.path.isdir(p):
                shutil.copytree(p, os.path.join(dst_dir, n), ignore=ignore, dirs_exist_ok=True)
            else:
                shutil.copy2(p, dst_dir)


def main(out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; remove it first")
    glob_copy(ENV, ROOT_FILES, out)
    shutil.copytree(os.path.join(ENV, "DLLs"), os.path.join(out, "DLLs"), ignore=ignore)
    glob_copy(os.path.join(ENV, "Library", "bin"), LIBRARY_BIN, os.path.join(out, "Library", "bin"))
    lib = os.path.join(ENV, "Lib")
    os.makedirs(os.path.join(out, "Lib"))
    for n in os.listdir(lib):
        if n in STDLIB_SKIP:
            continue
        p = os.path.join(lib, n)
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(out, "Lib", n), ignore=ignore)
        else:
            shutil.copy2(p, os.path.join(out, "Lib"))
    osp = os.path.join(out, "Lib", "site-packages")
    for pk in PACKAGES:
        print("copying", pk, flush=True)
        shutil.copytree(os.path.join(SP, pk), os.path.join(osp, pk), ignore=ignore)
    for f in SINGLE:
        shutil.copy2(os.path.join(SP, f), osp)
    glob_copy(SP, [d + ".dist-info" for d in DIST], osp)
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    print(f"runtime: {total / 1e9:.2f} GB in {out}")


if __name__ == "__main__":
    main(sys.argv[1])
