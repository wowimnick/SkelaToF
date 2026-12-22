r"""Build TensorRT engines from deploy/frame_*.onnx (TensorRT 11: strongly typed, so precision = the ONNX graph's types).

  frame_fp32_b{B}.engine   FP32 graph, TF32 tensor cores OFF (exact FP32 maths)
  frame_tf32_b{B}.engine   FP32 graph, TF32 tensor cores ON for matmuls / convolutions
  frame_fp16_b{B}.engine   FP16 network, FP32 fusion
  frame_bf16_b{B}.engine   BF16 network, FP32 fusion
Builder optimisation level 5 (searches the most kernels), shared timing cache. Writes deploy/build_stats.json.
usage: python build_trt.py [b1,b4] [fp32,tf32,fp16,bf16]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import sys
import time

import tensorrt as trt

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy")
LOG = trt.Logger(trt.Logger.WARNING)


def build(onnx_path, engine_path, tf32, level=5):
    b = trt.Builder(LOG)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, LOG)
    if not p.parse_from_file(onnx_path):
        raise RuntimeError("\n".join(str(p.get_error(i)) for i in range(p.num_errors)))
    c = b.create_builder_config()
    c.builder_optimization_level = level
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if tf32:
        c.set_flag(trt.BuilderFlag.TF32)
    cache_f = os.path.join(D, "timing.cache")
    cache = c.create_timing_cache(open(cache_f, "rb").read() if os.path.exists(cache_f) else b"")
    c.set_timing_cache(cache, ignore_mismatch=False)
    t0 = time.time()
    ser = b.build_serialized_network(net, c)
    if ser is None:
        raise RuntimeError("build failed")
    dt = time.time() - t0
    open(engine_path, "wb").write(ser)
    open(cache_f, "wb").write(memoryview(c.get_timing_cache().serialize()))
    return dict(build_s=round(dt, 1), engine_mb=round(os.path.getsize(engine_path) / 1e6, 1), layers=net.num_layers)


def main(batches, precs):
    sf = os.path.join(D, "build_stats.json")
    stats = json.load(open(sf)) if os.path.exists(sf) else {}
    for B in batches:
        for pr in precs:
            src = os.path.join(D, f"frame_{'fp32' if pr == 'tf32' else pr}_b{B}.onnx")
            name = f"frame_{pr}_b{B}"
            print(f"building {name} ...", flush=True)
            try:
                s = build(src, os.path.join(D, name + ".engine"), tf32=(pr == "tf32"))
            except Exception as e:
                s = dict(error=f"{type(e).__name__}: {e}"[:500])
            stats[name] = s
            print(f"  {name}: {s}", flush=True)
            json.dump(stats, open(sf, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main([int(b[1:]) for b in (a[0] if a else "b1,b4").split(",")], (a[1] if len(a) > 1 else "fp32,tf32,fp16,bf16").split(","))
