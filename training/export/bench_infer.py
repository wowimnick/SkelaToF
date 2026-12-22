r"""Inference backends for the frame model + full performance / accuracy benchmark.

Backends (all run the same graph: network + heatmap decode + sensor-depth fusion):
  torch_fp32         PyTorch eager, FP32
  torch_amp16        PyTorch eager, autocast FP16 (what training / evaluation used so far)
  torch_fp16         PyTorch eager, network in FP16 (weights converted), fusion FP32
  ort_cuda_fp32/16   ONNX Runtime 1.32, CUDA execution provider, IO binding (no host copies), graph optimisation ALL
  ort_trt_fp16       ONNX Runtime, TensorRT execution provider (if this ORT build can load TensorRT)
  trt_fp32/tf32/fp16 TensorRT 11.5 engine, opt level 5, executed with execute_async_v3 on torch-owned buffers
  ..._graph          same, replayed as a captured CUDA Graph (removes the per-layer CPU launch cost)
Metrics per backend (batch 1 = live, one camera frame; batch 4 = throughput):
  latency mean / p50 / p90 / p99 / min / max / std (ms, CUDA events, 500 runs after 50 warm-up), throughput (frames/s),
  CPU time per frame (ms), GPU memory used by the backend (MB, device free-memory delta), average power (W) and GPU
  utilisation over a 10 s sustained run, energy per frame (mJ), load / first-inference time (s),
  end-to-end live latency: raw depth uint16 on the host -> GPU -> model -> skeletons on the host (+ temporal net).
Accuracy per backend: the held-out multi-angle real test (subjects 1-2, all 5 cameras, 15,131 frames, unipd_s12_test)
  scored exactly like honest_eval (all frames, 12 joints aligned per frame, ours vs Azure), plus deviation from
  torch_fp32 (joint position difference mm mean / p99 / max, person score agreement).
-> deploy/bench.json, deploy/bench_report.md
usage: python bench_infer.py [speed|accuracy|all]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import statistics
import sys
import threading
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "deploy")
CKPT = os.path.join(HERE, "_archive", "depth_pose_step10000_final.pt")
TEST_DEPTH = (_os.environ.get("KJT_DATA", "kjt_data") + r"\unipd_s12_test_depth.u16")


# --------------------------------------------------------------------------------------------------------------------
# backends: obj(x) with x (B, 3, H, W) float32 cuda -> (score, abs3d, vis, kp2d) cuda float32


class TorchBackend:
    def __init__(self, mode, B):
        import export_onnx as E
        torch.backends.mha.set_fastpath_enabled(mode != "fp16_fast")
        m = E.load(CKPT).cuda()
        self.mode = mode
        if mode == "fp16":
            m = m.half()
            m.intr.data = m.intr.data.float()
            self.f = E.Deploy(m, torch.float16).eval()
        else:
            self.f = E.Deploy(m, torch.float32).eval()

    @torch.no_grad()
    def __call__(self, x):
        if self.mode == "amp16":
            with torch.autocast("cuda", dtype=torch.float16):
                return self.f(x)
        return self.f(x)


class TRTBackend:
    def __init__(self, engine, graph=False):
        import tensorrt as trt
        self.trt = trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = rt.deserialize_cuda_engine(open(engine, "rb").read())
        self.ctx = self.eng.create_execution_context()
        self.names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.out = {}
        tmap = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.BOOL: torch.bool,
                trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
        for n in self.names:
            shp = tuple(self.eng.get_tensor_shape(n))
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.inp = torch.zeros(shp, dtype=tmap[self.eng.get_tensor_dtype(n)], device="cuda")
                self.ctx.set_tensor_address(n, self.inp.data_ptr())
                self.in_name = n
            else:
                self.out[n] = torch.zeros(shp, dtype=tmap[self.eng.get_tensor_dtype(n)], device="cuda")
                self.ctx.set_tensor_address(n, self.out[n].data_ptr())
        self.stream = torch.cuda.Stream()
        self.graph = None
        if graph:
            for _ in range(3):  # warm up outside capture
                self._run()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.ctx.execute_async_v3(self.stream.cuda_stream)

    def _run(self):
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        cur.wait_stream(self.stream)

    def __call__(self, x):
        self.inp.copy_(x)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._run()
        return self.out["score"], self.out["abs3d"], self.out["vis"], self.out["kp2d"]


class ORTBackend:
    def __init__(self, onnx_path, provider, graph=False):
        import onnxruntime as ort
        ort.preload_dlls()
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if provider == "trt":
            prov = [("TensorrtExecutionProvider", dict(trt_fp16_enable=True, trt_engine_cache_enable=True,
                                                         trt_engine_cache_path=os.path.join(D, "ort_trt_cache"),
                                                         trt_builder_optimization_level=5)),
                    "CUDAExecutionProvider"]
        else:
            prov = [("CUDAExecutionProvider", dict(enable_cuda_graph=graph, cudnn_conv_algo_search="EXHAUSTIVE"))]
        self.s = ort.InferenceSession(onnx_path, so, providers=prov)
        self.active = self.s.get_providers()
        if provider == "trt" and "TensorrtExecutionProvider" not in self.active:
            raise RuntimeError("ONNX Runtime's TensorRT provider needs TensorRT 10 (nvinfer_10.dll); only TensorRT 11 "
                               "is installed and NVIDIA's package index is unreachable, so ORT fell back to CUDA")
        self.io = self.s.io_binding()
        i = self.s.get_inputs()[0]
        self.inp = torch.zeros(i.shape, dtype=torch.float32, device="cuda")
        self.io.bind_input(i.name, "cuda", 0, np.float32, list(self.inp.shape), self.inp.data_ptr())
        self.out = {}
        for o in self.s.get_outputs():
            self.out[o.name] = torch.zeros(o.shape, dtype=torch.float32, device="cuda")
            self.io.bind_output(o.name, "cuda", 0, np.float32, list(o.shape), self.out[o.name].data_ptr())

    def __call__(self, x):
        self.inp.copy_(x)
        torch.cuda.current_stream().synchronize()
        self.s.run_with_iobinding(self.io)
        return self.out["score"], self.out["abs3d"], self.out["vis"], self.out["kp2d"]


def make(name, B):
    pr = name.split("_")[1] if name.count("_") >= 1 else ""
    if name.startswith("torch_"):
        return TorchBackend(name[6:], B)
    if name.startswith("trt_"):
        prec = name.split("_")[1]
        return TRTBackend(os.path.join(D, f"frame_{prec}_b{B}.engine"), graph=name.endswith("_graph"))
    if name.startswith("ort_cuda_"):
        prec = name.split("_")[2]
        return ORTBackend(os.path.join(D, f"frame_{prec}_b{B}.onnx"), "cuda", graph=name.endswith("_graph"))
    if name == "ort_trt_fp16":
        return ORTBackend(os.path.join(D, f"frame_fp32_b{B}.onnx"), "trt")
    raise ValueError(name)


BACKENDS = ["torch_fp32", "torch_amp16", "torch_fp16", "ort_cuda_fp32", "ort_cuda_fp16", "ort_cuda_fp16_graph",
            "ort_trt_fp16", "trt_fp32", "trt_tf32", "trt_fp16", "trt_fp32_graph", "trt_tf32_graph", "trt_fp16_graph"]


# --------------------------------------------------------------------------------------------------------------------


class Sampler(threading.Thread):
    """GPU power (W) and utilisation (%) every 50 ms via NVML"""

    def __init__(self):
        super().__init__(daemon=True)
        import pynvml
        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        self.p, self.u, self.stop_ = [], [], False

    def run(self):
        while not self.stop_:
            self.p.append(self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000)
            self.u.append(self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu)
            time.sleep(0.05)


def real_frames(n, B):
    from model_depth import H, W
    mm = np.memmap(TEST_DEPTH, np.uint16, "r", shape=(os.path.getsize(TEST_DEPTH) // (2 * H * W), H, W))
    idx = np.linspace(0, len(mm) - 1, n * B).astype(int)
    return np.asarray(mm[idx]).reshape(n, B, H, W)


def to_input(d16):
    """raw depth mm uint16 (B, H, W) on the GPU -> model input (B, 3, H, W)"""
    from model_depth import ZMAX_IN
    x = torch.zeros(d16.shape[0], 3, *d16.shape[1:], device="cuda")
    x[:, 0] = d16.float() / (1000 * ZMAX_IN)
    return x


def speed(name, B, runs=500, warm=50):
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    t0 = time.time()
    be = make(name, B)
    frames = real_frames(64, B)
    xs = [to_input(torch.from_numpy(f.astype(np.int32)).cuda()) for f in frames[:8]]
    be(xs[0])
    torch.cuda.synchronize()
    load_s = time.time() - t0
    res = dict(backend=name, batch=B, load_s=round(load_s, 2))
    if hasattr(be, "active"):
        res["providers"] = be.active
    for i in range(warm):
        be(xs[i % len(xs)])
    torch.cuda.synchronize()
    st, en = [torch.cuda.Event(enable_timing=True) for _ in range(runs)], [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
    cpu0 = time.process_time()
    w0 = time.perf_counter()
    for i in range(runs):
        st[i].record()
        be(xs[i % len(xs)])
        en[i].record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - w0
    cpu = time.process_time() - cpu0
    lat = sorted(s.elapsed_time(e) for s, e in zip(st, en))
    q = lambda p: lat[min(int(p * len(lat)), len(lat) - 1)]
    res.update(lat_mean=statistics.mean(lat), lat_p50=q(0.5), lat_p90=q(0.9), lat_p99=q(0.99), lat_min=lat[0],
               lat_max=lat[-1], lat_std=statistics.pstdev(lat), fps=runs * B / wall, cpu_ms_per_frame=cpu * 1000 / (runs * B),
               gpu_mem_mb=(free0 - torch.cuda.mem_get_info()[0]) / 2 ** 20)
    # host cost: CPU time to queue one frame (GPU idle before each call)
    enq = []
    for i in range(100):
        torch.cuda.synchronize()
        t = time.perf_counter()
        be(xs[i % len(xs)])
        enq.append((time.perf_counter() - t) * 1000)
    torch.cuda.synchronize()
    res["enqueue_ms"] = statistics.median(enq)
    # live pacing: one frame every 33.3 ms (camera 30 fps) for 10 s: power, GPU busy share
    s = Sampler()
    s.start()
    t0 = time.perf_counter()
    k = 0
    while time.perf_counter() - t0 < 10:
        be(xs[k % len(xs)])
        torch.cuda.synchronize()
        k += 1
        nxt = t0 + k / 30.0
        while time.perf_counter() < nxt:
            time.sleep(0.001)
    s.stop_ = True
    s.join()
    res.update(power_w_at_30fps=statistics.mean(s.p[2:]), gpu_util_at_30fps=statistics.mean(s.u[2:]))
    # sustained 10 s flat out: power, utilisation, energy per frame
    s = Sampler()
    s.start()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 10:
        be(xs[n % len(xs)])
        n += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    s.stop_ = True
    s.join()
    pw = statistics.mean(s.p[2:]) if len(s.p) > 4 else None
    res.update(power_w=pw, gpu_util=statistics.mean(s.u[2:]) if len(s.u) > 4 else None, sustained_fps=n * B / dt,
               energy_mj_per_frame=pw / (n * B / dt) * 1000 if pw else None)
    # end-to-end live path (batch 1 only): host uint16 depth -> GPU -> model -> skeletons on host
    if B == 1:
        pin = torch.from_numpy(frames[0].astype(np.int16).view(np.int16)).pin_memory()
        e2e = []
        for i in range(200):
            t = time.perf_counter()
            d = pin.cuda(non_blocking=True).view(torch.int16).to(torch.int32) & 0xFFFF
            out = be(to_input(d))
            sc, ab = out[0].cpu(), out[1].cpu()
            e2e.append((time.perf_counter() - t) * 1000)
        e2e = sorted(e2e[20:])
        res.update(e2e_mean=statistics.mean(e2e), e2e_p99=e2e[int(0.99 * len(e2e)) - 1])
    del be
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def accuracy(name, B=4):
    """the multi-angle held-out test through this backend; returns honest metrics + deviation from torch_fp32"""
    import honest_eval as HE
    from model_depth import H, W
    takes = torch.load(HE.ANGLES, weights_only=False)
    mm = np.memmap(TEST_DEPTH, np.uint16, "r", shape=(os.path.getsize(TEST_DEPTH) // (2 * H * W), H, W))
    be = make(name, B)
    n = len(mm)
    S = np.zeros((n, 8), np.float32)
    A = np.zeros((n, 8, 30, 3), np.float32)
    for i0 in range(0, n, B):
        d = np.asarray(mm[i0:i0 + B])
        k = len(d)
        if k < B:
            d = np.concatenate([d, np.zeros((B - k, H, W), d.dtype)])
        x = to_input(torch.from_numpy(d.astype(np.int32)).cuda())
        sc, ab = be(x)[:2]
        S[i0:i0 + k], A[i0:i0 + k] = sc[:k].cpu().numpy(), ab[:k].cpu().numpy()
    del be
    torch.cuda.empty_cache()
    rows = []
    for tk in takes:
        for j in range(len(tk["idx"])):
            g = tk["g12"][j]
            fi = tk["off"] + j
            keep = np.flatnonzero(1 / (1 + np.exp(-S[fi])) > 0.5)
            P = None
            if len(keep):
                best = min((A[fi, q] for q in keep), key=lambda p: np.linalg.norm(p[[9, 10]].mean(0) - g[:2].mean(0)))
                if np.linalg.norm(best[[9, 10]].mean(0) - g[:2].mean(0)) < 0.6:
                    P = best
            e, l, w, pj = HE.frame_metrics(g, P, g[4, 1] - g[5, 1])
            rows.append((tk["name"], bool(tk["good"][j]), e, l, w, P is None, pj, tk["motion"], str(tk["facing"][j])))
    return HE.summarize_angles(rows), S, A


def main(what):
    out = os.path.join(D, "bench.json")
    R = json.load(open(out)) if os.path.exists(out) else {}
    if what in ("speed", "all"):
        R["speed"] = []
        for B in (1, 4):
            for name in BACKENDS:
                try:
                    r = speed(name, B)
                except Exception as e:
                    r = dict(backend=name, batch=B, error=f"{type(e).__name__}: {e}"[:300])
                R["speed"].append(r)
                print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
                json.dump(R, open(out, "w"), indent=1)
    if what in ("accuracy", "all"):
        R["accuracy"] = {}
        ref = None
        for name in ["torch_fp32", "torch_amp16", "ort_cuda_fp32", "ort_cuda_fp16", "trt_fp32", "trt_tf32", "trt_fp16"]:
            try:
                s, S, A = accuracy(name)
            except Exception as e:
                R["accuracy"][name] = dict(error=f"{type(e).__name__}: {e}"[:300])
                print(name, R["accuracy"][name], flush=True)
                continue
            r = dict(summary=s)
            if ref is None:
                ref = (S, A)
            else:
                agree = ((S > 0) == (ref[0] > 0))
                both = (S > 0) & (ref[0] > 0)
                dev = np.linalg.norm(A - ref[1], axis=-1)[both] * 1000
                r.update(score_agree=float(agree.mean()), dev_mean_mm=float(dev.mean()), dev_p99_mm=float(np.percentile(dev, 99)),
                         dev_max_mm=float(dev.max()))
            R["accuracy"][name] = r
            print(name, f"all {s['all']['err12']:.2f} mm, away {s['facing away']['err12']:.2f}, point {s['point']['err12']:.2f},"
                  f" squat {s['squat']['err12']:.2f}", {k: round(v, 3) for k, v in r.items() if k != "summary"}, flush=True)
            json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
