"""Export the depth model to ONNX and build a TensorRT engine; check the engine against PyTorch and time it.

    python export_trt.py onnx  [checkpoint]   -> depth_model.onnx (CPU export, fixed 1x3x576x640 input)
    python export_trt.py build                 -> depth_model_fp16.engine (TensorRT FP16, for THIS GPU)
    python export_trt.py bench [clip]          -> engine vs PyTorch outputs on real frames + speed (GPU must be idle)

Outputs kept (what the runtime and tracker use): score (1, Q), abs3d (1, Q, 30, 3), vis (1, Q, 30), w_sensor (1, Q, 30).
A TensorRT engine is specific to the GPU model and TensorRT version: build it again on the RTX 3050.
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.path.join(HERE, "depth_model_fp16.onnx")  # half-precision weights + input (TensorRT 11 takes precision from the model)
ENGINE = os.path.join(HERE, "depth_model_fp16.engine")
CKPT = os.path.join(HERE, "_archive", "depth_step12000.pt")  # fixed checkpoint (depth_last.pt changes while training)
OUT = ("score", "abs3d", "vis", "w_sensor")


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(x)
        return tuple(o[k] for k in OUT)


def export(ck):
    import viewer_export as ve
    from model_depth import H, W
    m, step = ve.load(ck)
    m = m.cuda().half().eval()
    x = torch.rand(1, 3, H, W, device="cuda", dtype=torch.half)
    torch.backends.mha.set_fastpath_enabled(False)  # fused attention has no ONNX export
    with torch.no_grad():
        torch.onnx.export(Wrap(m), (x,), ONNX, input_names=["x"], output_names=list(OUT), opset_version=18,
                          dynamo=False, do_constant_folding=True)
    import onnx
    onnx.checker.check_model(ONNX)
    print(f"step {step} -> {ONNX} ({os.path.getsize(ONNX) / 1e6:.0f} MB)")


def build():
    import tensorrt as trt
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED") else 0
    net = b.create_network(flags)
    p = trt.OnnxParser(net, log)
    if not p.parse_from_file(ONNX):
        for i in range(p.num_errors):
            print(p.get_error(i))
        raise SystemExit("ONNX parse failed")
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    t = time.time()
    eng = b.build_serialized_network(net, cfg)
    if eng is None:
        raise SystemExit("build failed")
    open(ENGINE, "wb").write(eng)
    print(f"engine built in {time.time() - t:.0f} s -> {ENGINE} ({os.path.getsize(ENGINE) / 1e6:.0f} MB)")


class TRTModel:
    """Run the engine on torch CUDA tensors (no extra copies): x (1, 3, H, W) float32 -> dict of outputs."""

    def __init__(self, path=ENGINE):
        import tensorrt as trt
        self.trt = trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = rt.deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.eng.create_execution_context()
        self.names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.out = {}
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.bool: torch.bool}
        for n in self.names:
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT:
                self.out[n] = torch.empty(tuple(self.eng.get_tensor_shape(n)), dtype=dt[self.eng.get_tensor_dtype(n)],
                                          device="cuda")
                self.ctx.set_tensor_address(n, self.out[n].data_ptr())
        self.in_dtype = dt[self.eng.get_tensor_dtype("x")]
        self.stream = torch.cuda.Stream()

    def __call__(self, x):
        x = x.contiguous().to(self.in_dtype)
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.out


def bench(clip):
    import viewer_export as ve
    from real_io import model_input
    from temporal import Tracker
    d = np.load(os.path.join(HERE, "..", "real_data", "cmu_mocap", "videos", clip + "_raw.npz"), allow_pickle=True)
    D = d["depth"].astype(np.float32) / 1000
    IR = d["ir"].astype(np.float32)
    bg = np.nan_to_num(np.median(np.where(D > 0, D, np.nan), 0)).astype(np.float32)
    T = len(D)
    X = model_input(D, IR, bg)  # (T, 3, H, W) on CPU
    eng = TRTModel()
    m, step = ve.load(CKPT)
    m = m.cuda().half().eval()
    # 1) agreement with PyTorch on every frame: 3D joints of confident people
    diffs, sdiff = [], []
    for t in range(T):
        x = X[t:t + 1].cuda()
        a = eng(x)
        b = m(x.half())
        sdiff.append(float((a["score"].float().sigmoid() - b["score"].float().sigmoid()).abs().max()))
        keep = b["score"][0].float().sigmoid() > 0.5
        if keep.any():
            diffs.append(float((a["abs3d"][0][keep].float() - b["abs3d"][0][keep].float()).norm(dim=-1).mean() * 1000))
    print(f"TensorRT FP16 vs PyTorch FP16 over {T} frames: 3D joints differ by {np.mean(diffs):.2f} mm on average "
          f"(max {np.max(diffs):.2f} mm), people scores by at most {np.max(sdiff):.3f}")
    # 2) speed: network only, and end to end with the input prepared on the GPU
    x = X[:1].cuda()
    for _ in range(30):
        eng(x)
    torch.cuda.synchronize()
    N = 300
    t0 = time.perf_counter()
    for _ in range(N):
        eng(x)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"TensorRT FP16, network only:                {N / dt:6.1f} fps ({dt / N * 1000:5.2f} ms/frame)")
    Dg, IRg, bgg = torch.from_numpy(D).cuda(), torch.from_numpy(IR).cuda(), torch.from_numpy(bg).cuda()
    from model_depth import ZMAX_IN, ir_input
    tr = Tracker(30)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(N):
        k = i % T
        dk = Dg[k]
        fg = torch.where((dk > 0) & (bgg > 0), (bgg - dk).clamp(0, 2) / 2, torch.zeros_like(dk))
        xk = torch.stack([dk / ZMAX_IN, fg, ir_input(IRg[k:k + 1], (dk > 0)[None])[0]])[None]
        o = eng(xk)
        sc = o["score"][0].float().sigmoid()
        keep = torch.nonzero(sc > 0.5).flatten()
        a3 = o["abs3d"][0][keep].float().cpu().numpy()
        ws = o["w_sensor"][0][keep].float().cpu().numpy()
        tr.step(list(zip(a3, ws)))
    dt = time.perf_counter() - t0
    print(f"TensorRT FP16, end to end (GPU input):      {N / dt:6.1f} fps ({dt / N * 1000:5.2f} ms/frame)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    cmd = sys.argv[1]
    if cmd == "onnx":
        export(sys.argv[2] if len(sys.argv) > 2 else CKPT)
    elif cmd == "build":
        build()
    else:
        bench(sys.argv[2] if len(sys.argv) > 2 else "pickup_duck_trio")
