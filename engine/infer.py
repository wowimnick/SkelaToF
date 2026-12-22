"""TensorRT runners for the frame model and the temporal net. Engines are deserialised from memory (decrypted bytes);
inputs / outputs live in torch CUDA buffers; the frame model is replayed as a captured CUDA graph."""
import math
import numpy as np
import tensorrt as trt
import torch

_T = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.BOOL: torch.bool,
      trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64}
_LOG = trt.Logger(trt.Logger.ERROR)


def gpu_tag():
    """identifies what a TensorRT engine is valid for: GPU model + compute capability + TensorRT version"""
    p = torch.cuda.get_device_properties(0)
    return f"{p.name}|sm{p.major}{p.minor}|trt{trt.__version__}"


def build_engine(onnx_bytes, level=3):
    """build a TensorRT engine for this GPU from an ONNX graph held in memory (strongly typed: the graph's FP16 types
    are kept) -> serialized engine bytes. Takes one to a few minutes."""
    b = trt.Builder(_LOG)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, _LOG)
    if not p.parse(onnx_bytes):
        raise RuntimeError("model graph could not be parsed: " + "; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
    c = b.create_builder_config()
    c.builder_optimization_level = level
    free, _ = torch.cuda.mem_get_info()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(min(2 << 30, free * 0.5)))
    ser = b.build_serialized_network(net, c)
    if ser is None:
        raise RuntimeError("TensorRT could not build the model for this GPU")
    return bytes(memoryview(ser))


class TRTModule:
    def __init__(self, engine_bytes, graph=False):
        self.rt = trt.Runtime(_LOG)
        self.eng = self.rt.deserialize_cuda_engine(engine_bytes)
        if self.eng is None:
            raise RuntimeError("TensorRT could not load the model (built for a different GPU or TensorRT version?)")
        self.ctx = self.eng.create_execution_context()
        self.inputs, self.outputs = {}, {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            t = torch.zeros(tuple(self.eng.get_tensor_shape(n)), dtype=_T[self.eng.get_tensor_dtype(n)], device="cuda")
            self.ctx.set_tensor_address(n, t.data_ptr())
            (self.inputs if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT else self.outputs)[n] = t
        self.stream = torch.cuda.Stream()
        self.graph = None
        if graph:
            for _ in range(3):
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

    def run(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self._run()


IR_LOG = math.log1p(30000)
IR_REF = 190.0  # must match training/model_depth.py (training)


def ir_input(ir_counts, depth_mm):
    """model input channel 2, exactly as in training (model_depth.ir_input): the frame is scaled so the median IR of
    pixels with valid depth (0.5-6 m) is IR_REF, then log-compressed to 0..1. ir_counts (H, W) float, depth_mm (H, W)"""
    # exact median of the valid pixels (as in training), computed without boolean indexing so nothing waits for the GPU
    m = (depth_mm >= 500) & (depth_mm <= 6000) & (ir_counts > 0)
    med = torch.nanmedian(torch.where(m, ir_counts, torch.full_like(ir_counts, float("nan"))))
    ref = torch.where(m.sum() > 100, med, torch.full_like(med, IR_REF))
    scale = (IR_REF / ref.clamp(min=1.0)).clamp(0.05, 50)
    return (torch.log1p(ir_counts * scale) / IR_LOG).clamp(0, 1)


class FrameModel:
    """depth on the model grid (H, W) uint16 mm CUDA tensor -> list of (P (30, 3) virtual camera metres, vis (30,), score)"""

    def __init__(self, engine_bytes, zmax=6.0):
        self.m = TRTModule(engine_bytes, graph=True)
        self.x = self.m.inputs[next(iter(self.m.inputs))]
        self.zscale = 1.0 / (1000.0 * zmax)

    def __call__(self, d16, thr=0.5, fg=None, ir=None):
        """fg: background-difference channel (H, W) float, or None (zeros, as for frames without a background).
        ir: normalised IR channel (ir_input), or None (zeros, as for training frames with IR blanked)."""
        self.x[0, 0].copy_(d16.float() * self.zscale)
        for c, t in ((1, fg), (2, ir)):
            if self.x.shape[1] > c:
                if t is None:
                    self.x[0, c].zero_()
                else:
                    self.x[0, c].copy_(t)
        self.m.run()
        o = self.m.outputs
        # all candidates in one GPU -> CPU copy (one wait), then picked out on the CPU
        a3 = o["abs3d"][0].float()
        n = a3.shape[0]
        pack = torch.cat([torch.sigmoid(o["score"][0].float().reshape(n, -1)[:, :1]), a3.reshape(n, -1),
                          o["vis"][0].float().reshape(n, -1)], 1).cpu().numpy()
        keep = np.flatnonzero(pack[:, 0] > thr)
        nj3 = a3[0].numel()
        P = pack[keep, 1:1 + nj3].reshape(len(keep), *a3.shape[1:])
        V = pack[keep, 1 + nj3:]
        if V.size and (V.min() < 0 or V.max() > 1):
            V = 1.0 / (1.0 + np.exp(-V))
        return [(P[i], V[i], float(pack[keep[i], 0])) for i in range(len(keep))]


class TemporalModel:
    """causal window net, batch of up to B tracked people per call"""
    WIN, NJ = 48, 30

    def __init__(self, engine_bytes):
        self.m = TRTModule(engine_bytes)
        ins = list(self.m.inputs.items())
        self.xin = [t for n, t in ins if t.dim() == 3][0]  # (B, T, 125)
        self.fin = [t for n, t in ins if t.dim() == 4][0]  # (B, T, 30, 3)
        self.B = self.xin.shape[0]
        self.out = [t for t in self.m.outputs.values() if t.dim() == 4][0]

    def __call__(self, x, filled):
        """x (n, T, 125), filled (n, T, 30, 3) numpy -> (n, 30, 3) last-frame joints (anchor frame)"""
        res = []
        for s in range(0, len(x), self.B):
            k = min(self.B, len(x) - s)
            self.xin.zero_()
            self.fin.zero_()
            self.xin[:k].copy_(torch.from_numpy(x[s:s + k]))
            self.fin[:k].copy_(torch.from_numpy(filled[s:s + k]))
            self.m.run()
            res.append(self.out[:k, -1].float().cpu().numpy())
        return np.concatenate(res) if res else np.zeros((0, self.NJ, 3), np.float32)


def make_temporal_input(P, vis, present, cam):
    """one person's window: P (T, 30, 3) gravity frame (NaN where absent), vis (T, 30), present (T,), cam (3,) ->
    x (T, 125), filled (T, 30, 3), anchor (3,)  [same as temporal_net.make_input]"""
    T = len(present)
    filled = np.where(present[:, None, None], P, np.nan)
    # carry the last seen pose forward over gaps (vectorised; same as a frame-by-frame forward fill)
    last = np.maximum.accumulate(np.where(present, np.arange(T), 0))
    filled = filled[last]
    first = int(np.argmax(present))
    filled[:first] = filled[first]
    filled = np.nan_to_num(filled)
    anchor = (filled[-1, 9] + filled[-1, 10]) / 2
    anchor[1] = 0
    filled = filled - anchor
    x = np.concatenate([filled.reshape(T, -1), np.where(present[:, None], vis, 0), present[:, None].astype(np.float32),
                        np.repeat(((cam - anchor) / 5)[None], T, 0), np.full((T, 1), 1 / 3, np.float32)], -1)
    return x.astype(np.float32), filled.astype(np.float32), anchor
