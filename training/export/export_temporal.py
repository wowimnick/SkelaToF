r"""Temporal network -> ONNX -> TensorRT (FP32 / FP16), batch 4 (up to 4 tracked people per frame), and a speed /
accuracy comparison with PyTorch. Accuracy: max difference of the cleaned joints vs PyTorch FP32 on real windows.
-> deploy/temporal_{fp32,fp16}_b4.onnx/.engine, deploy/temporal_bench.json
usage: python export_temporal.py
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import json
import os
import statistics

import numpy as np
import torch

import build_trt
import temporal_net as T

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy")
B = 4


class Wrap(torch.nn.Module):
    """TemporalNet.forward written out with plain ops (same weights, same maths: pre-norm encoder layers, causal
    attention, GELU), so the exported graph has a single precision throughout (PyTorch's encoder layer inserts FP32
    casts that TensorRT's strict typing rejects)."""

    def __init__(self, net, dt):
        super().__init__()
        self.net, self.dt = net, dt

    def forward(self, x, filled):
        import torch.nn.functional as F
        n = self.net
        x, filled = x.to(self.dt), filled.to(self.dt)
        B_, T_, _ = x.shape
        h = n.inp(x) + n.pos[-T_:]
        mask = n.mask[:T_, :T_].to(self.dt)
        for L in n.enc.layers:
            a = L.norm1(h)
            H_ = L.self_attn.num_heads
            dh = a.shape[-1] // H_
            qkv = F.linear(a, L.self_attn.in_proj_weight, L.self_attn.in_proj_bias)
            q, k, v = qkv.view(B_, T_, 3, H_, dh).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) * (dh ** -0.5) + mask
            att = att.softmax(-1)
            y = (att @ v).transpose(1, 2).reshape(B_, T_, H_ * dh)
            h = h + L.self_attn.out_proj(y)
            h = h + L.linear2(F.gelu(L.linear1(L.norm2(h))))
        h = n.norm(h)
        o = filled + n.joints(h).view(B_, T_, T.NJ, 3)
        return o.float(), n.contact(h).float()


def real_inputs(n):
    """n real windows (frame-model outputs on held-out takes, temporal_watch cache) -> x, filled"""
    import temporal_watch as W
    C = torch.load(W.CACHE, weights_only=False)
    xs, fs = [], []
    for tk in C["takes"]:
        P, V, pres, cam = tk["P"], tk["V"], tk["pres"], tk["cam"]
        for t in range(T.WIN, len(P), 7):
            x, f, _ = T.make_input(P[None, t - T.WIN:t], V[None, t - T.WIN:t], pres[None, t - T.WIN:t], cam[None],
                                   np.ones((1, T.WIN), np.float32))
            xs.append(x[0]), fs.append(f[0])
    k = (min(n, len(xs)) // B) * B
    return torch.as_tensor(np.stack(xs[:k])).view(-1, B, T.WIN, T.TemporalNet.IN), torch.as_tensor(np.stack(fs[:k])).view(-1, B, T.WIN, T.NJ, 3)


def lat(fn, args, runs=500):
    for _ in range(50):
        fn(*args)
    torch.cuda.synchronize()
    st, en = [torch.cuda.Event(enable_timing=True) for _ in range(runs)], [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
    for i in range(runs):
        st[i].record()
        fn(*args)
        en[i].record()
    torch.cuda.synchronize()
    v = sorted(s.elapsed_time(e) for s, e in zip(st, en))
    return dict(mean=statistics.mean(v), p50=v[len(v) // 2], p99=v[int(0.99 * len(v)) - 1])


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    net = T.TemporalNet().eval()
    net.load_state_dict(torch.load("temporal_net.pt", map_location="cpu")["model"])
    x = torch.zeros(B, T.WIN, T.TemporalNet.IN, device="cuda")
    f = torch.zeros(B, T.WIN, T.NJ, 3, device="cuda")
    res = {}
    with torch.no_grad():  # the written-out forward must match TemporalNet exactly
        X0, F0 = real_inputs(8)
        net.cuda().float()
        ref0 = net(X0[0].cuda(), F0[0].cuda())[0]
        w0 = Wrap(net, torch.float32)(X0[0].cuda(), F0[0].cuda())[0]
        print("written-out forward vs TemporalNet: max diff", float((ref0 - w0).abs().max()), "m", flush=True)
    for name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        w = Wrap(net.to("cuda").to(dt), dt).eval()
        p = os.path.join(D, f"temporal_{name}_b{B}.onnx")
        with torch.no_grad():
            torch.onnx.export(w, (x, f), p, input_names=["x", "filled"], output_names=["joints", "contact"],
                              opset_version=18, dynamo=False)
        res[name] = build_trt.build(p, p.replace(".onnx", ".engine"), tf32=False)
        print(name, res[name], flush=True)
    import bench_infer as BI
    X, F = real_inputs(4000)
    net32 = T.TemporalNet().eval().cuda()
    net32.load_state_dict(torch.load("temporal_net.pt", map_location="cpu")["model"])
    torch.backends.mha.set_fastpath_enabled(True)
    with torch.no_grad():
        ref = torch.cat([net32(X[i].cuda(), F[i].cuda())[0][:, -1].cpu() for i in range(len(X))])
        res["torch_fp32"] = lat(lambda a, b: net32(a, b), (X[0].cuda(), F[0].cuda()))
        with torch.autocast("cuda", dtype=torch.float16):
            res["torch_amp16"] = lat(lambda a, b: net32(a, b), (X[0].cuda(), F[0].cuda()))
    for name in ("fp32", "fp16"):
        be = BI.TRTBackend.__new__(BI.TRTBackend)
        import tensorrt as trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        eng = rt.deserialize_cuda_engine(open(os.path.join(D, f"temporal_{name}_b{B}.engine"), "rb").read())
        ctx = eng.create_execution_context()
        bufs = {}
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            bufs[n] = torch.zeros(tuple(eng.get_tensor_shape(n)), dtype=torch.float32, device="cuda")
            ctx.set_tensor_address(n, bufs[n].data_ptr())
        s = torch.cuda.Stream()

        def run(a, b):
            bufs["x"].copy_(a)
            bufs["filled"].copy_(b)
            s.wait_stream(torch.cuda.current_stream())
            ctx.execute_async_v3(s.cuda_stream)
            torch.cuda.current_stream().wait_stream(s)
            return bufs["joints"]
        out = torch.cat([run(X[i].cuda(), F[i].cuda())[:, -1].clone().cpu() for i in range(len(X))])
        d = (out - ref).norm(dim=-1) * 1000
        res[f"trt_{name}"] = dict(**lat(run, (X[0].cuda(), F[0].cuda())), dev_mean_mm=float(d.mean()),
                                  dev_p99_mm=float(d.flatten().quantile(0.99)), dev_max_mm=float(d.max()), windows=len(ref))
        print(name, res[f"trt_{name}"], flush=True)
    json.dump(res, open(os.path.join(D, "temporal_bench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
