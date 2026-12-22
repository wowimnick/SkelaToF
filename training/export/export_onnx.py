r"""Export the frame model (OneStageDepth, inference path incl. the heatmap + sensor-depth fusion) to ONNX.

One graph per precision and batch size:
  deploy/frame_fp32_b{B}.onnx   everything FP32
  deploy/frame_fp16_b{B}.onnx   network weights / activations FP16; decode + sensor-depth readout + fusion stay FP32
                               (the code casts them with .float()), so only the learned part is half precision
  deploy/frame_bf16_b{B}.onnx   same with bfloat16
Inputs:  x (B, 3, 576, 640) float32 (fp16 / bf16 graphs take the same float32 input and cast inside)
Outputs: score (B, Q) person logits, abs3d (B, Q, 30, 3) camera-frame joints (m), vis (B, Q, 30), kp2d (B, Q, 30, 2)
usage: python export_onnx.py [ckpt] [batch sizes, e.g. 1,4]
"""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import os
import sys
import time

import torch
import torch.nn as nn

from model_depth import H, W, OneStageDepth

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy")


class Deploy(nn.Module):
    def __init__(self, m, dtype):
        super().__init__()
        self.m, self.dtype = m, dtype

    def forward(self, x):
        """OneStageDepth.forward (inference) with the network in self.dtype and the fusion reading the FP32 depth
        (FP16 depth would step ~3 mm at 4 m, BF16 ~14 mm)"""
        from model_depth import fuse
        m, xh = self.m, x.to(self.dtype)
        f = m.backbone.forward_features(xh)[:, m.backbone.num_prefix_tokens:]
        tok = f.transpose(1, 2).reshape(f.shape[0], -1, *m.grid)
        feat = m.kp.features(tok, xh)
        mem = m.proj(f) + m.pos.to(f.dtype)
        h = m.q.weight[None].expand(x.shape[0], -1, -1)
        for layer in m.layers:
            h = layer(h, mem)
        hn = m.norm(h)
        o = m.heads(hn, m.intr)
        o["h"] = hn
        o = fuse(o, feat, m.kp, x, [float(v) for v in m.intr.tolist()])
        return o["score"].float(), o["abs3d"].float(), o["vis"].float(), o["kp2d"].float()


def load(ckpt):
    m = OneStageDepth().eval()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
    return m


def main(ckpt, batches):
    torch.backends.mha.set_fastpath_enabled(False)  # the fused attention kernel has no ONNX form (same maths)
    os.makedirs(OUT, exist_ok=True)
    for name, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        m = load(ckpt).to("cuda").to(dt)
        m.intr.data = m.intr.data.float()
        d = Deploy(m, dt).eval()
        for B in batches:
            x = torch.rand(B, 3, H, W, device="cuda") * 0.6
            f = os.path.join(OUT, f"frame_{name}_b{B}.onnx")
            t0 = time.time()
            with torch.no_grad():
                torch.onnx.export(d, (x,), f, input_names=["x"], output_names=["score", "abs3d", "vis", "kp2d"],
                                  opset_version=18, dynamo=False, do_constant_folding=True)
            print(f"{f}: {os.path.getsize(f) / 1e6:.1f} MB, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "_archive/depth_pose_step10000_final.pt",
         [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else "1,4").split(",")])
