"""Small shared layers of the frame model."""
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _bootstrap  # noqa: E402,F401
import torch
import torch.nn as nn


def sine_pos_2d(h, w, dim):
    """Fixed 2D sine-cosine position embedding, shape (h*w, dim)."""
    assert dim % 4 == 0
    d = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(d) / d))
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    ys = ys.flatten()[:, None] * omega[None]
    xs = xs.flatten()[:, None] * omega[None]
    return torch.cat([ys.sin(), ys.cos(), xs.sin(), xs.cos()], dim=1)


class MLP(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))

    def forward(self, x):
        return self.net(x)
