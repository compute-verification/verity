"""Alternative subcircuits for the same byte decoder."""

import torch
from torch import nn
from torch.nn import functional as F


def gelu(width):
    return nn.Sequential(
        nn.Linear(width, 4 * width, bias=False),
        nn.GELU(),
        nn.Linear(4 * width, width, bias=False),
    )


class SwiGLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 6 * width, bias=False)
        self.down = nn.Linear(3 * width, width, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class Experts(nn.Module):
    """Top-one routing. Gather one pair of weight matrices per token."""

    def __init__(self, width, experts=4):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.up = nn.Parameter(torch.randn(experts, width, 4 * width) / width**0.5)
        self.down = nn.Parameter(
            torch.randn(experts, 4 * width, width) / (4 * width) ** 0.5
        )

    def forward(self, x):
        tokens = x.flatten(0, 1)
        score, idx = self.router(tokens).softmax(-1).max(-1)
        hidden = torch.bmm(tokens[:, None, :], self.up[idx])
        out = torch.bmm(F.gelu(hidden), self.down[idx])
        return (out[:, 0] * score[:, None]).reshape_as(x)


class Recurrent(nn.Module):
    """One causal GRU layer with a residual connection."""

    def __init__(self, width):
        super().__init__()
        self.cell = nn.GRUCell(width, width)

    def forward(self, x):
        h = torch.zeros_like(x[:, 0])
        states = []
        for token in x.unbind(1):
            h = self.cell(token, h)
            states.append(h)
        return x + torch.stack(states, 1)


def rotary(x):
    """Rotate paired coordinates using their position in the current sequence."""
    d = x.size(-1)
    t = torch.arange(x.size(-2), device=x.device)
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device) / d)
    angles = t[:, None] * freq
    a, b = x.chunk(2, -1)
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)
