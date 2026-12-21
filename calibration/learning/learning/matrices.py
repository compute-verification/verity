"""Count fixed-shape PyTorch matrix products without running a training job."""

from collections import Counter
from math import prod

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

from .programs.transformer import Decoder
from .programs.updates import adapt, predictor


class Products(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shapes = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
            x, y = args[:2]
            self.shapes[x.shape[-2], x.shape[-1], y.shape[-1]] += prod(x.shape[:-2])
        return func(*args, **(kwargs or {}))


def layout(arm, width=256, depth=6, batch=64, context=256):
    with torch.device("meta"):
        model = adapt(Decoder(width, depth, context), arm)
        data = torch.zeros(batch, context + 1, dtype=torch.long)
        return capture(model, data, predictor)


def capture(model, data, readout=None):
    """One forward/backward and optional final readout on a fresh model."""
    with sdpa_kernel(SDPBackend.MATH):
        with Products() as forward:
            loss = model(data)
        with Products() as backward:
            loss.backward()
        with Products() as merge:
            if readout:
                readout(model)
    return forward.shapes, backward.shapes, merge.shapes


def macs(shapes):
    return sum(prod(shape) * count for shape, count in shapes.items())
