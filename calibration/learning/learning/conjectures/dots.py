"""Matrix geometry of fixed-shape continuation methods, independent of training values.

Inspect explicit mm/bmm calls on meta tensors. Charge literal FP32 dot inputs
and replay a reference FMA chain. This bounds marking in that subpopulation
only. It cannot certify a GPU circuit or price an unsupported operator.
"""

from collections import Counter
from math import prod

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

from .. import require
from ..experiments.continuation import Decoder, adapt, predictor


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
    with torch.device("meta"), sdpa_kernel(SDPBackend.MATH):
        model = adapt(Decoder(width, depth, context), arm)
        data = torch.zeros(batch, context + 1, dtype=torch.long)
        with Products() as forward:
            loss = model(data)
        with Products() as backward:
            loss.backward()
        with Products() as merge:
            predictor(model)
    return forward.shapes, backward.shapes, merge.shapes


def macs(shapes):
    return sum(prod(shape) * count for shape, count in shapes.items())


def cuts(shape, c, fma, qw, qa):
    """Cover every dot by row or column cuts, including short final tiles.

    Rates are 1/q bits per Boolean gate. An oversized dot can always be
    left uncovered. Each piece uses one literal vector plus one per dot.
    """
    m, d, n = shape
    require(min(m, d, n, c, fma, qw, qa) > 0, "positive dimensions and prices required")
    width = c // (d * fma)
    if not width:
        return m * d * n * fma

    def cap(k, q):
        return min(k * d * fma, 32 * d * (1 + k) * q)

    def split(size, q):
        copies, tail = divmod(size, width)
        return copies * cap(width, q) + (cap(tail, q) if tail else 0)

    return min(m * split(n, qw), n * split(m, qa))
