"""Views of wires at any size. A value is a view of one contiguous run of wires.

A regular view, such as a transpose, is one slice of wiring. Any other is made by loops that have no gates in them.
"""
from math import prod

import numpy as np

from . import frontend
from .frontend import Array, Wire, array, cut, here, join, merge, scan_with, total
from .places import MEMORY, Places

LISTED = 64  # a view of at most this many pieces is written as a list


def whole(wires, shape=None):
    p = Places(wires.runs)
    return p if shape is None else p.reshape(shape)


def copy(wires):
    """The same wires in a contiguous run. It has no gates."""
    if len(wires.runs) == 1 and len(wires.runs[0]) == 3 and (wires.runs[0][2] == 1 or wires.runs[0][1] == 1):
        return wires
    n = total(wires.runs)
    d, out = frontend.MODULE.define(lambda x: x, array(n))
    return here().bind(d, (wires,), out).wires


def slices(first, axes):
    """A regular view: at most two axes, as (length, stride), outer first."""
    (k, e), (n, d) = ((1, 0), (1, 1), *axes)[-2:]
    return ((first, n, d),) if k == 1 else ((first, n, d, k, e),)


def wires(p):
    """The entries in order, as wires. A view that is not regular is made by loops with no gates in them."""
    (base, room, _), = p.list
    first = p.view.__array_interface__["data"][0] - MEMORY.__array_interface__["data"][0]
    axes = []
    for n, d in zip(p.view.shape, p.view.strides):
        if n > 1:
            if axes and axes[-1][1] == n * d:
                axes[-1] = axes[-1][0] * n, d
            else:
                axes.append((n, d))
    return regular(base + first, room - first, axes)


def regular(first, room, axes):
    outer = axes[:-2]
    if prod(n for n, _ in outer) <= LISTED:
        return Wire(here(), merge(r for at in np.ndindex(*(n for n, _ in outer)) for r in slices(
            first + sum(i * d for i, (_, d) in zip(at, outer)), axes[-2:])))
    memory = sorted((a for a in axes if a[1]), key=lambda a: -a[1])
    used = prod(n for n, _ in memory)
    if any(d != prod(n for n, _ in memory[i + 1:]) for i, (_, d) in enumerate(memory)):  # it skips entries: drop them
        kept = []
        for n, d in memory:
            if kept and kept[-1][1] == n * d:
                kept[-1] = kept[-1][0] * n, d
            else:
                kept.append((n, d))
        assert len(kept) <= 2, "a sparse view of a sparse view"
        first = copy(Wire(here(), slices(first, kept))).runs[0][0]
        at = {a: prod(n for n, _ in memory[i + 1:]) for i, a in enumerate(memory)}
        axes = [(n, at[n, d] if d else 0) for n, d in axes]
    (n, d), *rest = axes
    if d and used > n * d:  # bring this axis to the front, so each of its entries is one block
        before = used // (n * d)
        first = copy(Wire(here(), slices(first, [(n * d, 1), (before, n * d)]))).runs[0][0]
        rest = [(m, e // (n * d) if e >= n * d else e * before) for m, e in rest]
    given, block = Wire(here(), ((first, used, 1),)), used // n if d else used

    def one(shared, _, item):
        x = item if d else shared
        return (), Array(prod(m for m, _ in rest), 1, regular(x.wires.runs[0][0], block, rest))
    nothing = Wire(here(), ())
    if d:
        return scan_with(one, (), (), Array(n, array(block), given))[1].wires
    return scan_with(one, Array(block, 1, given), (), Array(n, ("record", tuple, ()), nothing))[1].wires


def solid(p):
    """The value in a contiguous run of its own order."""
    return whole(copy(wires(p)), p.shape)


def reshape(p, shape):
    try:
        return p.seen(np.reshape(p.view, shape, copy=False))
    except ValueError:
        return solid(p).reshape(shape)


def array_of(p):
    return Array(p.size, 1, wires(p))


def beside(parts, n):
    """Items made of one block from each part: n items of the parts' widths in turn."""
    widths = [total(p.runs) // n for p in parts]
    if n * len(parts) <= LISTED:
        return Array(n, array(sum(widths)), join([Wire(p.scope, cut(p.runs, i * w, (i + 1) * w))
                                                   for i in range(n) for p, w in zip(parts, widths)]))
    # Pairing is a transpose of the parts one after another.
    if len(set(widths)) == 1 and widths[0] == 1:
        x = whole(copy(join(parts)), (len(parts), n))
    else:
        x = whole(copy(join([wires(whole(copy(p), (n, w)).transpose((1, 0))) for p, w in zip(parts, widths)])),
                  (sum(widths), n))
    return Array(n, array(sum(widths)), wires(x.transpose((1, 0))))


def flip(p):
    if p.shape[0] > 65536:
        raise NotImplementedError("too many reverse scan segments")
    p = solid(p)
    return whole(copy(join([wires(p[i]) for i in reversed(range(p.shape[0]))])), p.shape)


def align(p, shape):
    return p.seen(np.broadcast_to(p.view, shape))
