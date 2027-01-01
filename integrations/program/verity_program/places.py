"""Which wire holds each entry of a tensor, without listing the wires.

NumPy keeps track of the shape. It is given an array whose memory does not exist, where an entry's address is its place in a
list of wires. So a view of a weight costs the same at any size. Nothing may read the array. The list itself is kept as
runs (start, count, stride), as `frontend.py` has them.
"""
import bisect, itertools
import numpy as np
from .frontend import merge, total

MEMORY = np.zeros(1, np.int8)  # one byte an entry, so strides count entries


class Places:
    def __init__(self, runs, view=None):
        if view is None:
            view = np.lib.stride_tricks.as_strided(MEMORY, (total(runs),), (1,), writeable=False)
        self.list, self.view = tuple(runs), view
        self.shape, self.ndim, self.size = view.shape, view.ndim, view.size

    def seen(self, view):
        return Places(self.list, view)

    def reshape(self, *sizes):
        sizes = sizes[0] if isinstance(sizes[0], (list, tuple)) else sizes
        try:
            return self.seen(np.reshape(self.view, sizes, copy=False))
        except ValueError:  # not a view of the same list, so make the list it is a view of
            assert self.ndim != 1, f"{self.shape} as {sizes}"
            return Places(self.runs()).reshape(sizes)

    def transpose(self, axes):
        return self.seen(self.view.transpose(axes))

    def move(self, axis, to):
        return self.seen(np.moveaxis(self.view, axis, to))

    def broadcast(self, sizes):
        return self.seen(np.broadcast_to(self.view, sizes))

    def __getitem__(self, key):
        """Slices and whole numbers. A number is a slice whose axis is dropped, because NumPy would read a lone entry."""
        key = key if isinstance(key, tuple) else (key,)
        at = {axis: range(self.shape[axis])[k] for axis, k in enumerate(key) if isinstance(k, int)}
        view = self.view[tuple(slice(at[axis], at[axis] + 1) if axis in at else k for axis, k in enumerate(key))]
        return self.seen(np.squeeze(view, tuple(at)))

    def along(self, axis, *cut):
        """x[start:stop:step] on one axis."""
        return self[(slice(None),) * (axis % self.ndim) + (slice(*cut),)]

    def runs(self):
        """The wires in order, the last axis first to vary."""
        if not self.size:
            return ()
        axes = []
        for n, d in zip(self.view.shape, self.view.strides):
            if n > 1:
                if axes and axes[-1][1] == n * d:
                    axes[-1] = axes[-1][0] * n, d
                else:
                    axes.append((n, d))
        n, d = axes.pop() if axes else (1, 1)
        first = self.view.__array_interface__["data"][0] - MEMORY.__array_interface__["data"][0]
        starts = [0, *itertools.accumulate(m for _, m, _ in self.list)]
        return merge(r for at in itertools.product(*([i * d for i in range(n)] for n, d in axes))
                     for r in self.pick(starts, first + sum(at), n, d))

    def pick(self, starts, at, n, d):
        """The wires at n regular places in the list."""
        assert d >= 0
        while n:
            k = bisect.bisect_right(starts, at) - 1
            a, m, e = self.list[k]
            here = min(n, (starts[k + 1] - 1 - at) // d + 1) if d else n
            yield a + (at - starts[k]) * e, here, d * e if here > 1 else 1
            at, n = at + here * d, n - here

    def wire(self):
        (wire, _, _), = self.runs()
        assert self.size == 1
        return wire


def concat(parts, axis=0):
    axis %= parts[0].ndim
    sizes = list(parts[0].shape)
    sizes[axis] = sum(p.shape[axis] for p in parts)
    return Places(merge(r for at in np.ndindex(*sizes[:axis]) for p in parts for r in p[at].runs())).reshape(sizes)


def together(*parts):
    """Broadcast to one shape."""
    sizes = np.broadcast_shapes(*(p.shape for p in parts))
    return [p.broadcast(sizes) for p in parts]
