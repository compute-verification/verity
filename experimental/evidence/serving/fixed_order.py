"""The arithmetic of `from_torch.py`, written as ordinary float32 loops, to run an exported PyTorch layer."""
import ctypes
import numpy as np
import torch

F = np.float32
libm = ctypes.CDLL("libm.so.6")
libm.expf.restype, libm.expf.argtypes = ctypes.c_float, [ctypes.c_float]


def exp(x):
    return F(libm.expf(float(x)))


def dot(xs, ys):
    acc = F(0)
    for x, y in zip(xs, ys):
        acc = F(acc + F(x * y))
    return acc


def softmax(xs):
    top = max(xs)
    es = [exp(F(x - top)) for x in xs]
    total = F(0)
    for e in es:
        total = F(total + e)
    return [F(e / total) for e in es]


class Fixed(torch.fx.Interpreter):
    """Run the export with these loops in place of PyTorch's kernels. The cache arrives oldest first, as PyTorch has it."""

    def call_function(self, target, args, kwargs):
        name = str(target)
        n = [a.detach().numpy() if isinstance(a, torch.Tensor) else a for a in args]
        each = lambda f: torch.from_numpy(np.array([f(x) for x in n[0].ravel()], F).reshape(n[0].shape))
        if name in ("aten.mm.default", "aten.bmm.default"):
            a, b = (x if x.ndim == 3 else x[None] for x in n)
            turn = slice(None, None, -1) if self.over_cache else slice(None)
            out = [[[dot(a[i, r, turn], b[i, turn, c]) for c in range(b.shape[2])] for r in range(a.shape[1])] for i in range(len(a))]
            return torch.from_numpy(np.array(out, F).reshape(([] if n[0].ndim == 2 else [len(a)]) + [a.shape[1], b.shape[2]]))
        if name == "aten._softmax.default":
            rows = n[0].reshape(-1, n[0].shape[-1])
            return torch.from_numpy(np.array([softmax(r[::-1])[::-1] for r in rows], F).reshape(n[0].shape))
        if name == "aten.mean.dim":
            rows = n[0].reshape(-1, n[0].shape[-1])
            return torch.from_numpy(np.array([F(dot(r, np.ones_like(r)) / F(len(r))) for r in rows], F).reshape(*n[0].shape[:-1], 1))
        if name == "aten.rsqrt.default":
            return each(lambda x: F(F(1) / np.sqrt(x)))
        if name == "aten.sigmoid.default":
            return each(lambda x: F(F(1) / F(F(1) + exp(-x))))
        return super().call_function(target, args, kwargs)

    def __init__(self, exported):
        super().__init__(exported.graph_module)

    def run_node(self, node):
        # The export marks the axis that varies.
        left = node.args[0] if node.args else None
        sizes = getattr(left.meta.get("val"), "shape", ()) if isinstance(left, torch.fx.Node) else ()
        self.over_cache = bool(sizes) and isinstance(sizes[-1], torch.SymInt)
        return super().run_node(node)
