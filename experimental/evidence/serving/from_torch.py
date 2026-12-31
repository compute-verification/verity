"""Turn a PyTorch layer into a program. PyTorch's exporter traces it once, for a cache of any length.

`export` gives a short list of tensor operations. Operations that only move data become wiring. The rest become named
calls made of scalar float32 gates, in the order stated here. One dimension may vary: the cache length, whose value is
on a wire. A tensor with that dimension has room for `capacity` entries and holds the newest first.

An operation this file does not know is refused. The arithmetic order is ours: PyTorch does not promise one.
Sums start at zero and run from the first entry, which in a cache is the newest. `fixed_order.py` is the same arithmetic
written separately in Python, and vLLM runs with it.
"""
import dataclasses, struct
import numpy as np
import torch
import scheduler
from frontend import Array, Family, Wire, array, build, concat, fill, gate, here, named, rotate, scan, write
from scheduler import advance, times

FLOATS = ["fconst", "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fexp", "fneg", "fmax", "flt", "select"]
TAGS = ["add", "sub", "mul", "neg", "square", "rsqrt", "sigmoid", "mean", "matmul", "softmax"]


class Scalars(Family):
    """`Arith.lean` holds the same table: the scheduler's gates at even codes, and float32 gates at odd ones."""
    def code(self, op, param):
        if op in FLOATS:
            return 2 * (FLOATS.index(op) + 16 * param) + 1
        return 2 * scheduler.FAMILY.code(op, param)


FAMILY = Scalars(1002, FLOATS, scheduler.FAMILY.tags + TAGS)


def const(x):
    return gate("fconst", param=struct.unpack("<I", struct.pack("<f", x))[0])


@dataclasses.dataclass
class Tensor:
    """Which wire holds each entry, and which axis is the cache, if any."""
    at: np.ndarray
    cache: int | None = None


def runs(at):
    """Wire numbers as (start, count, stride)."""
    out = []
    for i in map(int, at.ravel()):
        if out:
            a, n, d = out[-1]
            if i == a + n * d if n > 1 else i >= a:
                out[-1] = (a, n + 1, d if n > 1 else i - a)
                continue
        out.append((i, 1, 1))
    return tuple(out)


def expand(wires):
    return np.array([a + j * d for a, n, d in wires.runs for j in range(n)], dtype=np.int64)


# Loops over arrays. The first array is read item by item. The others turn beside it.
def zip_map(f, first, *rest):
    return scan(lambda s, x: (tuple(rotate(a, 1) for a in s), f(x, *(a[0] for a in s))), rest, first)[1]


def total(f, zero, first, *rest):
    return scan(lambda s, x: ((gate("fadd", s[0], f(x, *(a[0] for a in s[1]))), tuple(rotate(a, 1) for a in s[1])), ()),
                (zero, rest), first)[0][0]


def dot(zero, xs, ys):
    return total(lambda x, y: gate("fmul", x, y), zero, xs, ys)


def cache_fold(f, state, n, *arrays):
    """Visit the n entries in use, newest first."""
    width = len(arrays[0]).bit_length()
    return times(n, width, lambda s: (f(s[0], *(a[0] for a in s[1])), tuple(rotate(a, 1) for a in s[1])), (state, arrays))[0]


def cache_map(f, zero, n, item, *arrays):
    size = len(arrays[0])

    def step(s, *heads):
        out, *extra = s
        out[0] = f(*heads, *extra)
        return (rotate(out, 1), *extra)
    out, *_ = cache_fold(step, (fill(array(size, item), zero),), n, *arrays)
    return advance(out, n, size.bit_length(), -1)


class Translator:
    def __init__(self, graph, capacity):
        self.graph, self.capacity, self.env = graph, capacity, {}

    # Values.
    def static(self, x):
        """A shape entry or argument with the cache length replaced by its capacity."""
        if isinstance(x, torch.fx.Node):
            return self.env[x]
        if isinstance(x, (list, tuple)):
            return [self.static(i) for i in x]
        return self.capacity if isinstance(x, torch.SymInt) else x

    def wires(self, at):
        return Wire(here(), runs(at))

    def one(self, at):
        return Array(at.size, 1, self.wires(at))

    def rows(self, at):
        """The first axis as an array of bundles."""
        return Array(at.shape[0], array(at[0].size), self.wires(at))

    def like(self, node, at):
        sizes = node.meta["val"].shape
        varying = [i for i, s in enumerate(sizes) if isinstance(s, torch.SymInt)]
        assert len(varying) <= 1
        return Tensor(at.reshape([self.capacity if i in varying else int(s) for i, s in enumerate(sizes)]),
                      varying[0] if varying else None)

    def entrywise(self, node, tag, f, *tensors):
        ats = np.broadcast_arrays(*(t.at for t in tensors))
        shape = self.like(node, np.zeros(ats[0].shape, np.int64))
        if shape.cache is None:
            made = named(tag)(lambda *a: zip_map(f, *a))(*map(self.one, ats))
            return self.like(node, expand(made.wires))
        turned = [np.moveaxis(a, shape.cache, 0) for a in ats]
        item = array(turned[0][0].size)
        made = named(tag)(lambda zero, n, *a: cache_map(lambda *h: zip_map(f, *h), zero, n, item, *a))(
            self.zero, self.count, *map(self.rows, turned))
        return Tensor(np.moveaxis(expand(made.wires).reshape(turned[0].shape), 0, shape.cache), shape.cache)

    def scalar(self, x):
        return Tensor(expand(const(x)).reshape(())) if isinstance(x, (int, float)) else x

    def matmul(self, node, a, b):
        """Batches of rows times columns. The cache may be the columns or the summed axis."""
        (batch, r, k), (_, _, c) = a.at.shape, b.at.shape
        out = np.empty((batch, r, c), np.int64)
        for i in range(batch):
            for j in range(r):
                x, y = a.at[i, j], b.at[i]
                if a.cache is not None:  # sum over the cache
                    assert a.cache == 2 and b.cache == 1

                    def body(zero, n, x, y):
                        def add(acc, w, row):
                            return scan(lambda s, y: ((s[0], rotate(s[1], 1)), gate("fadd", s[1][0], gate("fmul", s[0], y))),
                                        (w[0], acc), row)[1]
                        return cache_fold(add, fill(array(c), zero), n, x, y)
                    made = named("matmul")(body)(self.zero, self.count, self.rows(x[:, None]), self.rows(y))
                elif b.cache is not None:
                    assert b.cache == 2
                    made = named("matmul")(self.columns)(self.zero, self.count, self.one(x), self.rows(y.T))
                else:
                    made = named("matmul")(lambda zero, x, y: scan(
                        lambda s, col: (s, dot(s[0], s[1], col)), (zero, x), y)[1])(self.zero, self.one(x), self.rows(y.T))
                out[i, j] = expand(made.wires)
        return self.like(node, out)

    @staticmethod
    def columns(zero, n, x, y):
        size = len(y)

        def step(s, col):
            out, zero, x = s
            out[0] = dot(zero, x, col)
            return rotate(out, 1), zero, x
        out, _, _ = cache_fold(step, (fill(array(size), zero), zero, x), n, y)
        return advance(out, n, size.bit_length(), -1)

    def softmax(self, node, t):
        assert t.cache == t.at.ndim - 1

        def body(zero, n, x):
            top = cache_fold(lambda m, x: gate("fmax", m, x), x[0], n, x)

            def step(s, x):
                out, total, top = s
                out[0] = gate("fexp", gate("fsub", x, top))
                return rotate(out, 1), gate("fadd", total, out[0]), top
            size = len(x)
            out, total, _ = cache_fold(step, (fill(array(size), zero), zero, top), n, x)
            out = advance(out, n, size.bit_length(), -1)

            def share(s, e):
                out, total = s
                out[0] = gate("fdiv", e, total)
                return rotate(out, 1), total
            out, _ = cache_fold(share, (fill(array(size), zero), total), n, out)
            return advance(out, n, size.bit_length(), -1)
        flat = t.at.reshape(-1, self.capacity)
        return self.like(node, np.stack([expand(named("softmax")(body)(self.zero, self.count, self.one(x)).wires) for x in flat]))

    def mean(self, node, t, dims, keep):
        assert dims == [-1] and keep and t.cache is None
        flat, n = t.at.reshape(-1, t.at.shape[-1]), const(float(t.at.shape[-1]))
        body = lambda zero, n, x: gate("fdiv", total(lambda x: x, zero, x), n)
        return self.like(node, np.stack([expand(named("mean")(body)(self.zero, n, self.one(x))) for x in flat]))

    def join(self, node, parts, axis):
        out = self.like(node, np.zeros([self.static(s) for s in node.meta["val"].shape], np.int64))
        if out.cache is None:
            return Tensor(np.concatenate([p.at for p in parts], axis))
        new, old = parts
        assert out.cache == axis % out.at.ndim == old.cache and new.cache is None and new.at.shape[axis] == 1
        keep = np.take(old.at, range(self.capacity - 1), axis)
        return Tensor(np.concatenate([new.at, keep], axis), out.cache)

    def node(self, m):
        a = [self.static(x) for x in m.args]
        view = lambda f: self.like(m, f(a[0].at))
        op = str(m.target).removeprefix("aten.") if not callable(m.target) or isinstance(m.target, torch._ops.OpOverload) else m.target.__name__
        fs = {"add": lambda x, y: gate("fadd", x, y), "sub": lambda x, y: gate("fsub", x, y),
              "mul": lambda x, y: gate("fmul", x, y), "neg": lambda x: gate("fneg", x),
              "square": lambda x: gate("fmul", x, x)}
        match op:
            case "_assert_tensor_metadata.default":
                return None
            case "sym_size.int" | "add":  # the cache length, before or after this token
                return self.capacity
            case "getitem":
                return a[0][a[1]]
            case "add.Tensor" | "sub.Tensor" | "mul.Tensor":
                assert not m.kwargs
                tag = op.split(".")[0]
                return self.entrywise(m, tag, fs[tag], a[0], self.scalar(a[1]))
            case "pow.Tensor_Scalar" if a[1] == 2:
                return self.entrywise(m, "square", fs["square"], a[0])
            case "neg.default":
                return self.entrywise(m, "neg", fs["neg"], a[0])
            case "rsqrt.default":
                return self.entrywise(m, "rsqrt", lambda x, one: gate("fdiv", one, gate("fsqrt", x)), a[0], self.scalar(1.0))
            case "sigmoid.default":
                return self.entrywise(m, "sigmoid", lambda x, one: gate("fdiv", one, gate("fadd", one, gate("fexp", gate("fneg", x)))),
                                      a[0], self.scalar(1.0))
            case "mean.dim":
                return self.mean(m, *a)
            case "_softmax.default":
                assert a[1] == -1
                return self.softmax(m, a[0])
            case "bmm.default":
                return self.matmul(m, *a)
            case "mm.default":
                return self.matmul(m, *(Tensor(t.at[None]) for t in a))
            case "permute.default":
                return view(lambda x: x.transpose(a[1]))
            case "view.default":
                return view(lambda x: x.reshape(a[1]))
            case "unsqueeze.default" | "clone.default" | "alias.default":
                return view(lambda x: x)
            case "expand.default":
                return view(lambda x: np.broadcast_to(x, [n if s == -1 else s for s, n in zip(a[1], x.shape)]))
            case "slice.Tensor":
                axis, start, stop = a[1:4]
                assert a[0].cache != axis
                return view(lambda x: x[(slice(None),) * axis + (slice(start, stop),)])
            case "split_with_sizes.default":
                assert a[0].cache is None
                return [Tensor(x) for x in np.split(a[0].at, np.cumsum(a[1])[:-1], a[2])]
            case "index_select.default":  # one row, whose number is on a wire
                table, axis, row = a
                assert axis == 0 and table.cache is None and row.at.size == 1
                size = len(table.at)
                return self.like(m, expand(advance(self.rows(table.at), self.wires(row.at), (size - 1).bit_length())[0].wires))
            case "cat.default":
                return self.join(m, a[0], a[1])
        raise NotImplementedError(f"no translation for {op}")

    def run(self, inputs, count):
        """The export's outputs. Inputs and outputs are wire numbers. The program counts this token as cached too."""
        self.zero, self.count, inputs = const(0.0), count, iter(inputs)
        for m in self.graph.nodes:
            if m.op == "placeholder":
                if m.users:
                    self.env[m] = self.like(m, next(inputs))
            elif m.op == "call_function":
                self.env[m] = self.node(m)
            else:
                assert m.op == "output"
                return [self.env[x].at for x in m.args[0]]


def sizes(exported, capacity):
    """How many numbers each input holds. Inputs the graph never reads are left out."""
    return [int(np.prod([capacity if isinstance(s, torch.SymInt) else s for s in m.meta["val"].shape]))
            for m in exported.graph.nodes if m.op == "placeholder" and m.users]


def translate(exported, capacity):
    """A program file. Inputs are the export's inputs in order, then the number of cached entries."""
    each = sizes(exported, capacity)

    def main(x):
        at = np.split(expand(x.wires)[:-1], np.cumsum(each)[:-1])
        run = Translator(exported.graph, capacity)
        outs = run.run(at, gate("add", x[-1], gate("const", param=1)))
        return run.one(np.concatenate([o.ravel() for o in outs]))
    defs = build(FAMILY, main, array(sum(each) + 1))
    return defs, write(FAMILY, defs), sum(each) + 1
