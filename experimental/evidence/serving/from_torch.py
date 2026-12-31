"""Turn a traced model into a program. PyTorch's exporter traces it once, for a cache of any length.

A trace is a short list of tensor operations. Operations that only move data become wiring. The rest become named
calls made of scalar float32 gates, in the order stated here. Layers that `loops.py` finds to be copies become a loop. One
dimension may vary: the cache length, whose value is on a wire. A tensor with that dimension has room for `capacity`
entries and holds the newest first.

An operation this file does not know is refused. The arithmetic order is ours: PyTorch does not promise one.
Sums start at zero and run from the first entry, which in a cache is the newest. `fixed_order.py` is the same arithmetic
written separately in Python, and vLLM runs with it.
"""
import dataclasses, struct
import numpy as np
import torch
import loops, scheduler
from frontend import (Array, Family, Wire, array, build, fill, gate, here, join, named, pack, rotate, scan, scan_with, shape,
                      size, unpack, write)
from scheduler import advance, learn_count, times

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
    """`env` gives the wires of each value made so far. `count` is the number of cached entries, this token's included."""
    def __init__(self, capacity, zero, count, env):
        self.capacity, self.zero, self.count, self.env = capacity, zero, count, env

    def run(self, parts):
        for p in parts:
            if isinstance(p, loops.Loop):
                self.loop(p)
            elif isinstance(p, loops.Layer):
                self.layer(p)
            else:
                self.env[p] = self.node(p)

    def get(self, nodes):
        return tuple(self.one(self.env[n].at) for n in nodes)

    def bind(self, nodes, arrays):
        self.env |= {n: self.like(n, expand(pack(a))) for n, a in zip(nodes, arrays, strict=True)}

    def within(self, zero, count, nodes, arrays):
        inner = Translator(self.capacity, zero, count, {})
        inner.bind(nodes, arrays)
        return inner

    def layer(self, p):
        def body(zero, count, *reads):
            inner = self.within(zero, count, p.reads, reads)
            inner.run(p.nodes)
            return inner.get(p.outs)
        self.bind(p.outs, named("layer")(body)(self.zero, self.count, *self.get(p.reads)))

    def loop(self, p):
        """The body is the first copy. Weights and caches come as items."""
        first, last = p.copies[0], p.copies[-1]

        def body(shared, state, item):
            zero, count, *rest = shared
            inner = self.within(zero, count, [*p.shared, *(n for n, _ in p.carried), *p.items[0]], [*rest, *state, *item])
            inner.run(p.body)
            return inner.get(first[i] for _, i in p.carried), inner.get(first[i] for i in p.made)
        items = [self.get(copy) for copy in p.items]
        items = Array(len(items), shape(items[0]), join([pack(i) for i in items]))
        state, made = scan_with(body, (self.zero, self.count, *self.get(p.shared)), self.get(n for n, _ in p.carried), items)
        for k, copy in enumerate(p.copies):
            self.bind([copy[i] for i in p.made], made[k])
        self.bind([last[i] for _, i in p.carried], state)

    # Values.
    def static(self, x):
        """A shape entry or argument with the cache length replaced by its capacity."""
        if isinstance(x, torch.fx.Node):
            return self.env[x] if loops.tensors(x) else self.capacity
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
            case "index_select.default" | "embedding.default":  # one row, whose number is on a wire
                table, *axis, row = a[:3] if op == "index_select.default" else a[:2]
                assert axis in ([], [0]) and table.cache is None and row.at.size == 1
                size = len(table.at)
                return self.like(m, expand(advance(self.rows(table.at), self.wires(row.at), (size - 1).bit_length())[0].wires))
            case "cat.default":
                return self.join(m, a[0], a[1])
        raise NotImplementedError(f"no translation for {op}")


class Trace:
    """One exported graph: its parts, the tensors it holds, the values it is given and those it returns."""
    def __init__(self, exported):
        named, self.given, self.held = {n.name: n for n in exported.graph.nodes}, [], {}
        for s in exported.graph_signature.input_specs:
            if s.target is None:
                self.given.append(named[s.arg.name])
            else:
                self.held[named[s.arg.name]] = (exported.state_dict if s.target in exported.state_dict else exported.constants)[s.target]
        self.made = [n for n in torch.utils._pytree.tree_leaves(exported.graph.output_node().args)]
        self.parts = list(loops.parts(exported.graph))

    def order(self, nodes):
        """These inputs as the program first reads them, so a loop finds each copy's beside the last one's."""
        read = {}
        for p in self.parts:
            if isinstance(p, loops.Loop):
                read |= dict.fromkeys([*p.shared, *(n for n, _ in p.carried), *(n for copy in p.items for n in copy)])
            else:
                read |= dict.fromkeys(p.reads if isinstance(p, loops.Layer) else p.all_input_nodes)
        return [n for n in read if n in nodes]


class Model:
    """What the scheduler asks of a model, from its two traces: a token to a hidden state, and a hidden state to scores.
    Weights, tables and other constants are inputs of the program, in one array."""
    def __init__(self, capacity, forward, scores):
        self.capacity, self.body, self.head = capacity, Trace(forward), Trace(scores)
        self.hidden, self.at, numbers, place, total = array(self.size(self.body.made[0])), {}, [], {}, 0
        for t in (self.body, self.head):
            for n in t.order(t.held):
                held = t.held[n]
                if id(held) not in place:  # a table used twice is held once
                    place[id(held)] = total
                    numbers.append(bits(held))
                    total += len(numbers[-1])
                self.at[n] = place[id(held)]
        self.numbers, self.weights = np.concatenate(numbers), array(total)
        self.after = dict(zip(self.body.given[2:], self.body.made[1:], strict=True))
        self.caches = self.body.order(self.after)
        self.cache = array(sum(map(self.size, self.caches)))

    def in_order(self, caches):
        """The model's caches, layer by layer, in the order of `cache`."""
        return [caches[self.body.given.index(n) - 2] for n in self.caches]

    def size(self, node):
        return int(np.prod([self.capacity if isinstance(s, torch.SymInt) else s for s in node.meta["val"].shape]))

    def translator(self, trace, w, count, given):
        t = Translator(self.capacity, const(0.0), count, {})
        t.bind(given, given.values())
        held = [n for n in trace.held if n in self.at]
        t.bind(held, [w[self.at[n]:self.at[n] + self.size(n)] for n in held])
        t.run(trace.parts)
        return t

    def forward(self, w, token, position, count, cache):
        given, at = dict(zip(self.body.given, (token, position))), 0
        for n in self.caches:
            given[n], at = cache[at:at + self.size(n)], at + self.size(n)
        t = self.translator(self.body, w, count, given)
        return t.get(self.body.made[:1])[0], Array(at, 1, join([pack(a) for a in t.get(self.after[n] for n in self.caches)]))

    def scores(self, w, x):
        return self.translator(self.head, w, None, {self.head.given[0]: x}).get(self.head.made)[0]

    def sample(self, w, x, zero, one):
        """The first token with the largest score. Its bits are then learned, so later steps can depend on them."""
        scores = named("scores")(self.scores)(w, x)

        def better(s, score):
            best, token, here, one = s
            wins, here = gate("flt", best, score), gate("add", here, one)
            return (gate("select", wins, score, best), gate("select", wins, here, token), here, one), ()
        (_, token, _, _), _ = scan(better, (scores[0], zero, zero, one), scores[1:])
        return learn_count(token, (len(scores) - 1).bit_length(), zero)


def bits(t):
    """A tensor's numbers as wires hold them: the bits of a float32, or a count."""
    a = np.ascontiguousarray(t.detach().numpy())
    if a.dtype == np.float32:
        return a.ravel().view(np.uint32)
    assert a.dtype == np.int64 and (a >= 0).all() and (a < 2 ** 32).all(), f"a constant of type {a.dtype}"
    return a.ravel().astype(np.uint32)


def serving(c, model):
    """The scheduler and the model as one program file. Inputs and outputs are flat: the weights, then the scheduler's inputs."""
    parts = shape((model.weights, *scheduler.inputs(c)))

    def main(flat):
        w, asked, arrived = unpack(parts, flat.wires)
        rings = scheduler.program(c, model)(asked, arrived, w)
        return Array(size(shape(rings)), 1, rings.wires)
    return write(FAMILY, build(FAMILY, main, array(size(parts))))


def one_token(model):
    """A program file for one token. It takes the weights, the cache, the token and its position, and gives the hidden
    state and the cache afterwards."""
    parts = shape((model.weights, model.cache, 1, 1))

    def main(flat):
        w, cache, token, position = unpack(parts, flat.wires)
        x, cache = model.forward(w, token, position, gate("add", position, gate("const", param=1)), cache)
        return Array(len(x) + len(cache), 1, join([x.wires, cache.wires]))
    return write(FAMILY, build(FAMILY, main, array(size(parts))))
