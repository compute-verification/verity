"""Turn a traced model into a program. PyTorch's exporter traces it once, for a cache of any length.

A trace is a short list of tensor operations. Operations that only move data become wiring. The rest become named
calls made of scalar float32 gates, in the order stated here. Layers that `loops.py` finds to be copies become a loop. One
dimension may vary: the cache length, whose value is on a wire. A tensor with that dimension has room for a fixed number
of entries and holds the newest first. A layer with a sliding window has its own dimension, with room for the window.

An operation this file does not know is refused. The arithmetic order is ours: PyTorch does not promise one.
Sums start at zero and run from the first entry, which in a cache is the newest. `fixed_order.py` is the same arithmetic
written separately in Python, and vLLM runs with it.
"""
import dataclasses, itertools, math
import numpy as np
import torch
from . import loops, scheduler
from verity_program import places
from verity_program.frontend import (Array, Wire, array, build, concat, cond, fill, gate, here, join, named, pack, rotate, scan, scan_with, shape,
                      size, unpack, when, write)
from verity_program.gates import number, scalars
from verity_program.places import Places
from .scheduler import advance, learn_count, times

TAGS = ["add", "sub", "mul", "div", "neg", "pow", "abs", "clamp", "where", "compare", "rsqrt", "exp", "log", "tanh", "sigmoid", "relu",
        "gelu", "mean", "sum", "max", "matmul", "softmax", "layer_norm", "topk", "gather", "scatter", "kernel"]

# Operations with a program of their own, by name: f(translator, node, *arguments).
SUPPLIED = {}

FAMILY = scalars(scheduler.FAMILY.tags + TAGS)


def const(x):
    if isinstance(x, bool):
        return scheduler.flag(x)
    return number(x)


@dataclasses.dataclass
class Tensor:
    """Which wire holds each entry, and which axis is the cache, if any, with room for how many entries."""
    at: Places
    cache: int | None = None
    room: int | None = None


def room_of(rooms, s):
    """The room for a varying size: the most entries its dimension takes."""
    (symbol,) = s.node.expr.free_symbols
    return rooms[str(symbol)]


def located(tree):
    return Places(pack(tree).runs)


# Loops over arrays. The first array is read item by item. The others turn beside it.
def zip_map(f, first, *rest):
    return scan(lambda s, x: (tuple(rotate(a, 1) for a in s), f(x, *(a[0] for a in s))), rest, first)[1]


def add(a, *more):
    for b in more:
        a = gate("fadd", a, b)
    return a


def mul(a, *more):
    for b in more:
        a = gate("fmul", a, b)
    return a


def minus(a):
    return gate("fneg", a)


def absolute(x, zero):
    return gate("select", gate("flt", x, zero), minus(x), x)


# Entry by entry. A formula's constants are listed beside it, and each is one gate however many entries there are.
def sigmoid(x, one):
    return gate("fdiv", one, add(one, gate("fexp", minus(x))))


def erf(x, zero, one, p, *cs):
    size = absolute(x, zero)
    t, acc = gate("fdiv", one, add(one, mul(p, size))), zero
    for c in cs:
        acc = mul(add(acc, c), t)
    out = gate("fsub", one, mul(acc, gate("fexp", minus(mul(size, size)))))
    return gate("select", gate("flt", x, zero), minus(out), out)


def gelu(x, half, one, scale, *cs):
    return mul(half, x, add(one, erf(mul(x, scale), *cs)))


def gelu_tanh(x, half, one, scale, cube):
    return mul(half, x, add(one, gate("ftanh", mul(scale, add(x, mul(cube, mul(x, x, x)))))))


def same(x, y, no):
    """Two numbers are equal if neither is less."""
    return gate("and", gate("eq", gate("flt", x, y), no), gate("eq", gate("flt", y, x), no))


def log1p(x, one, no):
    u = add(one, x)
    return gate("select", same(u, one, no), x, gate("fdiv", mul(gate("flog", u), x), gate("fsub", u, one)))


def expm1(x, one, no):
    u = gate("fexp", x)
    less = gate("fsub", u, one)
    full = gate("select", same(less, minus(one), no), minus(one), gate("fdiv", mul(less, x), gate("flog", u)))
    return gate("select", same(u, one, no), x, full)


FORMULAS = {
    "reciprocal.default": ("div", lambda x, one: gate("fdiv", one, x), [1.0]),
    "log1p.default": ("log", log1p, [1.0, False]),
    "expm1.default": ("exp", expm1, [1.0, False]),
    "minimum.default": ("clamp", lambda x, y: gate("select", gate("flt", y, x), y, x), []),
    "rsqrt.default": ("rsqrt", lambda x, one: gate("fdiv", one, gate("fsqrt", x)), [1.0]),
    "sqrt.default": ("sqrt", lambda x: gate("fsqrt", x), []),
    "maximum.default": ("clamp", lambda x, y: gate("select", gate("flt", x, y), y, x), []),
    "neg.default": ("neg", minus, []),
    "abs.default": ("abs", absolute, [0.0]),
    "exp.default": ("exp", lambda x: gate("fexp", x), []),
    "log.default": ("log", lambda x: gate("flog", x), []),
    "tanh.default": ("tanh", lambda x: gate("ftanh", x), []),
    "sigmoid.default": ("sigmoid", sigmoid, [1.0]),
    "relu.default": ("relu", lambda x, zero: gate("select", gate("flt", zero, x), x, zero), [0.0]),
    "gelu.default": ("gelu", gelu, [0.5, 1.0, 0.7071067811865476, 0.0, 1.0, 0.3275911,
                                    1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592]),
    "gelu.tanh": ("gelu", gelu_tanh, [0.5, 1.0, 0.7978845608028654, 0.044715]),
    "pow.0.5": ("pow", lambda x: gate("fsqrt", x), []),
    "pow.2": ("pow", lambda x: mul(x, x), []),
    "pow.3": ("pow", lambda x: mul(x, x, x), []),
    "add.Tensor": ("add", add, []),
    "sub.Tensor": ("sub", lambda x, y: gate("fsub", x, y), []),
    "mul.Tensor": ("mul", mul, []),
    "div.Tensor": ("div", lambda x, y: gate("fdiv", x, y), []),
    "clamp.Tensor": ("clamp", lambda x, y: gate("fmax", x, y), []),
    "clamp.above": ("clamp", lambda x, low: gate("fmax", x, low), []),
    "clamp.below": ("clamp", lambda x, high: gate("select", gate("flt", high, x), high, x), []),
    "clamp.above+below": ("clamp", lambda x, low, high: gate("select", gate("flt", high, x), high, gate("fmax", x, low)), []),
    "where.self": ("where", lambda test, x, y: gate("select", test, x, y), []),
    "gt.Scalar": ("compare", lambda x, y: gate("flt", y, x), []),
    # Flags. Neither is less.
    "eq.Scalar": ("compare", same, [False]),
    "bitwise_not.default": ("compare", lambda x, no: gate("eq", x, no), [False]),
    "to.bool": ("compare", lambda x, zero, no: gate("eq", gate("and", gate("eq", gate("flt", x, zero), no),
                                                                  gate("eq", gate("flt", zero, x), no)), no), [0.0, False]),
}


def total(f, zero, first, *rest):
    return scan(lambda s, x: ((gate("fadd", s[0], f(x, *(a[0] for a in s[1]))), tuple(rotate(a, 1) for a in s[1])), ()),
                (zero, rest), first)[0][0]


def short(zero, x):
    """Softmax over a row of fixed length, in `fixed_order.softmax`'s order."""
    top = scan(lambda m, x: (gate("fmax", m, x), ()), x[0], x)[0]
    es = scan(lambda m, x: (m, gate("fexp", gate("fsub", x, m))), top, x)[1]
    return scan(lambda s, e: (s, gate("fdiv", e, s)), total(lambda e: e, zero, es), es)[1]


def first_largest(xs, zero, one):
    """The position of the first largest number, as PyTorch's argmax gives it."""
    def better(s, x):
        best, at, here, one = s
        wins, here = gate("flt", best, x), gate("add", here, one)
        return (gate("select", wins, x, best), gate("select", wins, here, at), here, one), ()
    return scan(better, (xs[0], zero, zero, one), xs[1:])[0][1]


# vLLM's `_SAMPLING_EPS` as a float32: a smaller temperature samples greedily.
EPS = int(np.array(1e-5, np.float32).view(np.uint32))
NEG_INF, ONE = 0xFF800000, 0x3F800000


def ranks(xs, zero, one):
    """Each number's place when the row is sorted from the least. Of equal numbers, the first comes first."""
    def place(s, x):
        i, xs, zero, one = s

        def before(t, y):
            n, h, x, i, zero, one = t
            first = gate("and", gate("eq", y, x), gate("lt", h, i))
            more = gate("select", gate("flt", y, x), one, gate("select", first, one, zero))
            return (gate("add", n, more), gate("add", h, one), x, i, zero, one), ()
        return (gate("add", i, one), xs, zero, one), scan(before, (zero, zero, x, i, zero, one), xs)[0][0]
    return scan(place, (zero, xs, zero, one), xs)[1]


def item(xs, k, zero, one):
    """Item k of a row."""
    return scan(lambda s, x: ((gate("select", gate("eq", s[1], s[2]), x, s[0]), gate("add", s[1], s[3]), *s[2:]), ()),
                (xs[0], zero, k, one), xs)[0][0]


def log_probabilities(xs, token, n, zero, one):
    """vLLM's log probabilities for a sample, from the raw scores: the sampled token's, its rank, which counts the
    tokens at least as likely, and the n likeliest tokens with theirs, the first of equal ones first. The log softmax is
    in `fixed_order.log_softmax`'s order."""
    top = scan(lambda m, x: (gate("fmax", m, x), ()), xs[0], xs)[0]
    shifted = scan(lambda m, x: (m, gate("fsub", x, m)), top, xs)[1]
    lse = gate("flog", total(lambda s: gate("fexp", s), zero, shifted))
    lp = scan(lambda l, s: (l, gate("fsub", s, l)), lse, shifted)[1]
    no = gate("lt", zero, zero)
    yes = gate("eq", no, no)
    mine = item(lp, token, zero, one)
    rank = scan(lambda s, x: ((gate("add", s[0], gate("eq", gate("flt", x, s[1]), s[2])), *s[1:]), ()), (zero, mine, no), lp)[0][0]
    record, picked = [mine, rank], fill(array(len(xs)), no)
    for _ in range(n):
        def better(s, x):
            best, at, here, picked, one, no = s
            wins = gate("and", gate("eq", picked[0], no), gate("flt", best, x))
            return (gate("select", wins, x, best), gate("select", wins, here, at), gate("add", here, one), rotate(picked, 1), one, no), ()
        best, at, *_ = scan(better, (gate("const", param=NEG_INF), zero, zero, picked, one, no), lp)[0]
        picked = scan(lambda s, p: ((gate("add", s[0], s[2]), *s[1:]), gate("select", gate("eq", s[0], s[1]), s[3], p)),
                      (zero, at, one, yes), picked)[1]
        record += [at, best]
    out = fill(array(1), record[0])
    for w in record[1:]:
        out = concat(out, fill(array(1), w))
    return out


def process(scores, known, length, least, bias, stop, zero, one):
    """vLLM's logit bias and minimum of tokens on a row of scores: each token's bias, if it has one, is added to its
    score, and while the request has made fewer than `least` tokens its stop tokens' scores are minus infinity."""
    inf, early = gate("const", param=NEG_INF), gate("lt", gate("sub", known, length), least)

    def each(s, x):
        v, bias, stop, early, inf, zero, one = s
        b = bias[0]
        some = gate("flt", zero, b)
        some = gate("select", some, some, gate("flt", b, zero))
        x = gate("select", some, gate("fadd", x, b), x)
        x = gate("select", gate("and", scheduler.among(v, stop, zero), early), inf, x)
        return (gate("add", v, one), rotate(bias, 1), stop, early, inf, zero, one), x
    return scan(each, (zero, bias, stop, early, inf, zero, one), scores)[1]


def penalize(scores, tokens, length, known, repetition, frequency, presence, zero, one):
    """vLLM's penalties on a row of scores, given the request's tokens by position: its prompt is the first `length`,
    and what it has made runs to `known`. A score of a token seen in either is multiplied by 1 / repetition if it is
    positive and by repetition if not. Then frequency times the times it was made, and presence if it was, are
    subtracted."""
    whole = gate("const", param=ONE)
    no = gate("lt", zero, zero)

    def each(s, x):
        v, tokens, length, known, repetition, frequency, presence, zero, one, whole, no = s

        def look(t, token):
            h, made, prompt, v, length, known, zero, one, whole = t
            same, early = gate("eq", token, v), gate("lt", h, length)
            out = gate("and", same, gate("and", gate("lt", h, known), gate("eq", early, zero)))
            made = gate("fadd", made, gate("select", out, whole, zero))
            inside = gate("and", same, early)
            return (gate("add", h, one), made, gate("select", inside, inside, prompt), v, length, known, zero, one, whole), ()
        _, made, prompt, *_ = scan(look, (zero, zero, no, v, length, known, zero, one, whole), tokens)[0]
        output = gate("flt", zero, made)
        penalty = gate("select", gate("select", prompt, prompt, output), repetition, whole)
        x = gate("fmul", x, gate("select", gate("flt", zero, x), gate("fdiv", whole, penalty), penalty))
        x = gate("fsub", x, gate("fmul", frequency, made))
        x = gate("fsub", x, gate("fmul", presence, gate("select", output, whole, zero)))
        return (gate("add", v, one), *s[1:]), x
    return scan(each, (zero, tokens, length, known, repetition, frequency, presence, zero, one, whole, no), scores)[1]


def least(xs, m, zero):
    """vLLM's min-p on a row of scores: a score becomes minus infinity where its softmax is less than the largest
    softmax times m."""
    probs = short(zero, xs)
    top = scan(lambda t, p: (gate("fmax", t, p), ()), probs[0], probs)[0]
    floor = gate("fmul", top, m)
    pairs = scan(lambda s, x: ((rotate(s[0], 1), *s[1:]), gate("select", gate("flt", s[0][0], s[1]), s[2], x)),
                 (probs, floor, gate("const", param=NEG_INF)), xs)[1]
    return pairs


def cut(xs, k, p, zero, one):
    """vLLM's top-k and top-p on a row of scores: the scores outside them become minus infinity. Top-k keeps a score
    unless k others are larger. Top-p sorts the row from the least, takes its softmax and running sums in that order,
    and drops each place, but the last, whose sum is at most 1 - p."""
    inf = gate("const", param=NEG_INF)

    def keep(s, x):
        xs, k, zero, one, inf = s
        above = scan(lambda t, y: ((gate("add", t[0], gate("select", gate("flt", t[1], y), t[2], t[3])), *t[1:]), ()),
                     (zero, x, one, zero), xs)[0][0]
        return s, gate("select", gate("lt", above, k), x, inf)
    xs = scan(keep, (xs, k, zero, one, inf), xs)[1]
    rs = ranks(xs, zero, one)

    def sort(s, _):
        t, xs, rs, zero, one = s
        found = scan(lambda u, x: ((gate("select", gate("eq", u[1][0], u[2]), x, u[0]), rotate(u[1], 1), u[2]), ()),
                     (xs[0], rs, t), xs)[0][0]
        return (gate("add", t, one), xs, rs, zero, one), found
    ordered = scan(sort, (zero, xs, rs, zero, one), xs)[1]
    sums = scan(lambda c, x: ((gate("fadd", c, x),) * 2), zero, short(zero, ordered))[1]
    least = gate("fsub", gate("const", param=ONE), p)
    last = gate("const", param=len(xs) - 1)

    def drop(s, x):
        rs, sums, least, last, zero, one, inf = s
        r = rs[0]
        x = gate("select", gate("eq", r, last), x, gate("select", gate("flt", least, item(sums, r, zero, one)), x, inf))
        return (rotate(rs, 1), *s[1:]), x
    return scan(drop, (rs, sums, least, last, zero, one, inf), xs)[1]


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
    """`env` gives the wires of each value made so far. `rooms` gives each varying dimension's room, and `counts` the
    entries in use for each room, this token's included."""
    def __init__(self, rooms, zero, counts, env):
        self.rooms, self.zero, self.counts, self.env = rooms, zero, counts, env
        self.choices = {}  # places the program computed, and the same places once learned

    def run(self, parts):
        for p in parts:
            if isinstance(p, loops.Loop):
                self.loop(p)
            elif isinstance(p, loops.Layer):
                self.layer(p)
            else:
                self.env[p] = self.kernel(p) if launched(p) else self.rounded(p, self.node(p))

    def kernel(self, m):
        """One operation that computes is one call: its rounding and any loop over rows are inside. Its inputs are the
        tensors the operation reads and its outputs those it makes, so a run can give both (`Kernel`)."""
        k = Kernel(m, self.rooms)
        rooms = list(self.counts) if k.cached else []

        def body(zero, *rest):
            inner = Translator(self.rooms, zero, dict(zip(rooms, rest)), {})
            inner.bind(k.reads, rest[len(rooms):])
            made = inner.rounded(m, inner.node(m))
            return tuple(inner.one(t.at) for t in (made if k.several else [made]) if t is not None)
        out = named("kernel")(body)(self.zero, *(self.counts[n] for n in rooms), *self.get(k.reads))
        made = [self.like(m, located(a), i if k.several else None) for i, a in zip(k.makes, out, strict=True)]
        return made if k.several else made[0]

    def rounded(self, m, made):
        """A bfloat16 is held as the float32 it equals. An operation that makes one, but for moving numbers, rounds
        each entry it made to the nearest bfloat16, ties to even, as PyTorch does."""
        val = m.meta.get("val")
        if op_name(m) in MOVES:
            return made
        if isinstance(made, list):  # several results, as of a layer norm
            return [self.round(m, x, i) if isinstance(x, Tensor) and isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16 else x
                    for i, (x, v) in enumerate(zip(made, val))]
        if isinstance(val, torch.Tensor) and val.dtype == torch.bfloat16 and isinstance(made, Tensor):
            return self.round(m, made)
        return made

    def round(self, m, x, part=None):
        f = lambda x: gate("to32", gate("to16", x))
        if part is None:
            return self.entrywise(m, "bf16", f, x)
        assert x.cache is None, "a cached result among several"
        return Tensor(self.map("bf16", f, x.at))

    def get(self, nodes):
        return tuple(self.one(self.env[n].at) for n in nodes)

    def bind(self, nodes, arrays):
        self.env |= {n: self.like(n, located(a)) for n, a in zip(nodes, arrays, strict=True)}

    def within(self, zero, counts, nodes, arrays):
        inner = Translator(self.rooms, zero, dict(zip(self.counts, counts)), {})
        inner.bind(nodes, arrays)
        return inner

    def layer(self, p):
        k = len(self.counts)

        def body(zero, *rest):
            inner = self.within(zero, rest[:k], p.reads, rest[k:])
            inner.run(p.nodes)
            return inner.get(p.outs)
        self.bind(p.outs, named("layer")(body)(self.zero, *self.counts.values(), *self.get(p.reads)))

    def loop(self, p):
        """The body is the first copy. Weights and caches come as items."""
        first, last, k = p.copies[0], p.copies[-1], len(self.counts)

        def body(shared, state, item):
            zero, *rest = shared
            counts, rest = rest[:k], rest[k:]
            inner = self.within(zero, counts, [*p.shared, *(n for n, _ in p.carried), *p.items[0]], [*rest, *state, *item])
            inner.run(p.body)
            return inner.get(first[i] for _, i in p.carried), inner.get(first[i] for i in p.made)
        items = [self.get(copy) for copy in p.items]
        items = Array(len(items), shape(items[0]), join([pack(i) for i in items]))
        state, made = scan_with(body, (self.zero, *self.counts.values(), *self.get(p.shared)), self.get(n for n, _ in p.carried), items)
        for k, copy in enumerate(p.copies):
            self.bind([copy[i] for i in p.made], made[k])
        self.bind([last[i] for _, i in p.carried], state)

    # Values.
    def static(self, x):
        """A shape entry or argument with the cache length replaced by its room."""
        if isinstance(x, torch.fx.Node):
            return self.env[x] if loops.tensors(x) else room_of(self.rooms, x.meta["val"])
        if isinstance(x, (list, tuple)):
            return [self.static(i) for i in x]
        return room_of(self.rooms, x) if isinstance(x, torch.SymInt) else x

    def sizes(self, val):
        return [room_of(self.rooms, s) if isinstance(s, torch.SymInt) else int(s) for s in val.shape]

    def wires(self, at):
        return Wire(here(), at.runs())

    def one(self, at):
        return Array(at.size, 1, self.wires(at))

    def rows(self, at):
        """The first axis as an array of bundles."""
        return Array(at.shape[0], array(at.size // at.shape[0]), self.wires(at))

    def like(self, node, at, part=None):
        sizes = (node.meta["val"] if part is None else node.meta["val"][part]).shape
        varying = [i for i, s in enumerate(sizes) if isinstance(s, torch.SymInt)]
        assert len(varying) <= 1
        return Tensor(at.reshape([room_of(self.rooms, s) if i in varying else int(s) for i, s in enumerate(sizes)]),
                      varying[0] if varying else None, room_of(self.rooms, sizes[varying[0]]) if varying else None)

    def map(self, tag, f, *ats):
        ats = places.together(*ats)
        return located(named(tag)(lambda *a: zip_map(f, *a))(*map(self.one, ats))).reshape(ats[0].shape)

    def entrywise(self, node, tag, f, *tensors):
        ats = places.together(*(t.at for t in tensors))
        out = self.like(node, ats[0])
        cache, room = out.cache, out.room
        if cache is None:
            return self.like(node, self.map(tag, f, *ats))
        turned = [a.move(cache, 0) for a in ats]
        item = array(turned[0].size // room)
        made = named(tag)(lambda zero, n, *a: cache_map(lambda *h: zip_map(f, *h), zero, n, item, *a))(
            self.zero, self.counts[room], *map(self.rows, turned))
        return Tensor(located(made).reshape(turned[0].shape).move(0, cache), cache, room)

    def constant(self, x):
        return Tensor(located(const(x)).reshape(()))

    def along(self, tag, body, t, axis, *more):
        """Run body(zero, one row, ...) on each row along an axis. Its results stand in the axis's place."""
        assert t.cache is None
        x = t.at.move(axis, -1)
        made = [located(named(tag)(body)(self.zero, *map(self.one, (row, *more)))) for row in x.reshape(-1, x.shape[-1])]
        return places.concat(made).reshape(*x.shape[:-1], -1).move(-1, axis)

    def matmul(self, node, a, b):
        """Batches of rows times columns. The cache may be the columns or the summed axis."""
        (batch, r, k), (_, _, c) = a.at.shape, b.at.shape
        if a.cache is None and b.cache is None and r > c:  # the loop is over the longer of the two
            t = self.matmul(None, Tensor(b.at.transpose((0, 2, 1))), Tensor(a.at.transpose((0, 2, 1))))
            return self.like(node, t.transpose((0, 2, 1)))
        out, columns = [], b.at.transpose((0, 2, 1))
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
                    made = named("matmul")(body)(self.zero, self.counts[a.room], self.rows(x[:, None]), self.rows(y))
                elif b.cache is not None:
                    assert b.cache == 2
                    made = named("matmul")(self.columns)(self.zero, self.counts[b.room], self.one(x), self.rows(columns[i]))
                else:
                    made = named("matmul")(lambda zero, x, y: scan(
                        lambda s, col: (s, dot(s[0], s[1], col)), (zero, x), y)[1])(self.zero, self.one(x), self.rows(columns[i]))
                out.append(located(made))
        out = places.concat(out).reshape(batch, r, c)
        return self.like(node, out) if node else out

    @staticmethod
    def columns(zero, n, x, y):
        size = len(y)

        def step(s, col):
            out, zero, x = s
            out[0] = dot(zero, x, col)
            return rotate(out, 1), zero, x
        out, _, _ = cache_fold(step, (fill(array(size), zero), zero, x), n, y)
        return advance(out, n, size.bit_length(), -1)

    def softmax(self, node, t, sinks=None):
        """With `sinks`, the largest score and the total of each row start from its own."""
        if t.cache is None:
            return self.like(node, self.along("softmax", short, t, -1))
        assert t.cache == t.at.ndim - 1

        def body(zero, n, x, *sink):
            top = cache_fold(lambda m, x: gate("fmax", m, x), sink[0][0] if sink else x[0], n, x)

            def step(s, x):
                out, total, top = s
                out[0] = gate("fexp", gate("fsub", x, top))
                return rotate(out, 1), gate("fadd", total, out[0]), top
            size, first = len(x), gate("fexp", gate("fsub", sink[0][0], top)) if sink else zero
            out, total, _ = cache_fold(step, (fill(array(size), zero), first, top), n, x)
            out = advance(out, n, size.bit_length(), -1)

            def share(s, e):
                out, total = s
                out[0] = gate("fdiv", e, total)
                return rotate(out, 1), total
            out, _ = cache_fold(share, (fill(array(size), zero), total), n, out)
            return advance(out, n, size.bit_length(), -1)
        flat = t.at.reshape(-1, t.room)
        starts = [()] * flat.shape[0] if sinks is None else [(self.one(s),) for s in sinks.at.reshape(-1, 1)]
        return self.like(node, places.concat([located(named("softmax")(body)(self.zero, self.counts[t.room], self.one(x), *s))
                                              for x, s in zip(flat, starts, strict=True)]))

    def layer_norm(self, node, x, shape, weight, bias, eps):
        assert len(shape) == 1

        def body(zero, x, count, eps, one, *given):
            each = lambda f, xs, *more: scan(lambda s, x: (s, f(x, *s)), more, xs)[1]
            middle = each(lambda x, m: gate("fsub", x, m), x, gate("fdiv", total(lambda x: x, zero, x), count[0]))
            spread = gate("fdiv", total(lambda x: mul(x, x), zero, middle), count[0])
            scale = gate("fdiv", one[0], gate("fsqrt", add(spread, eps[0])))
            return each(mul, middle, scale)
        more = [self.constant(v).at for v in (float(shape[0]), eps, 1.0)]
        out = Tensor(self.along("layer_norm", body, x, -1, *more))
        for f, y in ((mul, weight), (add, bias)):
            if y is not None:
                out = Tensor(self.map("layer_norm", f, out.at, y.at))
        return [self.like(node, out.at, 0)]  # nothing reads the other two

    def topk(self, node, t, k):
        """The k largest, the greatest first. Of equal ones, the first. No test is made: `row` learns a choice it follows."""
        n = t.at.shape[-1]

        def one_of(zero, no, one, x, taken):
            """The largest entry not taken, where it is, and what is taken after it."""
            def look(s, xt):
                (best, at, here, seen, no, one), (x, taken) = s, xt
                ahead = gate("lt", no, gate("add", gate("eq", seen, no), gate("flt", best, x)))
                wins = gate("and", gate("eq", taken, no), ahead)
                return (gate("select", wins, x, best), gate("select", wins, here, at), gate("add", here, one),
                        gate("lt", no, gate("add", seen, wins)), no, one), ()
            pairs = Array(n, shape((1, 1)), join([w for pair in zip(x, taken) for w in pair]))
            (best, at, *_), _ = scan(look, (x[0], no, no, no, no, one), pairs)

            def take(s, t):
                at, here, no, one = s
                return (at, gate("add", here, one), no, one), gate("lt", no, gate("add", t, gate("eq", at, here)))
            return best, at, scan(take, (at, no, no, one), taken)[1]

        def body(zero, x):
            no, one = scheduler.flag(False), scheduler.flag(True)
            taken, best, at = fill(array(n), no), [], []
            for _ in range(k):
                b, i, taken = one_of(zero, no, one, x, taken)
                best.append(b), at.append(i)
            return *best, *at
        both = self.along("topk", body, t, -1)
        self.choices |= dict.fromkeys(i.wire() for i in both[..., k:].reshape(-1, 1))
        return both[..., :k], both[..., k:]

    def row(self, table, at):
        """The row of a table whose number is on a wire. A choice the program computed is learned first, bit by bit, so
        everything after it is settled."""
        width, wire = (table.shape[0] - 1).bit_length(), self.wires(at)
        at = at.wire()
        if self.choices.get(at, 0) is None:
            self.choices[at] = learn_count(wire, width, scheduler.flag(False))
        return located(advance(self.rows(table), self.choices.get(at, wire), width)[0])

    def gather(self, node, t, axis, at):
        """Entries whose places are on wires, found by comparing."""
        def body(zero, x, *places):
            no, one = scheduler.flag(False), scheduler.flag(True)

            def look(s, x):
                out, here, place, one = s
                return (gate("select", gate("eq", here, place), x, out), gate("add", here, one), place, one), ()
            return tuple(scan(look, (x[0], no, p, one), x)[0][0] for p in places[0])
        assert t.at.size == t.at.shape[axis]
        return self.like(node, self.along("gather", body, t, axis, at.at).reshape(at.at.shape))

    def scatter(self, node, t, axis, at, value):
        """One entry replaced, whose place is on a wire."""
        def body(zero, x, place, value):
            no, one = scheduler.flag(False), scheduler.flag(True)

            def put(s, x):
                here, place, value, one = s
                return (gate("add", here, one), place, value, one), gate("select", gate("eq", here, place), value, x)
            return scan(put, (no, place[0], value[0], one), x)[1]
        assert t.at.size == t.at.shape[axis]
        for i in at.at.reshape(-1, 1):
            t = Tensor(self.along("scatter", body, t, axis, i, self.constant(float(value)).at))
        return self.like(node, t.at)

    def join(self, node, parts, axis):
        axis %= parts[0].at.ndim
        varies = [isinstance(s, torch.SymInt) for s in node.meta["val"].shape]
        if not varies[axis]:
            assert len({p.cache for p in parts}) == 1
            return self.like(node, places.concat([p.at for p in parts], axis))
        new, old = parts
        assert old.cache == axis and new.cache is None and new.at.shape[axis] == 1
        return self.like(node, places.concat([new.at, old.at.along(axis, old.room - 1)], axis))

    def node(self, m):
        a = [self.static(x) for x in m.args]
        view = lambda f: self.like(m, f(a[0].at))
        op = str(m.target).removeprefix("aten.") if not callable(m.target) or isinstance(m.target, torch._ops.OpOverload) else m.target.__name__
        val = m.meta["val"]
        floats = isinstance(val, torch.Tensor) and val.dtype in (torch.float32, torch.bfloat16, torch.bool)
        if op == "verity.shares.default":
            return self.softmax(m, *a)
        if op in SUPPLIED:
            return SUPPLIED[op](self, m, *a)
        match op:
            case "getitem":
                return a[0][a[1]]
            # Entry by entry.
            case "pow.Tensor_Scalar" if a[1] in (0.5, 2, 3):
                op, a = f"pow.{a[1]:g}", a[:1]
            case "clamp.default":
                bounds = [x for x in ("above" if a[1] is not None else 0, "below" if a[2:] and a[2] is not None else 0) if x]
                op, a = "clamp." + "+".join(bounds), [x for x in a if x is not None]
            case "gelu.default" if m.kwargs:
                op = "gelu." + m.kwargs["approximate"]
            case "add.Tensor" if val.dtype == torch.int64 and not m.kwargs:
                other = a[1] if isinstance(a[1], Tensor) else Tensor(located(gate("const", param=a[1])).reshape(()))
                return self.entrywise(m, "add", lambda x, y: gate("add", x, y), a[0], other)
            case "eq.Scalar" if m.args[0].meta["val"].dtype == torch.int64:
                n = Tensor(located(gate("const", param=a[1])).reshape(()))
                return self.entrywise(m, "eq", lambda x, y: gate("eq", x, y), a[0], n)
            case "ge.Scalar" | "lt.Scalar" if m.args[0].meta["val"].dtype in (torch.int32, torch.int64):  # counts are never negative
                n = Tensor(located(gate("const", param=max(a[1], 0))).reshape(()))
                less = lambda x, y: gate("lt", x, y)
                turned = lambda x, y, zero: gate("eq", gate("lt", x, y), zero)
                return self.entrywise(m, "lt", less, a[0], n) if op[0] == "l" else self.entrywise(
                    m, "ge", turned, a[0], n, Tensor(located(gate("const", param=0)).reshape(())))
            case "gt.Tensor" if m.args[0].meta["val"].dtype == torch.int64:
                return self.entrywise(m, "gt", lambda x, y: gate("lt", y, x), *a)
            case "remainder.Scalar" if val.dtype == torch.int64:
                def rest(x):  # a count has 32 bits
                    for k in reversed(range(33 - a[1].bit_length())):
                        many = gate("const", param=a[1] << k)
                        x = gate("select", gate("lt", x, many), x, gate("sub", x, many))
                    return x
                return self.entrywise(m, "remainder", rest, a[0])
            case "full_like.default" if val.dtype == torch.int64:
                return self.like(m, located(gate("const", param=a[1])).reshape(()).broadcast(self.sizes(val)))
            case "logical_and.default":
                return self.entrywise(m, "and", lambda x, y: gate("and", x, y), *a)
            case "where.self" if val.dtype == torch.int64:
                return self.entrywise(m, "select", lambda c, x, y: gate("select", c, x, y), *a)
            case "index_put.default" if len(a[1]) == 1 and m.args[1][0].meta["val"].dtype == torch.bool and m.args[2].meta["val"].numel() == 1 \
                    and m.args[1][0].meta["val"].shape == val.shape and val.dtype in (torch.int32, torch.int64, torch.float32):
                out = self.entrywise(m, "select", lambda c, x, y: gate("select", c, x, y), a[1][0], a[2], a[0])
                if a[0].at.reshape(-1, 1)[0].wire() in self.choices:  # other places, so they are learned apart
                    self.choices |= dict.fromkeys(i.wire() for i in out.at.reshape(-1, 1))
                return out
            case "_to_copy.default":
                was, now = m.args[0].meta["val"].dtype, val.dtype
                if now == torch.bool and was in (torch.float32, torch.bfloat16):
                    op = "to.bool"
                elif was == now or {was, now} in ({torch.int64, torch.int32}, {torch.float32, torch.bfloat16}):  # rounded after
                    return a[0]
        if op in FORMULAS and floats and (not m.kwargs or op.startswith(("gelu", "to."))):
            tag, f, constants = FORMULAS[op]
            return self.entrywise(m, tag, f, *(x if isinstance(x, Tensor) else self.constant(float(x)) for x in a),
                                  *map(self.constant, constants))
        match op:
            # Along an axis.
            case "mean.dim" | "sum.dim_IntList" if len(a[1]) == 1:
                n = a[0].at.shape[a[1][0]]
                body = lambda zero, x, *n: gate("fdiv", total(lambda x: x, zero, x), n[0][0]) if n else total(lambda x: x, zero, x)
                more = [self.constant(float(n)).at] if op == "mean.dim" else []
                return self.like(m, self.along(op.split(".")[0], body, a[0], a[1][0], *more))
            case "var.correction" if len(a[1]) == 1 and m.kwargs["correction"] == 0:
                def body(zero, x, n):
                    middle = gate("fdiv", total(lambda x: x, zero, x), n[0])
                    off = lambda x, m: gate("fsub", x, m)
                    return gate("fdiv", total(lambda x, m: mul(off(x, m), off(x, m)), zero, x, fill(x, middle)), n[0])
                return self.like(m, self.along("var", body, a[0], a[1][0], self.constant(float(a[0].at.shape[a[1][0]])).at))
            case "amax.default" | "max.dim":
                axis = a[1][0] if op == "amax.default" else a[1]
                body = lambda zero, x: scan(lambda b, x: (gate("select", gate("flt", b, x), x, b), ()), x[0], x)[0]
                best = self.along("max", body, a[0], axis)
                if op == "amax.default":
                    return self.like(m, best)
                return [self.like(m, best, 0), self.like(m, self.topk(m, a[0], 1)[1], 1) if len(m.users) > 1 else None]
            case "topk.default" if a[2:3] in ([], [-1]) and a[3:4] in ([], [True]):
                return [self.like(m, x, i) for i, x in enumerate(self.topk(m, *a[:2]))]
            case "_softmax.default":
                assert a[1] in (-1, a[0].at.ndim - 1)
                return self.softmax(m, a[0])
            case "native_layer_norm.default":
                return self.layer_norm(m, *a)
            case "bmm.default":
                return self.matmul(m, *a)
            case "mm.default":
                return self.matmul(m, *(Tensor(t.at[None]) for t in a))
            case "addmm.default":
                return self.like(m, self.map("add", add, self.matmul(m, *(Tensor(t.at[None]) for t in a[1:])).at, a[0].at))
            # Places on wires.
            case "embedding.default" if a[1].at.size == 1:
                return self.like(m, self.row(a[0].at, a[1].at))
            case "index.Tensor" if len(a[1]) == 1 and isinstance(a[1][0], Tensor) and a[1][0].at.size == 1:
                return self.like(m, self.row(a[0].at, a[1][0].at))
            case "index_select.default" if a[1] == 0 and a[2].at.size == 1:
                return self.like(m, self.row(a[0].at, a[2].at))
            case "gather.default":
                return self.gather(m, *a)
            case "scatter.value":
                return self.scatter(m, *a)
            # Constants.
            case "full.default" | "full_like.default" | "scalar_tensor.default" | "empty.memory_format" | "empty_permuted.default" if floats:
                x = a[1] if op.startswith("full") else a[0] if op == "scalar_tensor.default" else 0  # nothing reads an empty one
                sizes = self.sizes(val)
                return self.like(m, self.constant(bool(x) if val.dtype == torch.bool else float(x)).at.broadcast(sizes))
            case "arange.start_step" if floats:
                start, stop = a[:2]
                return self.like(m, located(join([const(float(i)) for i in range(start, stop)])))
            case "arange.start_step" if val.dtype == torch.int64:
                return self.like(m, located(join([gate("const", param=i) for i in range(*a[:2])])))
            # Data moved.
            case "permute.default":
                return view(lambda x: x.transpose(a[1]))
            case ("view.default" | "unsqueeze.default" | "squeeze.dims" | "clone.default" | "alias.default"):
                return view(lambda x: x)
            case "copy.default":
                return self.like(m, a[1].at.broadcast(a[0].at.shape))
            case "expand.default":
                return view(lambda x: x.broadcast(self.sizes(val)))
            case "repeat.default":
                x = a[0].at.reshape((1,) * (len(a[1]) - a[0].at.ndim) + a[0].at.shape)
                for axis, n in enumerate(a[1]):
                    x = places.concat([x] * n, axis)
                return self.like(m, x)
            case "select.int":
                assert a[0].cache != a[1] % a[0].at.ndim
                return view(lambda x: x[(slice(None),) * a[1] + (a[2],)])
            case "diagonal.default":
                offset, i, j = (*a[1:], *(0, 0, 1)[len(a) - 1:])
                i, j = i % a[0].at.ndim, j % a[0].at.ndim
                assert offset == 0 and a[0].cache is None and a[0].at.shape[i] == a[0].at.shape[j]

                def along(x):
                    x = x.move(i, 0).move(j, 1) if i < j else x.move(j, 0).move(i, 1)
                    return places.concat([x[k, k][None] for k in range(x.shape[0])]).move(0, -1)
                return view(along)
            case "slice.Tensor":
                axis, *cut = (*a[1:], *(0, 0, None, None)[len(a) - 1:])
                assert a[0].cache != axis
                return view(lambda x: x.along(axis, *cut))
            case "slice_scatter.default":
                whole, part, axis, start, stop = a
                axis %= whole.at.ndim
                assert whole.cache != axis
                return self.like(m, places.concat([whole.at.along(axis, start), part.at, whole.at.along(axis, stop, None)], axis))
            case "constant_pad_nd.default":
                x, blank = a[0].at, self.constant(float(a[2])).at
                for k, pads in enumerate(zip(a[1][::2], a[1][1::2])):
                    axis = x.ndim - 1 - k
                    before, after = (blank.broadcast([*x.shape[:axis], n, *x.shape[axis + 1:]]) for n in pads)
                    x = places.concat([before, x, after], axis)
                return self.like(m, x)
            case "split_with_sizes.default":
                axis = (*a, 0)[2] % a[0].at.ndim
                assert a[0].cache != axis
                ends = np.cumsum([0, *a[1]]).tolist()
                return [Tensor(a[0].at.along(axis, *cut), a[0].cache, a[0].room) for cut in zip(ends, ends[1:])]
            case "cat.default":
                return self.join(m, a[0], (*a, 0)[1])
        raise NotImplementedError(f"no translation for {op}" + (f" of {val.dtype}" if isinstance(val, torch.Tensor) else "")
                                  + f" ({', '.join(str(getattr(x, 'meta', {}).get('val', x).shape) if isinstance(x, torch.fx.Node) else repr(x) for x in m.args)})"[:300])


# Operations that compute nothing by themselves, and those whose result decides what is read next.
STILL = {"full.default", "full_like.default", "scalar_tensor.default", "empty.memory_format", "empty_permuted.default", "arange.start_step"}
CHOOSE = {"topk.default", "max.dim", "embedding.default", "index.Tensor", "index_select.default", "index_put.default", "gather.default", "scatter.value"}


def launched(m):
    """Whether an operation computes on numbers, and so is a kernel's launch. One that only changes a type does not, nor
    does one on counts and places."""
    op = op_name(m)
    if op in COMPUTE:
        return True
    if any(v.dtype in (torch.int32, torch.int64) for n in m.all_input_nodes for v in [n.meta["val"]] if isinstance(v, torch.Tensor)):
        return False
    if op == "_to_copy.default":
        was, now = m.args[0].meta["val"].dtype, m.meta["val"].dtype
        return now == torch.bfloat16 and was == torch.float32 or torch.bool in (was, now)
    return op not in (MOVES - {"where.self"}) | STILL | CHOOSE


class Kernel:
    """An operation's ports in its call, and their values from the tensors a run had."""
    def __init__(self, m, rooms):
        self.rooms, val = rooms, m.meta["val"]
        self.several = isinstance(val, (list, tuple))
        self.reads = [n for n in m.all_input_nodes if loops.tensors(n)]
        self.makes = [i for i, v in enumerate(val if self.several else [val]) if isinstance(v, torch.Tensor)]
        self.node, self.cached = m, any(isinstance(s, torch.SymInt) for n in (m, *self.reads) for v in ([n.meta["val"]] if isinstance(
            n.meta["val"], torch.Tensor) else n.meta["val"]) for s in v.shape)

    def words(self, tensor, like):
        """A tensor as the program has it: a varying dimension filled up to its room with zeros."""
        pads = [(0, room_of(self.rooms, s) - n if isinstance(s, torch.SymInt) else 0) for s, n in zip(like.shape, tensor.shape)]
        flat = bits(tensor).reshape(tensor.shape)
        return np.pad(flat, pads).ravel().tolist() if any(b for _, b in pads) else flat.ravel().tolist()

    def ports(self, values, counts):
        """The inputs and the outputs, as words."""
        made, val = values[self.node], self.node.meta["val"]
        ins = [0, *(counts if self.cached else []), *(w for n in self.reads for w in self.words(values[n], n.meta["val"]))]
        outs = [w for i in self.makes for w in self.words(made[i] if self.several else made, val[i] if self.several else val)]
        return ins, outs


class Trace:
    """One exported graph: its parts, the tensors it holds, the values it is given and those it returns."""
    def __init__(self, exported):
        named, self.given, self.held, self.names = {n.name: n for n in exported.graph.nodes}, [], {}, {}
        for s in exported.graph_signature.input_specs:
            if s.target is None:
                self.given.append(named[s.arg.name])
            else:
                self.names[named[s.arg.name]] = s.target
                self.held[named[s.arg.name]] = (exported.state_dict if s.target in exported.state_dict else exported.constants)[s.target]
        self.made = [n for n in torch.utils._pytree.tree_leaves(exported.graph.output_node().args)]
        # A dimension takes at most one entry less than its room: the token's own is added to it.
        self.rooms = {str(k): int(r.upper) + 1 for k, r in exported.range_constraints.items() if r.upper.is_Integer}
        self.graph = exported.graph
        self.fresh = [n for n in self.held if self.names[n].endswith(".verity_fresh")]
        self.once = self.early(exported.graph)
        self.first, self.parts = list(loops.parts(exported.graph, only=self.once)) if self.once else [], list(loops.parts(exported.graph, self.once))

    def early(self, graph):
        """What is made from a step's fresh words and from what is stored alone. It is the same for every token, so it is
        computed once in a step, as vLLM computes it once in a pass."""
        late, early = {n for n in graph.nodes if n.op == "placeholder" and n not in self.held}, dict.fromkeys(self.fresh)
        for n in graph.nodes:
            if loops.computes(n) and any(i in early for i in n.all_input_nodes):
                if any(i in late or i not in self.held and i not in early for i in n.all_input_nodes):
                    late.add(n)
                else:
                    early[n] = None
        return dict.fromkeys(n for n in early if n not in self.held)

    def launches(self, parts):
        """Each kernel of these parts, by its calls: ("layer", 2), ("kernel", 5) is the sixth kernel of the third layer."""
        layers, lone = itertools.count(), itertools.count()
        for p in parts:
            if isinstance(p, loops.Loop):
                sizes = [len(layer.nodes) for layer in p.body]
                split = lambda c: [c[sum(sizes[:i]):][:n] for i, n in enumerate(sizes)]
                groups = [nodes for c in p.copies for nodes in split(c)]
            elif isinstance(p, loops.Layer):
                groups = [p.nodes]
            else:
                if launched(p):
                    yield (("kernel", next(lone)),), Kernel(p, self.rooms)
                continue
            for nodes in groups:
                at = next(layers)
                for k, n in enumerate(filter(launched, nodes)):
                    yield (("layer", at), ("kernel", k)), Kernel(n, self.rooms)

    def run(self, given, fresh=()):
        """Every value of the trace, made by the kernels vLLM runs."""
        values, held = dict(zip(self.given, given, strict=True)), lambda n: fresh if n in self.fresh else self.held[n]
        values |= {n: held(n) for n in self.held}
        for n in self.graph.nodes:
            if n.op == "call_function" and "_assert" not in str(n.target):
                put = lambda x: torch.fx.node.map_arg(x, values.__getitem__)
                values[n] = n.target(*put(n.args), **put(n.kwargs))
        return values

    def order(self, nodes, parts=None):
        """These inputs as the program first reads them, so a loop finds each copy's beside the last one's."""
        read = {}
        for p in self.parts if parts is None else parts:
            if isinstance(p, loops.Loop):
                read |= dict.fromkeys([*p.shared, *(n for n, _ in p.carried), *(n for copy in p.items for n in copy)])
            else:
                read |= dict.fromkeys(p.reads if isinstance(p, loops.Layer) else p.all_input_nodes)
        return [n for n in read if n in nodes]


class Tables:
    """Tensors and values in one array. One used twice has one place."""
    def __init__(self, size):
        self.tables, self.at, self.size, self.measure = [], {}, 0, size

    def place(self, t):
        if id(t) not in self.at:
            self.at[id(t)] = self.size
            self.tables.append(t)
            self.size += self.measure(t) if isinstance(t, torch.fx.Node) else t.numel()
        return self.at[id(t)]


class Model:
    """What the scheduler asks of a model, from its two traces: a token to a hidden state, and a hidden state to scores.
    Weights, tables and other constants are inputs of the program, in one array."""
    def __init__(self, capacity, forward, scores, prompt=None):
        """`prompt` is a token in a row of several, where vLLM takes another route."""
        self.capacity, self.body, self.head = capacity, Trace(forward), Trace(scores)
        self.prompt = prompt and Trace(prompt)
        self.rooms = self.body.rooms
        caches, traces = len(self.body.given) - 1, (self.body, self.head, *[self.prompt] * bool(self.prompt))
        assert not any(t.once for t in traces[1:]), "fresh words outside a token's layers, or with two routes for it"
        found = Tables(self.size)  # where a token finds each
        self.at = {n: found.place(t.held.get(n, n)) for t in traces for n in t.order({**t.held, **t.once})}
        self.hidden = array(self.size(self.body.made[0]))
        self.after = dict(zip(self.body.given[2:], self.body.made[1:caches], strict=True))
        self.caches = self.body.order(self.after)
        self.cache = array(sum(map(self.size, self.caches)))
        # What accounting answers besides the layers' products: once in a step, and for each token.
        self.answered = [n for n in self.body.made[caches:] if n not in self.body.once]
        self.receipts = [n for n in self.body.made[caches:] if n in self.body.once]
        self.answers, self.said = sum(map(self.size, self.receipts)), sum(map(self.size, self.answered))
        # Without fresh words, a token finds what is stored. With them, `begin` makes what it finds.
        self.challenge, self.begun, stored = 0, found.size, found
        if self.body.fresh:
            self.challenge, stored = self.size(self.body.fresh[0]), Tables(self.size)
            self.stored = {n: stored.place(self.body.held[n]) for n in self.body.order(self.body.held, self.body.first) if n not in self.body.fresh}
            self.found = [(t, None if isinstance(t, torch.fx.Node) else stored.place(t)) for t in found.tables]
        self.tables, self.weights = stored.tables, array(stored.size)

    def begin(self, w, fresh, zero):
        """A step's own part: what its tokens find, and the answers made before them."""
        t = Translator(self.rooms, const(0.0), {}, {})
        t.bind(self.stored, [w[at:at + self.size(n)] for n, at in self.stored.items()])
        t.bind(self.body.fresh, [fresh] * len(self.body.fresh))
        t.run(self.body.first)
        flat = lambda runs: Wire(here(), tuple(r for p in runs for r in p))
        found = flat(t.env[n].at.runs() if at is None else w[at:at + n.numel()].wires.runs for n, at in self.found)
        return Array(self.begun, 1, found), Array(self.answers, 1, flat(t.env[n].at.runs() for n in self.receipts))

    @property
    def numbers(self):
        return np.concatenate([bits(t) for t in self.tables])

    def in_order(self, caches):
        """The model's caches, layer by layer, in the order of `cache`."""
        return [caches[self.body.given.index(n) - 2] for n in self.caches]

    def size(self, node):
        return math.prod(room_of(self.rooms, s) if isinstance(s, torch.SymInt) else s for s in node.meta["val"].shape)

    def room(self, node):
        """The room of a cache: how many entries it keeps."""
        (s,) = [s for s in node.meta["val"].shape if isinstance(s, torch.SymInt)]
        return room_of(self.rooms, s)

    def counts(self, count):
        """Entries in use for each room: as many as there are, up to the room."""
        return {room: count if room == self.capacity else gate("min", count, scheduler.const(room))
                for room in sorted(set(self.rooms.values()), reverse=True)}

    def translator(self, trace, w, count, given):
        t = Translator(trace.rooms, const(0.0), self.counts(count) if count is not None else {}, {})
        t.bind(given, given.values())
        held = [n for n in (*trace.held, *trace.once) if n in self.at]
        t.bind(held, [w[self.at[n]:self.at[n] + self.size(n)] for n in held])
        t.run(trace.parts)
        return t

    def forward(self, w, token, position, count, cache, several=None):
        if self.prompt and several is not None:
            return cond(several, lambda *a: self.route(self.prompt, *a), lambda *a: self.route(self.body, *a),
                        w, token, position, count, cache)
        return self.route(self.body, w, token, position, count, cache)

    def shift(self, cache, n):
        """Drop the n newest entries of every cache, so the older ones come first."""
        assert all(self.room(node) == self.capacity for node in self.caches), "a sliding window"
        for j, bit in scheduler.bits(n, self.capacity.bit_length()):
            cache = when(bit, lambda cache: self.rotated(cache, 2 ** j), cache)
        return cache

    def rotated(self, cache, k):
        at, parts = 0, []
        for node in self.caches:
            shape = [self.room(node) if isinstance(s, torch.SymInt) else int(s) for s in node.meta["val"].shape]
            size = self.size(node)
            axis, = [i for i, s in enumerate(node.meta["val"].shape) if isinstance(s, torch.SymInt)]
            p = Places(cache[at:at + size].wires.runs).reshape(shape)
            parts.append(Wire(cache.wires.scope, places.concat([p.along(axis, k, None), p.along(axis, 0, k)], axis).runs()))
            at += size
        return Array(len(cache), 1, join(parts))

    def route(self, trace, w, token, position, count, cache):
        """A trace's caches are found by the order of the first's."""
        given, at = dict(zip(trace.given, (token, position))), 0
        for k, n in enumerate(self.caches):
            given[trace.given[self.body.given.index(n)]], at = cache[at:at + self.size(n)], at + self.size(n)
        t = self.translator(trace, w, count, given)
        after = dict(zip(trace.given[2:], trace.made[1:len(trace.given) - 1], strict=True))
        made = [after[trace.given[self.body.given.index(n)]] for n in self.caches]
        flat = lambda nodes: Array(sum(map(self.size, nodes)), 1, join([pack(a) for a in t.get(nodes)]))
        return t.get(trace.made[:1])[0], flat(made), *([flat(self.answered)] if self.answered else [])

    def scores(self, w, x):
        return self.translator(self.head, w, None, {self.head.given[0]: x}).get(self.head.made)[0]

    def sample(self, w, x, zero, one, temperature=None, noise=None, top_k=None, top_p=None, min_p=None, penalties=None, processors=None, logprobs=0):
        """The first token with the largest score, or with `temperature` and a row of noise, vLLM's random sample:
        the first largest softmax(scores / temperature) / noise. Its bits are then learned, so later steps can depend
        on them."""
        scores = named("scores")(self.scores)(w, x)
        raw = scores
        if processors:
            scores = process(scores, *processors, zero, one)
        if penalties:
            tokens, known, length, *by = penalties
            scores = penalize(scores, tokens, length, known, *by, zero, one)
        token = first_largest(scores, zero, one)
        if temperature is not None:
            def draw(token, scores, temperature, noise, zero, one, *kp):
                scaled = scan(lambda t, s: (t, gate("fdiv", s, t)), temperature, scores)[1]
                if len(kp) == 3:
                    scaled, kp = least(scaled, kp[2], zero), kp[:2]
                probs = short(zero, cut(scaled, *kp, zero, one) if kp else scaled)
                return first_largest(scan(lambda q, p: (rotate(q, 1), gate("fdiv", p, q[0])), noise, probs)[1], zero, one)
            kp = (() if top_k is None else (top_k, top_p)) + (() if min_p is None else (min_p,))
            token = cond(gate("flt", temperature, gate("const", param=EPS)), lambda token, *_: token, draw,
                         token, scores, temperature, noise, zero, one, *kp)
        token = learn_count(token, (len(scores) - 1).bit_length(), zero)
        return (token, log_probabilities(raw, token, logprobs, zero, one)) if logprobs else token


# Operations that compute whatever they read.
COMPUTE = set()


def op_name(m):
    return str(m.target).removeprefix("aten.") if not callable(m.target) or isinstance(m.target, torch._ops.OpOverload) else m.target.__name__


# Operations that only move numbers: what they make is already a bfloat16 where their inputs are.
MOVES = {"getitem", "permute.default", "view.default", "unsqueeze.default", "squeeze.dims", "clone.default", "alias.default",
         "copy.default", "expand.default", "repeat.default", "select.int", "slice.Tensor", "slice_scatter.default",
         "split_with_sizes.default", "diagonal.default", "cat.default", "embedding.default", "index.Tensor", "index_select.default",
         "gather.default", "scatter.value", "where.self"}


def bits(t):
    """A tensor's numbers as wires hold them: the bits of a float32, or a count."""
    t = t.detach()
    a = np.ascontiguousarray((t.float() if t.dtype == torch.bfloat16 else t).numpy())
    if a.dtype == np.float32:
        return a.ravel().view(np.uint32)
    assert a.dtype in (np.int32, np.int64) and (a >= 0).all() and (a < 2 ** 32).all(), f"a constant of type {a.dtype}"
    return a.ravel().astype(np.uint32)


def serving(c, model):
    """The scheduler and the model as one program file. Inputs and outputs are flat: the weights, then the scheduler's inputs."""
    return write(FAMILY, serving_program(c, model))


def serving_program(c, model):
    """The definitions `serving` writes."""
    parts = shape((model.weights, array(c.steps, array(model.challenge)) if model.challenge else (), *scheduler.inputs(c)))

    def main(flat):
        w, challenges, asked, arrived = unpack(parts, flat.wires)
        out = scheduler.program(c, model)(asked, arrived, w, *[challenges] * bool(model.challenge))
        return Array(size(shape(out)), 1, pack(out))
    return build(FAMILY, main, array(size(parts)))


def one_token(model):
    """A program file for one token. It takes the weights, the cache, the token and its position, and gives the hidden
    state and the cache afterwards."""
    parts = shape((model.weights, model.cache, 1, 1))

    def main(flat):
        w, cache, token, position = unpack(parts, flat.wires)
        x, cache = model.forward(w, token, position, gate("add", position, gate("const", param=1)), cache)
        return Array(len(x) + len(cache), 1, join([x.wires, cache.wires]))
    return write(FAMILY, build(FAMILY, main, array(size(parts))))
