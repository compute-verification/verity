"""Translate a traced JAX function into a Verity program.

Operations that only move data become wiring. The rest become named calls made of scalar float32 gates, in the order stated
here. JAX's loops stay loops, so a program's size does not depend on the size of its arrays or the number of its layers.
An operation this file does not know is refused.
"""
from math import prod

import numpy as np
from jax.extend.core import Literal
from verity_program import frontend
from verity_program.frontend import Array, Wire, array, build, gate, here, join, scan_with, size
from verity_program.gates import number, scalars
from verity_program.places import MEMORY, Places

from .structure import matrix

LISTED = 64  # a view of at most this many pieces is written as a list


def program(graph):
    """The family and definitions of a closed trace. All inputs come as one array, in order, and so do all outputs."""
    g = graph.jaxpr
    if g.effects or g.constvars:
        raise NotImplementedError("effects and captured arrays require explicit inputs")
    family = scalars([])

    def main(x):
        made = emit(graph, [whole(a.wires) for a in split(x, g.invars)])
        return Array(sum(p.size for p in made), 1, join([wires(p) for p in made]))

    return family, build(family, main, Array(sum(map(checked, g.invars)), 1, None))


def checked(v):
    if v.aval.dtype not in (np.float32, np.int32, np.bool_) or not v.aval.size:
        raise NotImplementedError(f"expected nonempty FP32, int32 or bool, got {v.aval}")
    return v.aval.size


def named(tag, f):
    tags = frontend.MODULE.family.tags
    if tag not in tags:
        tags.append(tag)
    return frontend.named(tag)(f)


def split(x, like):
    """One array for each variable."""
    ends = np.cumsum([0, *(v.aval.size for v in like)]).tolist()
    return [x[a:b] for a, b in zip(ends, ends[1:])]


# Views. A value is a view of one contiguous run of wires.
def whole(wires, shape=None):
    p = Places(wires.runs)
    return p if shape is None else p.reshape(shape)


def copy(wires):
    """The same wires in a contiguous run. It has no gates."""
    if len(wires.runs) == 1 and len(wires.runs[0]) == 3 and (wires.runs[0][2] == 1 or wires.runs[0][1] == 1):
        return wires
    n = size(frontend.shape(Array(frontend.total(wires.runs), 1, wires)))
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
        return Wire(here(), frontend.merge(r for at in np.ndindex(*(n for n, _ in outer)) for r in slices(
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
    widths = [frontend.total(p.runs) // n for p in parts]
    if n * len(parts) <= LISTED:
        return Array(n, array(sum(widths)), join([Wire(p.scope, frontend.cut(p.runs, i * w, (i + 1) * w))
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


# Arithmetic.
def each(tag, f, shape, *args):
    """f on the matching entries of arrays that broadcast to one shape. A lone number is shared."""
    n = prod(shape)
    lone = [p.size == 1 for p in args]
    given = [wires(p.reshape(()) if one else align(p, shape)) for p, one in zip(args, lone)]
    if n == 1 or all(lone):
        assert n == 1
        return whole(named(tag, lambda *a: f(*(x[0] for x in a)))(*(Array(1, 1, w) for w in given)), shape)

    def body(*a):
        shared = join([x.wires for x, one in zip(a, lone) if one])

        def item(shared, _, x):
            shared, x = iter(shared), iter(x)
            return (), f(*(next(shared) if one else next(x) for one in lone))
        many = [x.wires for x, one in zip(a, lone) if not one]
        return scan_with(item, Array(sum(lone), 1, shared), (), beside(many, n))[1]
    return whole(named(tag, body)(*(Array(1 if one else n, 1, w) for w, one in zip(given, lone))).wires, shape)


def align(p, shape):
    return p.seen(np.broadcast_to(p.view, shape))


def fold(f, start, items):
    """Combine items in order, from a start."""
    return scan_with(lambda _, acc, x: (f(acc, x), ()), (), start, items)[0]


def dot(x, y):
    """Fused multiply-adds from zero, first entry first."""
    k = len(x)
    pairs = beside([x.wires, y.wires], k)
    return fold(lambda acc, xy: gate("ffma", xy[0], xy[1], acc), number(0.0), pairs)


def product(copies, m, k, n, left, right):
    """Each row of the left with each row of the right."""
    def rows(x, y):
        def row(y, _, x):
            return (), scan_with(lambda x, _, y: ((), dot(x, y)), x, (), Array(n, array(k), y.wires))[1]
        return scan_with(row, y, (), Array(m, array(k), x.wires))[1]

    def body(x, y):
        if copies == 1:
            return rows(x, y)
        return scan_with(lambda _, __, xy: ((), rows(xy[:m * k], xy[m * k:])), (), (), beside([x.wires, y.wires], copies))[1]
    return whole(named("matmul", body)(array_of(left), array_of(right)).wires)


def lookup(table, ids, updates=None):
    """In-range rows of a table. With updates, add them to their rows, in token order."""
    (n, width), tokens = table.shape, ids.size

    def step(match, acc, new):
        out = each("select", lambda t, a, b: gate("select", t, a, b), (width,), *map(whole, (match, new, acc.wires)))
        return array_of(out)

    def body(table, ids, *updates):
        table = beside([wires(count(n)), table.wires], n)

        def read(table, _, i):
            def look(i, acc, row):
                return step(gate("eq", i[0], row[0]), acc, row[1:].wires), ()
            return (), scan_with(look, i, table[0][1:], table)[0]

        def write(news, _, row):
            def add(key, acc, new):
                match = gate("eq", new[0], key[0])
                total = each("add", lambda a, b: gate("fadd", a, b), (width,), whole(acc.wires), whole(new[1:].wires))
                return step(match, acc, wires(total)), ()
            return (), scan_with(add, row[:1], row[1:], news)[0]
        if updates:
            return scan_with(write, beside([ids.wires, updates[0].wires], tokens), (), table)[1]
        return scan_with(read, table, (), Array(tokens, array(1), ids.wires))[1]
    given = [array_of(p) for p in ([table, ids] if updates is None else [table, ids, updates])]
    return whole(named("gather" if updates is None else "scatter_add", body)(*given).wires)


def count(n):
    """0, 1, ..., n - 1."""
    if n <= 1024:
        return whole(copy(join([gate("const", param=i) for i in range(n)])))
    nothing = Array(n, ("record", tuple, ()), Wire(None, ()))
    return whole(scan_with(lambda one, i, _: (gate("add", i, one), i), gate("const", param=1), gate("const", param=0),
                           nothing)[1].wires)


def argmax(x):
    """The first of the largest entries, along the last axis."""
    v = x.shape[-1]

    def row(_, __, x):
        def look(one, s, y):
            best, at, i = s
            ahead = gate("flt", best, y[0])
            return (gate("select", ahead, y[0], best), gate("select", ahead, i, at), gate("add", i, one)), ()
        start = x[0], gate("const", param=0), gate("const", param=1)
        return (), scan_with(look, gate("const", param=1), start, Array(v - 1, array(1), x[1:].wires))[0][1]
    return whole(named("argmax", lambda x: scan_with(row, (), (), Array(x.count // v, array(v), x.wires))[1])(
        array_of(x)).wires)


def reduce(tag, f, start, x, axes):
    kept = [i for i in range(x.ndim) if i not in axes]
    k = prod(x.shape[i] for i in axes)
    n = x.size // k

    def body(x):
        return scan_with(lambda _, __, row: ((), fold(lambda a, y: f(a, y[0]), number(start), Array(k, array(1), row.wires))),
                         (), (), Array(n, array(k), x.wires))[1]
    return whole(named(tag, body)(array_of(x.transpose((*kept, *axes)))).wires)


def concatenate(parts, axis):
    shape = list(parts[0].shape)
    shape[axis] = sum(p.shape[axis] for p in parts)
    outer = prod(shape[:axis])
    given = [wires(p) for p in parts]
    return whole(copy(join(given) if outer == 1 else beside(given, outer).wires), shape)


ENTRYWISE = {  # the call's name and its formula
    "neg": ("neg", lambda x: gate("fneg", x)),
    "max": ("max", lambda x, y: gate("fmax", x, y)),
    "add": ("add", lambda x, y: gate("fadd", x, y)),
    "add_any": ("add", lambda x, y: gate("fadd", x, y)),
    "sub": ("sub", lambda x, y: gate("fsub", x, y)),
    "mul": ("mul", lambda x, y: gate("fmul", x, y)),
    "div": ("div", lambda x, y: gate("fdiv", x, y)),
    "sqrt": ("sqrt", lambda x: gate("fsqrt", x)),
    "exp": ("exp", lambda x: gate("fexp", x)),
    "log": ("log", lambda x: gate("flog", x)),
    "tanh": ("tanh", lambda x: gate("ftanh", x)),
    "square": ("mul", lambda x: gate("fmul", x, x)),
    "gt": ("compare", lambda x, y: gate("flt", y, x)),
    "lt": ("compare", lambda x, y: gate("flt", x, y)),
}
POWERS = {
    2: lambda x: gate("fmul", x, x),
    3: lambda x: gate("fmul", gate("fmul", x, x), x),
}


def emit(graph, args):
    g = graph.jaxpr
    if g.effects or g.constvars:
        raise NotImplementedError("effects and captured arrays require explicit inputs")
    env = {v: reshape(a, v.aval.shape) for v, a in zip(g.invars, args, strict=True)}
    literals = {}

    def get(v):
        if not isinstance(v, Literal):
            return env[v]
        checked(v)
        if v.aval.shape or v.aval.dtype == np.bool_:
            raise NotImplementedError("pass literal arrays explicitly")
        key = v.aval.dtype, np.asarray(v.val, v.aval.dtype).tobytes()
        if key not in literals:
            if v.aval.dtype == np.int32 and v.val < 0:
                raise NotImplementedError("negative integers")
            literals[key] = whole(number(float(v.val)) if v.aval.dtype == np.float32 else gate("const", param=int(v.val)), ())
        return literals[key]

    for e in g.eqns:
        for v in e.outvars:
            checked(v)
        xs = [get(v) for v in e.invars]
        if e.primitive.name == "split":
            x, axis = solid(xs[0]), e.params["axis"]
            ends = np.cumsum([0, *e.params["sizes"]]).tolist()
            ys = [x.along(axis, a, b) for a, b in zip(ends, ends[1:])]
        elif e.primitive.name == "scan":
            ys = loop(e, xs)
        elif e.primitive.name == "jit":
            ys = emit(e.params["jaxpr"], xs)
        else:
            ys = [operation(e, xs)]
        for v, y in zip(e.outvars, ys, strict=True):
            env[v] = reshape(y, v.aval.shape)
    return [get(v) for v in g.outvars]


def loop(e, xs):
    p = e.params
    if not p["num_carry"] or not p["length"]:
        raise NotImplementedError("expected a scan with carry")
    n, s, c = p["length"], p["num_consts"], p["num_carry"]
    graph, state, items = p["jaxpr"], xs[s:s + c], xs[s + c:]
    if p["reverse"] and n > 1:
        items = [flip(x) for x in items]
    outs = graph.jaxpr.outvars[c:]

    def body(shared, state, item):
        got = emit(graph, [*map(whole, (a.wires for a in shared)), *map(whole, (a.wires for a in state)),
                           *(whole(a.wires) for a in split(item, graph.jaxpr.invars[s + c:]))])
        made = join([wires(y) for y in got[c:]])
        return tuple(map(array_of, got[:c])), Array(sum(v.aval.size for v in outs), 1, made)
    given = beside([wires(x) for x in items], n) if items else Array(n, array(0), Wire(here(), ()))
    last, made = scan_with(body, tuple(map(array_of, xs[:s])), tuple(map(array_of, state)), given)
    ys = [whole(a.wires) for a in last]
    if outs:
        rows, at = whole(made.wires, (n, -1)), 0
        for v in outs:
            y = rows.along(1, at, at + v.aval.size)
            ys.append(flip(y) if p["reverse"] and n > 1 else y)
            at += v.aval.size
    return ys


def operation(e, xs):
    op, p = e.primitive.name, e.params
    shapes, types = [v.aval.shape for v in e.invars], [v.aval.dtype for v in e.invars]
    out, shape = e.outvars[0].aval, e.outvars[0].aval.shape
    floats, ints = all(t == np.float32 for t in types), all(t == np.int32 for t in types)

    # Wiring.
    if op in ("stop_gradient", "copy", "reshape", "squeeze") and (op == "squeeze" or p.get("dimensions") is None):
        return xs[0]
    if op == "transpose":
        return xs[0].transpose(p["permutation"])
    if op == "broadcast_in_dim":
        wide = [1] * len(shape)
        for i, axis in enumerate(p["broadcast_dimensions"]):
            wide[axis] = shapes[0][i]
        return align(reshape(xs[0], wide), shape)
    if op == "slice" and p["strides"] in (None, (1,) * len(shape)):
        x = solid(xs[0])
        for axis, (a, b) in enumerate(zip(p["start_indices"], p["limit_indices"])):
            if b - a != shapes[0][axis]:
                x = solid(x.along(axis, a, b))
        return x
    if op == "concatenate":
        return concatenate(xs, p["dimension"])
    if op == "convert_element_type" and types[0] == out.dtype:
        return xs[0]

    # Flags, counts and tokens.
    if op == "iota" and p["dtype"] == np.int32:
        axis = p["dimension"]
        return align(count(shape[axis]).reshape([-1 if i == axis else 1 for i in range(len(shape))]), shape)
    if op == "add" and ints:
        return each("count", lambda x, y: gate("add", x, y), shape, *xs)
    if op in ("le", "eq") and ints:
        return each("compare", lambda x, y: gate(op, x, y), shape, *xs)
    if op == "convert_element_type" and types == [np.bool_] and out.dtype == np.float32:
        return each("convert", lambda t, a, b: gate("select", t, a, b), shape, xs[0], whole(number(1.0)), whole(number(0.0)))
    if op == "select_n" and types[0] == np.bool_ and types[1:] in ([np.int32] * 2, [np.float32] * 2):
        return each("select", lambda t, no, yes: gate("select", t, yes, no), shape, *xs)
    if op == "argmax" and floats and p["axes"] == (len(shapes[0]) - 1,) and out.dtype == np.int32 and shapes[0][-1] > 1:
        return argmax(xs[0])
    if op in ("gather", "scatter-add"):
        return indexed(e, xs)

    # Numbers.
    if not floats:
        raise NotImplementedError(f"unsupported operand types for {op}")
    if op == "dot_general":
        if p.get("precision") is not None:
            raise NotImplementedError("expected default reference dot precision")
        (m, k, n), copies, (left, right) = matrix(e)
        return product(copies, m, k, n, xs[0].transpose(left), xs[1].transpose(right))
    if op == "reduce_sum":
        return reduce("sum", lambda a, x: gate("fadd", a, x), 0.0, xs[0], p["axes"])
    if op == "reduce_max":
        return reduce("max", lambda a, x: gate("fmax", a, x), -float("inf"), xs[0], p["axes"])
    if op == "integer_pow" and p["y"] in POWERS:
        return each("pow", POWERS[p["y"]], shape, *xs)
    if op == "integer_pow" and p["y"] == -2:
        return each("pow", lambda x, one: gate("fdiv", one, gate("fmul", x, x)), shape, xs[0], whole(number(1.0)))
    if op in ENTRYWISE:
        return each(*ENTRYWISE[op], shape, *xs)
    raise NotImplementedError(f"unsupported JAX operation {op}")


def indexed(e, xs):
    """In-range row lookup and its transpose."""
    table, ids, *updates = xs
    p, (shape, idx) = e.params, [v.aval.shape for v in e.invars[:2]]
    if (len(shape) != 2 or idx[-1:] != (1,) or p["mode"].name != "PROMISE_IN_BOUNDS"
            or tuple(p["dimension_numbers"]) != ((len(idx) - 1,), (0,), (0,), (), ())
            or e.invars[0].aval.dtype != np.float32 or e.invars[1].aval.dtype != np.int32
            or updates and (e.invars[2].aval.shape != idx[:-1] + shape[1:] or e.invars[2].aval.dtype != np.float32)
            or not updates and p["slice_sizes"] != (1, shape[1])):
        raise NotImplementedError("expected in-bounds embedding rows")
    return lookup(table, ids, *updates)
