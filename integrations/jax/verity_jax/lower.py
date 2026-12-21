"""Lower closed Jaxprs directly into the shared Verity builder."""

from math import prod

import numpy as np
from jax.extend.core import Literal
from op_circuits.registry import prims as P
from op_circuits.registry import ref_prims as R

from verity.circuits import Program, bind
from verity.circuits.defs import CompositeDefinition
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import F32Neg
from verity.circuits.refs import Affine, Coll, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple, Value

from .structure import matrix

F = Value(32)


def tensor(v):
    if v.aval.dtype not in (np.float32, np.int32, np.bool_) or not v.aval.size:
        raise NotImplementedError(
            f"expected nonempty FP32, int32 or bool, got {v.aval}"
        )
    return Array(v.aval.size, Value(1) if v.aval.dtype == np.bool_ else F)


def definition(name, types, result, body):
    params = tuple((f"x{i}", t) for i, t in enumerate(types))
    return bind(
        CompositeDefinition(
            f"Derived[Jax{name}]",
            1,
            (),
            lambda _: (params, result),
            lambda builder, _, *args: body(builder, *args),
            register=False,
        )
    )


def program(graph, theta):
    g = graph.jaxpr
    if any(i < 0 or i >= len(g.invars) for i in theta):
        raise ValueError("theta indexes flat inputs")

    def body(builder, *args):
        return tuple_of(*emit(builder, graph, args, "root"))

    fn = definition("Root", map(tensor, g.invars), Tuple(*map(tensor, g.outvars)), body)
    result = Program(fn, theta=[f"x{i}" for i in theta])
    return result


def emit(builder, graph, args, path):
    g = graph.jaxpr
    if g.effects or g.constvars:
        raise NotImplementedError("effects and captured arrays require explicit inputs")
    env = dict(zip(g.invars, args, strict=True))
    literals = {}

    def get(v):
        if not isinstance(v, Literal):
            return env[v]
        if v.aval.shape or v.aval.dtype == np.bool_:
            raise NotImplementedError("pass literal arrays explicitly")
        bits = int(np.asarray(v.val, dtype=v.aval.dtype).view(np.uint32))
        if bits not in literals:
            literals[bits] = builder.call(const(32, bits)).reshape(tensor(v))
        return literals[bits]

    for i, e in enumerate(g.eqns):
        site = f"{path}_{i}"
        xs = [get(v) for v in e.invars]
        if e.primitive.name == "split":
            axis = e.params["axis"]
            shape = e.invars[0].aval.shape
            widths = [int(d) * prod(shape[axis + 1 :]) for d in e.params["sizes"]]
            outer = prod(shape[:axis])
            if min(widths) <= 0:
                raise NotImplementedError(
                    "split requires too many runs or an empty result"
                )
            source = affine(builder, xs[0], site)
            ys = []
            offset = 0
            for width in widths:
                refs = strided_view(
                    source, offset, width, sum(widths), 1, outer * width
                )
                ys.append(Coll(Array(outer * width, F), refs))
                offset += width
        elif e.primitive.name == "scan":
            ys = scan(builder, e, xs, site)
        elif e.primitive.name == "jit":
            ys = emit(builder, e.params["jaxpr"], xs, site)
        else:
            ys = [operation(builder, e, xs, site)]
        for v, y in zip(e.outvars, ys, strict=True):
            env[v] = y.reshape(tensor(v))
    return [get(v) for v in g.outvars]


def scan(builder, e, xs, site):
    p = e.params
    if not p["num_carry"] or not p["length"]:
        raise NotImplementedError("expected a scan with carry")
    n, s, c = p["length"], p["num_consts"], p["num_carry"]

    def ordered(x):
        if not p["reverse"] or n == 1:
            return x
        if n > 65536:
            raise NotImplementedError("too many reverse scan segments")
        width = x.type.elem.leaves
        return Coll(
            x.type,
            concat(
                [x.refs.slice(i * width, (i + 1) * width) for i in reversed(range(n))]
            ),
        )

    shared = xs[:s]
    init = tuple_of(*xs[s : s + c])
    graph = p["jaxpr"]
    g = graph.jaxpr
    elements = list(map(tensor, g.invars[s + c :]))
    sequences = [
        ordered(x.reshape(Array(n, t)))
        for x, t in zip(xs[s + c :], elements, strict=True)
    ]
    outputs = list(map(tensor, g.outvars[c:]))

    def step(b, carry, *args):
        inputs = [
            *args[len(elements) :],
            *(carry[i] for i in range(c)),
            *args[: len(elements)],
        ]
        values = emit(b, graph, inputs, site)
        return tuple_of(tuple_of(*values[:c]), tuple_of(*values[c:]))

    fn = definition(
        site,
        [init.type, *elements, *(x.type for x in shared)],
        Tuple(init.type, Tuple(*outputs)),
        step,
    )
    carry, ys = builder.scan(fn, init, sequences, shared, n=n)
    result = [carry[i] for i in range(c)]
    offset = 0
    for t in outputs:
        result.append(
            Coll(
                Array(n, t),
                strided_view(
                    ys,
                    offset,
                    t.leaves,
                    sum(o.leaves for o in outputs),
                    1,
                    n * t.leaves,
                ),
            )
        )

        offset += t.leaves
    return result[:c] + [ordered(x) for x in result[c:]]


def affine(b, x, site):
    """Give a composed view one reference origin before applying a further stride."""
    if isinstance(x.refs, Affine):
        return x
    return b.call(definition(site + "_wire", [x.type], x.type, lambda _, a: a), x)


def permute(b, x, shape, target, axes, site):
    """Move one axis to the front per batch. A wire-only callee costs zero gates."""
    elem = x.type.elem
    order = [axis for axis, d in zip(axes, shape, strict=True) if d != 1]
    for axis in reversed(range(len(target))):
        if target[axis] == 1:
            continue
        mapped = order.index(axis) if axis in order else None
        rest = order.copy()
        if mapped is not None:
            rest.pop(mapped)
        block = Array(prod(target[i] for i in rest), elem)
        if mapped is None:
            t = block
        else:
            t = elem
            for i in reversed(order):
                t = Array(target[i], t)
            block = elem
            for i in reversed(rest):
                block = Array(target[i], block)
        fn = definition(f"{site}_axis{axis}", [block], block, lambda _, a: a)
        x = b.batch(fn, x.reshape(t), axes=(mapped,), n=target[axis])
        order = [axis, *rest]
    return x.reshape(Array(prod(target), elem))


def view(b, site, x, shape, target, axes):
    """Reshape by changing references only. Collapse adjacent contiguous dimensions."""
    strides = [0] * len(target)
    for i, axis in enumerate(axes):
        if shape[i] != 1:
            strides[axis] = prod(shape[i + 1 :])
    dims = []
    for d, s in zip(target, strides, strict=True):
        if d == 1:
            continue
        if dims and dims[-1][1] == d * s:
            d *= dims.pop()[0]
        dims.append((d, s))
    if not dims or (len(dims) == 1 and dims[0][1] == 1):
        return x
    inner, step = dims.pop()
    outer, jump = dims.pop() if dims else (1, 0)

    if prod(d for d, _ in dims) > 256 or (
        not isinstance(x.refs, Affine) and prod(target) > 65536
    ):
        return permute(b, x, shape, target, axes, site)
    parts = [
        strided_view(
            x,
            sum(i * s for i, (_, s) in zip(index, dims)),
            inner,
            jump,
            step,
            inner * outer,
        )
        for index in np.ndindex(*(d for d, _ in dims))
    ]
    return Coll(Array(prod(target), x.type.elem), concat(parts))


def indices(b, n):
    if n > 1024:

        def increment(inner, i):
            j = inner.call(P.I32Add, i, inner.call(const(32, 1)))
            return tuple_of(j, i)

        step = definition("Iota", [F], Tuple(F, F), increment)
        return b.scan(step, b.call(const(32, 0)), n=n)[1]
    return Coll(Array(n, F), concat([b.call(const(32, i)).refs for i in range(n)]))


def indexed(b, e, xs, site):
    """In-range row lookup and its transpose. Repeated updates fold in token order."""
    table, ids, *updates = xs
    p = e.params
    shape, idx = [v.aval.shape for v in e.invars[:2]]
    scatter = bool(updates)
    d = p["dimension_numbers"]
    if (
        len(shape) != 2
        or idx[-1:] != (1,)
        or tuple(d) != ((len(idx) - 1,), (0,), (0,), (), ())
        or p["mode"].name != "PROMISE_IN_BOUNDS"
        or e.invars[0].aval.dtype != np.float32
        or e.invars[1].aval.dtype != np.int32
        or (
            scatter
            and (
                e.invars[2].aval.shape != idx[:-1] + shape[1:]
                or e.invars[2].aval.dtype != np.float32
            )
        )
        or (not scatter and p["slice_sizes"] != (1, shape[1]))
    ):
        raise NotImplementedError("expected in-bounds embedding rows")
    n, width = shape
    tokens = prod(idx)
    row = Array(width, F)
    tab = table.reshape(Array(n, row))
    keys = indices(b, n)

    def fold(inner, acc, i, v, key):
        match = inner.call(P.I32Eq, i, key)
        if scatter:
            v = inner.batch(P.F32Add, acc, v, axes=(0, 0))
        y = inner.batch(P.SelectF32, match, v, acc, axes=(None, 0, 0))
        return tuple_of(y, match)

    step = definition(site + "_row", [row, F, row, F], Tuple(row, Value(1)), fold)

    def lookup(inner, key, initial, keys, rows):
        return inner.scan(step, initial, [keys, rows], [key])[0]

    size = tokens if scatter else n
    fn = definition(site, [F, row, Array(size, F), Array(size, row)], row, lookup)
    if scatter:
        return b.batch(
            fn,
            keys,
            tab,
            ids,
            updates[0].reshape(Array(tokens, row)),
            axes=(0, 0, None, None),
        )
    return b.batch(fn, ids, tab[0], keys, tab, axes=(0, None, None, None))


def operation(b, e, xs, site):
    op = e.primitive.name
    p = e.params
    shapes = [v.aval.shape for v in e.invars]
    shape = e.outvars[0].aval.shape
    if (
        op == "convert_element_type"
        and e.invars[0].aval.dtype == e.outvars[0].aval.dtype
    ):
        return xs[0]

    def broadcast():
        return [
            view(b, f"{site}_{i}", x, s, shape, range(len(shape) - len(s), len(shape)))
            for i, (x, s) in enumerate(zip(xs, shapes, strict=True))
        ]

    types = [v.aval.dtype for v in e.invars]
    if op == "add" and types == [np.int32, np.int32] and not shape:
        return b.batch(P.I32Add, *xs, axes=(0, 0))
    if (
        op == "argmax"
        and types == [np.float32]
        and p["axes"] == (len(shapes[0]) - 1,)
        and e.outvars[0].aval.dtype == np.int32
    ):
        width = shapes[0][-1]
        if not 2 <= width < 2**31:
            raise NotImplementedError("expected at least two logits and int32 indices")
        kernel = bind(R.ArgmaxRef, V=width, DT="f32")
        return b.batch(
            kernel, xs[0].reshape(Array(prod(shape), Array(width, F))), axes=(0,)
        )
    if op in ("gt", "lt") and types == [np.float32, np.float32]:
        args = broadcast()
        if op == "lt":
            args.reverse()
        return b.batch(R.F32GtStrict, *args, axes=(0, 0))
    if op in ("gather", "scatter-add"):
        return indexed(b, e, xs, site)
    if (
        op == "slice"
        and len(shape) == 2
        and p["strides"] in (None, (1, 1))
        and shape[0] == shapes[0][0]
    ):
        return Coll(
            tensor(e.outvars[0]),
            strided_view(
                affine(b, xs[0], site),
                p["start_indices"][1],
                shape[1],
                shapes[0][1],
                1,
                prod(shape),
            ),
        )
    if op == "iota" and p["dtype"] == np.int32:
        axis = p["dimension"]
        return view(b, site, indices(b, shape[axis]), (shape[axis],), shape, [axis])
    if op in ("le", "eq") and types == [np.int32, np.int32]:
        args = broadcast()
        return b.batch(P.I32Eq if op == "eq" else P.I32Le, *args, axes=(0, 0))
    if (
        op == "convert_element_type"
        and types == [np.bool_]
        and e.outvars[0].aval.dtype == np.float32
    ):
        return b.batch(
            P.SelectF32,
            xs[0],
            b.call(const(32, 0x3F800000)),
            b.call(const(32, 0)),
            axes=(0, None, None),
        )
    if op == "select_n" and types in (
        [np.bool_, np.int32, np.int32],
        [np.bool_, np.float32, np.float32],
    ):
        return b.batch(
            P.SelectI32 if types[1] == np.int32 else P.SelectF32,
            xs[0],
            xs[2],
            xs[1],
            axes=(0, 0, 0),
        )
    if op not in (
        "broadcast_in_dim",
        "transpose",
        "reshape",
        "copy",
        "stop_gradient",
        "squeeze",
        "concatenate",
    ) and any(t != np.float32 for t in types):
        raise NotImplementedError(f"unsupported operand types for {op}")
    if op == "concatenate":
        axis = p["dimension"]
        outer = prod(shape[:axis])
        widths = [prod(s[axis:]) for s in shapes]
        if outer * len(xs) > 256:
            elem = xs[0].type.elem
            blocks = [Array(w, elem) for w in widths]
            result = Array(sum(widths), elem)
            fn = definition(
                site,
                blocks,
                result,
                lambda _, *parts: Coll(result, concat([x.refs for x in parts])),
            )
            return b.batch(
                fn,
                *(x.reshape(Array(outer, t)) for x, t in zip(xs, blocks, strict=True)),
                axes=(0,) * len(xs),
            )
        return Coll(
            tensor(e.outvars[0]),
            concat(
                [
                    x.refs.slice(i * w, (i + 1) * w)
                    for i in range(outer)
                    for x, w in zip(xs, widths, strict=True)
                ]
            ),
        )
    if op == "integer_pow" and p["y"] in (-2, 3):
        square = b.batch(P.F32Mul, xs[0], xs[0], axes=(0, 0))
        if p["y"] == 3:
            return b.batch(P.F32Mul, square, xs[0], axes=(0, 0))
        one = b.call(const(32, 0x3F800000))
        return b.batch(P.F32Div, one, square, axes=(None, 0))
    if (
        op in ("stop_gradient", "copy", "reshape", "squeeze")
        and p.get("dimensions") is None
    ):
        return xs[0]
    if op == "transpose":
        perm = p["permutation"]
        return view(
            b, site, xs[0], shapes[0], shape, [perm.index(i) for i in range(len(perm))]
        )
    if op == "broadcast_in_dim":
        return view(b, site, xs[0], shapes[0], shape, p["broadcast_dimensions"])
    if op == "dot_general":
        (m, k, n), copies, orders = matrix(e)
        if p.get("precision") is not None:
            raise NotImplementedError("expected default reference dot precision")

        def rows(i, x, s, order, size):
            u = view(
                b,
                f"{site}_{i}",
                x,
                s,
                tuple(s[i] for i in order),
                [order.index(i) for i in range(len(order))],
            )
            return u.reshape(Array(copies, Array(size, Array(k, F))))

        left, right = (
            rows(i, x, s, o, r)
            for i, (x, s, o, r) in enumerate(
                zip(xs, shapes, orders, (m, n), strict=True)
            )
        )
        if k <= 256:
            kernel = bind(R.LinearRef, K=k, N=n, DT="f32", BIAS=False)
        else:
            row = Array(k, F)

            def fma(inner, acc, x, w):
                y = inner.call(P.F32Fma, x, w, acc)
                return tuple_of(y, y)

            fold = definition("DotStep", [F, F, F], Tuple(F, F), fma)

            def dot(inner, x, w):
                return inner.scan(fold, inner.call(const(32, 0)), [x, w])[0]

            scalar = definition(site + "_dot", [row, row], F, dot)
            kernel = definition(
                site + "_linear",
                [row, Array(n, row)],
                Array(n, F),
                lambda inner, x, w: inner.batch(scalar, x, w, axes=(None, 0)),
            )

        def multiply(builder, x, w):
            return builder.batch(kernel, x, w, axes=(0, None))

        if copies == 1:
            return multiply(b, left[0], right[0])
        fn = definition(
            site, [left.type.elem, right.type.elem], Array(m, Array(n, F)), multiply
        )
        return b.batch(fn, left, right, axes=(0, 0))
    if op in ("reduce_sum", "reduce_max"):
        axes = p["axes"]
        order = [i for i in range(len(shapes[0])) if i not in axes] + list(axes)
        target = tuple(shapes[0][i] for i in order)
        x = view(
            b,
            site,
            xs[0],
            shapes[0],
            target,
            [order.index(i) for i in range(len(order))],
        )
        k = prod(shapes[0][i] for i in axes)

        def total(builder, row):
            acc = builder.call(const(32, 0 if op == "reduce_sum" else 0xFF800000))

            def combine(inner, a, x):
                y = inner.call(P.F32Add if op == "reduce_sum" else R.F32MaxRef, a, x)
                return tuple_of(y, y)

            step = definition(site + "_fold", [F, F], Tuple(F, F), combine)
            return builder.scan(step, acc, [row])[0]

        fn = definition(site, [Array(k, F)], F, total)
        return b.batch(fn, x.reshape(Array(prod(shape), Array(k, F))), axes=(0,))
    rules = {
        "neg": F32Neg,
        "max": R.F32MaxRef,
        "add": P.F32Add,
        "add_any": P.F32Add,
        "sub": R.F32Sub,
        "mul": P.F32Mul,
        "div": P.F32Div,
        "sqrt": R.F32Sqrt,
        "exp": R.F32ExpRn,
        "log": R.F32LogRn,
        "tanh": R.F32TanhRn,
    }
    if op == "square" or (op == "integer_pow" and p["y"] == 2):
        return b.batch(P.F32Mul, xs[0], xs[0], axes=(0, 0))
    if op in rules:
        args = broadcast()
        return b.batch(rules[op], *args, axes=(0,) * len(args))
    raise NotImplementedError(f"{site}: unsupported JAX primitive {op}")
