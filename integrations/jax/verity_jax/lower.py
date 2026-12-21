"""Lower closed FP32 Jaxprs directly into the shared Verity builder."""

from math import prod

import numpy as np
from jax.extend.core import Literal
from op_circuits.registry import prims as P
from op_circuits.registry import ref_prims as R

from verity.circuits import Program, bind
from verity.circuits.defs import CompositeDefinition
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import F32Neg
from verity.circuits.refs import Coll, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple, Value

from .structure import matrix

F = Value(32)


def tensor(v):
    if v.aval.dtype != np.float32 or not v.aval.size:
        raise NotImplementedError(f"expected nonempty FP32, got {v.aval}")
    return Array(v.aval.size, F)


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
        if v.aval.shape:
            raise NotImplementedError("pass literal arrays explicitly")
        bits = int(np.float32(v.val).view(np.uint32))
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
            if min(widths) <= 0 or outer * len(widths) > 65536:
                raise NotImplementedError(
                    "split requires too many runs or an empty result"
                )
            ys = []
            offset = 0
            for width in widths:
                refs = strided_view(xs[0], offset, width, sum(widths), 1, outer * width)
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
    if p["reverse"] or not p["num_carry"] or not p["length"]:
        raise NotImplementedError("expected a forward scan with carry")
    n, s, c = p["length"], p["num_consts"], p["num_carry"]
    shared = xs[:s]
    init = tuple_of(*xs[s : s + c])
    graph = p["jaxpr"]
    g = graph.jaxpr
    elements = list(map(tensor, g.invars[s + c :]))
    sequences = [
        x.reshape(Array(n, t)) for x, t in zip(xs[s + c :], elements, strict=True)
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
    return result


def view(x, shape, target, axes):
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
    from verity.circuits.refs import Affine

    if prod(d for d, _ in dims) > 65536 or (
        not isinstance(x.refs, Affine) and prod(target) > 65536
    ):
        raise NotImplementedError("view requires too many explicit references")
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
    return Coll(Array(prod(target), F), concat(parts))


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
    if op == "concatenate":
        axis = p["dimension"]
        outer = prod(shape[:axis])
        if outer * len(xs) > 65536:
            raise NotImplementedError("concatenation requires too many reference runs")
        widths = [prod(s[axis:]) for s in shapes]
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
        return view(xs[0], shapes[0], shape, [perm.index(i) for i in range(len(perm))])
    if op == "broadcast_in_dim":
        return view(xs[0], shapes[0], shape, p["broadcast_dimensions"])
    if op == "dot_general":
        (m, k, n), copies, orders = matrix(e)
        if p.get("precision") is not None or k > 65536:
            raise NotImplementedError(
                "expected default reference dot precision and K <= 65536"
            )

        def rows(x, s, order, size):
            u = view(
                x,
                s,
                tuple(s[i] for i in order),
                [order.index(i) for i in range(len(order))],
            )
            return u.reshape(Array(copies, Array(size, Array(k, F))))

        left, right = (
            rows(x, s, o, r)
            for x, s, o, r in zip(xs, shapes, orders, (m, n), strict=True)
        )
        kernel = bind(R.LinearRef, K=k, N=n, DT="f32", BIAS=False)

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
        x = view(xs[0], shapes[0], target, [order.index(i) for i in range(len(order))])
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
        args = [
            view(x, s, shape, range(len(shape) - len(s), len(shape)))
            for x, s in zip(xs, shapes, strict=True)
        ]
        return b.batch(rules[op], *args, axes=(0,) * len(args))
    raise NotImplementedError(f"{site}: unsupported JAX primitive {op}")
