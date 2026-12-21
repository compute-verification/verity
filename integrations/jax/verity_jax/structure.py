"""Jaxpr sites and dynamic multiplicity, without unrolling loops or printing literals."""

from collections import Counter
from math import prod

from jax.extend.core import Literal


def port(var):
    a = var.aval
    return dict(
        shape=list(a.shape), dtype=str(a.dtype), bits=a.size * a.dtype.itemsize * 8
    )


def describe(graph):
    rows = []

    def visit(closed, scope, repeats):
        g = closed.jaxpr
        ids = {v: f"{scope}in{i}" for i, v in enumerate(g.invars)}
        ids.update({v: f"{scope}constant{i}" for i, v in enumerate(g.constvars)})

        def ref(v):
            return None if isinstance(v, Literal) else ids[v]

        for i, e in enumerate(g.eqns):
            name = f"{scope}{i}"
            op = e.primitive.name
            p = e.params
            inputs = [ref(v) for v in e.invars]
            out = [f"{name}.{j}" for j in range(len(e.outvars))]
            ids.update(zip(e.outvars, out, strict=True))
            row = dict(
                id=name,
                op=op,
                repeats=repeats,
                inputs=inputs,
                outputs=[
                    dict(id=k, **port(v)) for k, v in zip(out, e.outvars, strict=True)
                ],
            )
            rows.append(row)
            if op == "dot_general":
                (m, k, n), copies, _ = matrix(e)
                row.update(
                    matrix=dict(shape=(m, k, n), copies=copies),
                    macs=m * k * n * copies * repeats,
                )
            elif op == "broadcast_in_dim":
                row["broadcast_axes"] = list(map(int, p["broadcast_dimensions"]))
                if e.invars[0].aval.size:
                    row["broadcast"] = e.outvars[0].aval.size // e.invars[0].aval.size
            elif op in (
                "add",
                "sub",
                "mul",
                "div",
                "max",
                "min",
                "select_n",
                "eq",
                "lt",
                "gt",
                "ge",
                "le",
            ):
                size = e.outvars[0].aval.size
                row["broadcast_uses"] = {
                    ref(v): size // v.aval.size
                    for v in e.invars
                    if ref(v) is not None and 0 < v.aval.size < size
                }
            elif op.startswith("reduce_") and "axes" in p:
                row["reduction_width"] = prod(
                    e.invars[0].aval.shape[j] for j in p["axes"]
                )
            elif op in ("scan", "jit"):
                if op == "scan":
                    row.update(
                        length=p["length"],
                        carry=p["num_carry"],
                        shared=p["num_consts"],
                        reverse=p["reverse"],
                    )
                row["body"] = visit(
                    p["jaxpr"], name + "/", repeats * row.get("length", 1)
                )
            elif op in ("cond", "while") or any(
                hasattr(v, "jaxpr") for v in p.values()
            ):
                raise NotImplementedError(f"unknown execution multiplicity for {op}")
        return dict(
            inputs=[dict(id=ids[v], **port(v)) for v in g.invars],
            constants=[dict(id=ids[v], **port(v)) for v in g.constvars],
            outputs=[ref(v) for v in g.outvars],
        )

    interface = visit(graph, "", 1)
    calls = Counter()
    for row in rows:
        if "body" not in row:
            calls[row["op"]] += row["repeats"]
    return dict(
        **interface,
        nodes=rows,
        summary=dict(
            sites=len(rows),
            calls=sum(calls.values()),
            operations=dict(calls),
            matrix_calls=calls["dot_general"],
            macs=sum(r.get("macs", 0) for r in rows),
        ),
    )


def matrix(e):
    """View each operand as batch, free indices, contraction indices."""
    (left, right), (a, b) = e.params["dimension_numbers"]
    orders = []
    sizes = []
    for var, axes, contract in zip(e.invars, (a, b), (left, right), strict=True):
        shape = var.aval.shape
        free = [i for i in range(len(shape)) if i not in (*axes, *contract)]
        orders.append([*axes, *free, *contract])
        sizes.append(prod(shape[i] for i in free))
    s = e.invars[0].aval.shape
    return (sizes[0], prod(s[i] for i in left), sizes[1]), prod(s[i] for i in a), orders


def glue(report, *targets):
    """Stop at matrix outputs, scan boundaries and inputs. Inline transparent jit calls."""
    return glue_query(report)(*targets)


def glue_query(report):
    """Index a saved graph once for many queries on different matrix operands."""
    producers = {}
    aliases = {}
    for row in report["nodes"]:
        for output in row["outputs"]:
            producers[output["id"]] = row
        if row["op"] == "jit":
            body = row["body"]
            for arg, source in zip(body["inputs"], row["inputs"], strict=True):
                aliases[arg["id"]] = source
            for out, source in zip(row["outputs"], body["outputs"], strict=True):
                aliases[out["id"]] = source

    def query(*targets):
        boundary, internal = set(), set()
        pending = list(targets)
        while pending:
            key = pending.pop()
            if key is None or key in internal or key in boundary:
                continue
            if key in aliases:
                pending.append(aliases[key])
                continue
            row = producers.get(key)
            if row is None or row["op"] in ("dot_general", "scan"):
                boundary.add(key)
            else:
                internal.add(key)
                pending.extend(row["inputs"])
        return dict(boundary=sorted(boundary), internal=sorted(internal))

    return query
