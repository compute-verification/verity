"""Inspect a tensor program without expanding its Boolean circuit."""

from collections import Counter
from functools import lru_cache
from math import prod
from operator import getitem

import torch
from torch.utils._pytree import keystr, tree_flatten_with_path, tree_leaves

from . import compiler, corpus, require
from .trace import capture


def analyze(step, *inputs, circuits=None, survey=False):
    """Return JSON-ready structural measurements. Example values are never saved."""
    graph = capture(step, *inputs)
    # Native backwards and recurrent kernels may update aliased tensors.
    # Rewrite the already differentiated program so every write is an edge.
    if mutable(graph):
        with torch.no_grad():
            graph = capture(torch.func.functionalize(graph), *inputs)
        require(not mutable(graph), "mutation of program inputs is unsupported")
    paths = [
        (keystr(path), isinstance(x, torch.Tensor) and x.requires_grad)
        for path, x in tree_flatten_with_path(inputs)[0]
    ]
    report = describe(graph, paths, circuits=circuits)
    if survey:
        info = compiler.survey(graph, inputs)
        report["holes"] = info.pop("holes")
        report["summary"].update(info, holes=len(report["holes"]))
    return report


def mutable(graph):
    return any(
        isinstance(n.target, torch._ops.OpOverload) and n.target._schema.is_mutable
        for n in graph.graph.nodes
    )


def describe(graph, paths, *, circuits=None):
    """Preserve operand order and multiplicity. Nodes are already topologically sorted."""
    names = iter(paths)
    rows = []
    for node in graph.graph.nodes:
        if node.op == "output":
            result = node.args[0]
            if hasattr(graph, "_out_spec"):
                result = graph._out_spec.unflatten(result)
            outputs = {
                keystr(path): x.name
                for path, x in tree_flatten_with_path(result)[0]
                if isinstance(x, torch.fx.Node)
            }
            continue
        if node.op == "placeholder":
            path, grad = next(names)
            rows.append(
                dict(id=node.name, input=path, requires_grad=grad, outputs=ports(node))
            )
        else:
            rows.append(operation(node, circuits))
    require(next(names, None) is None, "missing FX inputs")
    return dict(summary=summary(rows), nodes=rows, outputs=outputs)


def references(node):
    return [
        x.name
        for x in tree_leaves((node.args, node.kwargs))
        if isinstance(x, torch.fx.Node)
    ]


def ports(node):
    return [
        dict(
            shape=list(x.shape),
            dtype=str(x.dtype),
            bits=x.numel() * x.element_size() * 8,
        )
        for x in tree_leaves(node.meta.get("val"))
        if isinstance(x, torch.Tensor)
    ]


def product(node):
    """The dot-product part only, including the two matrix inputs of addmm."""
    if node.target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default):
        left, right = node.args[:2]
    elif node.target in (torch.ops.aten.addmm.default, torch.ops.aten.baddbmm.default):
        left, right = node.args[1:3]
    else:
        return None
    a, b = left.meta["val"], right.meta["val"]
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    return dict(shape=(m, k, n), copies=prod(a.shape[:-2]), dtype=str(a.dtype))


def operation(node, circuits):
    op = str(node.target)
    row = dict(id=node.name, op=op, inputs=references(node), outputs=ports(node))
    if node.target is getitem:
        row["port"] = node.args[1]
    matrix = product(node)
    if matrix:
        m, k, n = matrix["shape"]
        row.update(matrix=matrix, macs=matrix["copies"] * m * k * n)
        if circuits is not None and matrix["dtype"] in (
            "torch.float32",
            "torch.bfloat16",
        ):
            dtype = node.args[-1].meta["val"].dtype
            kernel = dot(circuits, dtype, k)
            row.update(
                dot_circuit=kernel["circuit"],
                dot_gates=matrix["copies"] * m * n * kernel["gates"],
            )
        return row

    # Report only relationships justified by the operator's semantics.
    name = op.split(".")[1] if op.startswith("aten.") else ""
    if name in {
        "sum",
        "mean",
        "amax",
        "amin",
        "prod",
        "linalg_vector_norm",
        "all",
        "any",
    }:
        x = node.args[0].meta["val"]
        y = node.meta["val"]
        if y.numel():
            row["reduction_width"] = x.numel() // y.numel()
    if name in {"add", "sub", "mul", "div", "where", "lerp", "pow", "expand"}:
        y = node.meta["val"]
        row["broadcast"] = {
            x.name: y.numel() // x.meta["val"].numel()
            for x in node.all_input_nodes
            if 0 < x.meta["val"].numel() < y.numel()
        }
    if name in {"native_layer_norm", "_softmax", "_log_softmax"}:
        x = node.args[0].meta["val"]
        row["reduction_width"] = (
            prod(node.args[1]) if name == "native_layer_norm" else x.shape[node.args[1]]
        )
    if name in {
        "embedding",
        "gather",
        "index",
        "index_select",
        "scatter",
        "scatter_add",
        "topk",
    }:
        row["indexed"] = True
    return row


def summary(rows):
    ops = [r for r in rows if "op" in r]
    matrices = [r for r in ops if "matrix" in r]
    return dict(
        calls=len(ops),
        matrix_calls=len(matrices),
        macs=sum(r["macs"] for r in matrices),
        priced_macs=sum(r["macs"] for r in matrices if "dot_gates" in r),
        dot_gates=sum(r["dot_gates"] for r in matrices if "dot_gates" in r)
        if any("dot_gates" in r for r in matrices)
        else None,
        widest_reduction=max((r.get("reduction_width", 0) for r in ops), default=0),
        largest_broadcast=max(
            (v for r in ops for v in r.get("broadcast", {}).values()), default=0
        ),
        indexed_calls=sum("indexed" in r for r in ops),
        operations=dict(Counter(r["op"] for r in ops)),
    )


@lru_cache(None)
def dot(root, dtype, k):
    compiler.imports()
    from verity.circuits import codec, count
    from verity.circuits.layout import resolve

    x = torch.zeros(1, k, dtype=dtype)
    program = compiler.derive(lambda a, b: a @ b.T, (x, x.clone()), theta=[1])
    weights = program.input_coll(1).refs
    require(
        all(
            resolve(program.circuit.root_scope, r) == k + i
            for i, r in enumerate(weights)
        ),
        "unexpected weight port",
    )
    cost = count.count(program)[codec.descriptor_id(program.root)]
    key = corpus.store_bytes(
        root, "circuits", b"".join(codec.descriptor_chunks(program))
    )
    return dict(circuit=key, gates=cost.gates, ands=cost.ands)


def glue(report, *targets):
    """Walk upstream from tensor IDs until the first matrix products or inputs.

    Shared paths are visited once, even when targets overlap. This is a
    syntactic tensor dependency, including all outputs of multi-result ops.
    """
    rows = {n["id"]: n for n in report["nodes"]}
    boundary, internal = set(), set()
    pending = list(targets)
    while pending:
        name = pending.pop()
        if name in boundary or name in internal:
            continue
        row = rows[name]
        if "matrix" in row or "input" in row:
            boundary.add(name)
        else:
            internal.add(name)
            pending.extend(row["inputs"])
    return dict(boundary=sorted(boundary), internal=sorted(internal))
