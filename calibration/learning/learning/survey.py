"""One row per saved learning construction. No model execution or gate expansion."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import corpus, require


def costs(program, macs):
    """Price sequential FP32 dot FMAs only. Preserve the glue histogram for regrouping."""
    from verity.circuits import codec, count
    from verity.circuits.defs import PrimitiveDefinition
    from verity.circuits.parts import n_members

    prices = count.count(program)

    memo = {}

    def visit(fn, inside):
        key = id(fn), inside
        if key in memo:
            return memo[key]
        name = codec.descriptor_id(fn)
        if isinstance(fn, PrimitiveDefinition):
            if inside and name == "F32Fma_v1":
                return Counter(mac=1)
            return (
                Counter({name: prices[name].gates}) if prices[name].gates else Counter()
            )
        parts = Counter()
        for node in fn.body.nodes:
            part = visit(
                node.fn,
                inside or name.startswith(("DotRef_v1{", "Derived[JaxDotStep]")),
            )
            for op, value in part.items():
                parts[op] += n_members(node) * value
        memo[key] = parts
        return parts

    parts = visit(program.root, False).copy()
    measured = parts.pop("mac", 0)
    require(measured == macs, "dot FMA count differs from Jaxpr MACs")
    work = measured * prices["F32Fma_v1"].gates if measured else 0
    total = prices[codec.descriptor_id(program.root)].gates
    require(work + sum(parts.values()) == total, "incomplete Boolean accounting")
    return dict(
        gates=total,
        mac_gates=work,
        glue_gates=total - work,
        glue_fraction=(total - work) / total if total else None,
        glue_by_primitive=dict(parts.most_common()),
    )


def topology(report):
    """Static matrix input cones, stopping at the previous dots and scan boundaries."""
    from verity_jax.structure import glue_query

    glue = glue_query(report)

    rows = report["nodes"]
    hits = Counter()
    sizes = []
    for node in rows:
        if "matrix" in node:
            cone = glue(*node["inputs"])
            hits.update(cone["internal"])
            sizes.append(len(cone["internal"]))
    return dict(
        matrix_sites=len(sizes),
        largest_glue_cone=max(sizes, default=0),
        max_matrix_consumers=max(hits.values(), default=0),
        max_reduction=max((n.get("reduction_width", 0) for n in rows), default=0),
        max_broadcast=max(
            (
                max(n.get("broadcast", 0), *n.get("broadcast_uses", {}).values(), 0)
                for n in rows
            ),
            default=0,
        ),
    )


def records(root):
    with (root / "evaluations.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            require(
                row.get("frontend") == "jax" and "graph" in row,
                "expected a structure catalog",
            )
            graph = corpus.read(root, "jaxprs", row["graph"])
            require(graph["summary"]["macs"] == row["macs"], "wrong graph")
            if "circuit" in row and "glue_by_primitive" not in row:
                from verity.circuits.restrict import program

                result = costs(
                    program(corpus.read_bytes(root, "circuits", row["circuit"])),
                    row["macs"],
                )
                require(result["gates"] == row["gates"], "wrong circuit")
                row.update(result)
            yield {**row, **topology(graph)}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    for root in parser.parse_args(argv).roots:
        for row in records(root):
            print(json.dumps(row, allow_nan=False), flush=True)
