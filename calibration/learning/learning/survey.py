"""One row per saved learning construction. No model execution or gate expansion."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import corpus, require


def costs(program, macs):
    """Boolean gates of a translated program, by operation. Matrix products are the fused multiply-adds."""
    from verity_program.count import measure, price

    gates, calls = measure(*program)
    require(gates["ffma"] == macs, "dot FMA count differs from Jaxpr MACs")
    parts = price(gates)
    total, work = sum(parts.values()), parts.pop("F32Fma_v1", 0)
    return dict(
        gates=total,
        mac_gates=work,
        glue_gates=total - work,
        glue_fraction=(total - work) / total if total else None,
        glue_by_primitive=dict(parts.most_common()),
        gates_by_call={
            name: sum(price(inside).values())
            for name, (_, inside) in sorted(calls.items())
        },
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
            yield {**row, **topology(graph)}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    for root in parser.parse_args(argv).roots:
        for row in records(root):
            print(json.dumps(row, allow_nan=False), flush=True)
