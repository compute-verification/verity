"""Measure the saved circuits' structural properties and set them beside calibration/slowdown's, which come from shapes.

    uv run verity bench circuit_properties [--models NAME,...] [--out DIR]

For the matrix product with 32 inputs and 4 outputs and for one layer of each configuration in `references.configs()`, this
measures the products of `references.GEMM_PRODUCTS`. Beside each layer's a_out, a_in and number of products: the slowdown
calculator's `fanout`, `fanin` and active layer products, as recorded for the model in calibration/slowdown/data/models.toml
when it has a row, and as `derived_fanout` and `derived_fanin` derive them from the layer's own matrices. It also counts the
products that a cut splits: between the circuit's own steps, and at half its gates. Writes DIR/properties.json (DIR defaults
to $OUT) and prints one line per circuit. With DIR, a run of every configuration or of one writes the metric
(`write_metric`) and prints its line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "slowdown"), str(HERE.parents[1] / "integrations/program")]

from circuit_properties import references as R  # noqa: E402
from verity_program import kernels  # noqa: E402
from verity_program.products import measure  # noqa: E402


def slowdown_shapes(name: str, c: R.Config) -> dict:
    from slowdown import instances as I
    from slowdown.params import Registry
    out_width = c.heads * c.head
    own = I.Model(name, 0, 0, c.width, c.layers, c.vocab, 0, 0, matrices={
        "attention": tuple(I.Matrix(n, a, b, c.layers, c.layers) for n, a, b in
                           (("q", c.width, out_width), ("k", c.width, c.kv_heads * c.head),
                            ("v", c.width, c.kv_heads * c.head), ("o", out_width, c.width))),
        "dense": tuple(I.Matrix(n, a, b, c.layers, c.layers) for n, a, b in
                       (("gate", c.width, c.inner), ("up", c.width, c.inner), ("down", c.inner, c.width)))})
    out = {"config": {"fanout": I.derived_fanout(own), "fanin": I.derived_fanin(own),
                      "layer_products": own.active(I.LAYERED) / c.layers}}
    reg = Registry.load()
    if name in reg.names("model"):
        m = I.model(reg, name)
        out["models.toml"] = {"fanout": m.fanout, "fanin": m.fanin, "derived_fanout": I.derived_fanout(m),
                              "derived_fanin": I.derived_fanin(m), "layer_products": m.active(I.LAYERED) / m.layers}
    return out


def row(name: str, shapes: dict | None = None) -> dict:
    start = time.time()
    m = measure(*kernels.load(name), R.GEMM_PRODUCTS)
    out = {"circuit": name, **m, "seconds": round(time.time() - start, 2)}
    if shapes is not None:
        out["rho"] = shapes
        out["agrees"] = {src: {"a_out": m["a_out"] == r["fanout"], "a_in": m["a_in"] == r["fanin"],
                               "products": m["products"] == r["layer_products"],
                               **({"derived_a_out": m["a_out"] == r["derived_fanout"],
                                   "derived_a_in": m["a_in"] == r["derived_fanin"]} if "derived_fanout" in r else {})}
                         for src, r in shapes.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    configs = R.configs()
    names = list(configs)
    ap.add_argument("--models", default=",".join(names))
    ap.add_argument("--out", default=os.environ.get("OUT"))
    a = ap.parse_args()
    rows = []
    for name in ["gemm", *a.models.split(",")]:
        r = row(name, None if name == "gemm" else slowdown_shapes(name, configs[name]))
        rows.append(r | ({} if name == "gemm" else {"model": configs[name].model, "source": configs[name].source}))
        print(json.dumps({k: v for k, v in r.items() if k != "rho"}), flush=True)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "properties.json").write_text(json.dumps(rows, indent=1) + "\n")
        if a.models == ",".join(names):
            write_metric(a.out, rows)
        elif a.models in names:
            write_metric(a.out, rows, configs[a.models].model)
    return 0


#: the metric's id (`metrics.toml` beside this file), whose row gives the unit it is written in
METRIC = "training/smallest-product-subcircuit"


def write_metric(out: str, rows: list[dict], model: str | None = None) -> None:
    """The run's `Result`: s_×, the least over the circuits of `rows` (the Boolean GEMM and each configuration's layer),
    under `METRIC` in its row's unit, an exact count on the circuits it builds, at every configuration or the one
    `model`."""
    import tomllib

    from verity_measure import result as R

    rows_of = tomllib.loads(Path(__file__).with_name("metrics.toml").read_text())["metric"]
    unit = next(m["unit"] for m in rows_of if m["id"] == METRIC)
    r = R.record(Path(out), "circuit_properties", model or "every configuration", {"circuits": len(rows)},
                 R.Guard(True, f"an exact count on each of the {len(rows)} circuits built"),
                 [R.Value(METRIC, unit, min(r["s_x"] for r in rows))])
    print(R.report(r, Path(out)), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
