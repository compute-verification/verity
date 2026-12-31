"""The saved circuits: the matrix product against every gate, and the layers against the shapes of their matrices."""

import json
import sys
import tomllib
from pathlib import Path

import pytest
import run
import synthetic as SY
from circuit_properties import references as R
from verity_program import kernels
from verity_program.products import measure


def test_matrix_product_against_every_gate():
    family, defs = kernels.load("gemm")
    want, split = SY.gate_by_gate(family, defs, (32 + 32 * 4) * 16, R.GEMM_PRODUCTS)
    found = measure(family, defs, R.GEMM_PRODUCTS)
    assert ({k: found[k] for k in want}, found["split"]["halves"]) == (want, split)
    assert {k: want[k] for k in ("products", "s_x", "s_x_max", "a_out", "a_in")} == dict(
        products=128, s_x=681, s_x_max=735, a_out=4, a_in=32)


@pytest.mark.parametrize("name", R.configs())
def test_layer(name):
    c = R.configs()[name]
    row = run.row(name, run.slowdown_shapes(name, c))
    assert row["products"] == c.width * (c.fed + c.heads * c.head + 2 * c.inner) + c.inner * c.width
    assert (row["a_out"], row["a_in"], row["s_x"]) == (max(2 * c.inner, c.fed), c.width, 681)
    assert all(ok for held in row["agrees"].values() for ok in held.values())


def test_only_dense_models_with_grouped_query_attention_have_a_shape():
    with pytest.raises(ValueError, match="grouped-query"):
        R.shape(R.slowdown_models()["kimi-k2"])


def test_the_slowdown_calculator_shadows_no_module_of_this_benchmark():
    R.slowdown_models()
    assert Path(run.__file__).resolve().parent == Path(R.__file__).resolve().parents[1]


def test_the_metric(tmp_path, monkeypatch):
    """A run of every configuration, or of one, writes the least s_x under the id that `metrics.toml` declares. A run of some
    writes none."""
    configs = {k: R.configs()[k] for k in ("smollm2-135m", "smollm2-360m", "qwen25-1b5")}
    (metric,) = tomllib.loads((Path(run.__file__).parent / "metrics.toml").read_text())["metric"]

    def result(folder, *args):
        monkeypatch.setattr(sys, "argv", ["run.py", *args, "--out", str(tmp_path / folder)])
        assert run.main() == 0 and (tmp_path / folder / "properties.json").is_file()
        file = tmp_path / folder / "result.json"
        return json.loads(file.read_text()) if file.exists() else None
    monkeypatch.setattr(R, "configs", lambda: configs)
    assert result("some", "--models", "smollm2-135m,qwen25-1b5") is None
    one = result("one", "--models", "smollm2-135m")
    assert one["configuration"] == "HuggingFaceTB/SmolLM2-135M"
    for doc in (one, result("every")):
        (m,) = doc["numbers"]
        assert (m["name"], m["value"], m["unit"]) == (run.METRIC, 681, metric["unit"]) and metric["id"] == run.METRIC
