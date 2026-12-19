"""The pinned menu's Lean: `lean` writes a menu as the Lean module `VStar.Menu.Pinned` and refuses a bound that is no
whole number, and the module in the tree is `lean` of the pinned menu JSON, byte for byte."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
GENERATOR = ROOT / "benchmarks/numerical/python/verity_numerical/bench/unit_costs_menu.py"


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location("unit_costs_menu", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_lean_menu_lists_each_model_s_entries(generator):
    mn = {"format": "verity/f6-menu/v1", "K": 50, "models": [
        {"workload": "w1", "entries": [{"slots": 16, "bound": 3.0, "inner_m": 30, "k_log": 22, "claims": 8, "positions": 3,
                                        "unit_types": ["a", "b"]},
                                       {"slots": 4, "bound": 7.0, "inner_m": 28, "k_log": 26, "claims": 6, "positions": 1,
                                        "unit_types": ["c"]}]},
        {"workload": "w2", "entries": [{"slots": 1, "bound": 9.0, "inner_m": 26, "k_log": 24, "claims": 16, "positions": 2,
                                        "unit_types": ["d"]}]}]}
    text = generator.lean(mn, "SRC")
    assert text.startswith("module\n\npublic import VStar.Menu\n") and "\nSRC\n(verity/f6-menu/v1, K = 50); do not edit. -/" in text
    assert ('def pinned : List (String × List Entry) := [\n  ("w1",\n    [⟨16, 3, 30, 22, 8, 3, 2⟩,\n     ⟨4, 7, 28, 26, 6, 1, 1⟩]),\n'
            '  ("w2",\n    [⟨1, 9, 26, 24, 16, 2, 1⟩])]\n') in text
    mn["models"][1]["entries"][0]["bound"] = 9.5
    with pytest.raises(ValueError, match="not a whole number"):
        generator.lean(mn, "SRC")


def test_the_pinned_lean_menu_is_generated_from_the_pinned_menu_json(generator, tmp_path):
    pinned = ROOT / "verity/protocols/proof/flock/verifier/VStar/Menu/Pinned.lean"
    menu = HERE.parent / "data/f6-menu.json"
    assert generator.main(["--lean", str(menu), "`tests/benchmarks/numerical/bench/data/f6-menu.json`", "--out",
                           str(tmp_path)]) == 0
    assert (tmp_path / "Pinned.lean").read_text() == pinned.read_text()
