"""The loop benchmark's guard (`benchmarks/loop/run.py --guard`): the long toy and PoUS's, the wipe's and P2's runs at
their smallest sizes on the simulated clock, P2's on the deployment's devices too, each accepted, and every party
sending the messages of the model's honest run (`Core.Hosted.honest`) under the same coins."""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


@pytest.fixture(scope="module")
def bench():
    return _module("loop_run", ROOT / "benchmarks" / "loop" / "run.py")


def test_the_long_toy_is_accepted_and_sends_the_models_messages(bench, tmp_path):
    assert bench.guard(tmp_path, (bench.TOY,)) == []


@pytest.mark.slow
def test_each_memory_run_is_accepted_and_sends_the_models_messages(bench, tmp_path):
    assert bench.guard(tmp_path, bench.R.RUNS) == []
