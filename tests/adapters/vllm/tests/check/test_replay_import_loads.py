"""What importing the replay's modules leaves unloaded.

`pipeline.c2_replay`, `pipeline.replay_bundle` and `pipeline.cpu_replay` import the replay driver inside the functions that read it,
so a process that imports one of the three holds no driver until a replay runs.  Each case imports one module in a process of its own.
"""
from __future__ import annotations

import functools
import json
import subprocess
import sys
from pathlib import Path

import pytest

DRIVER = "verity_vllm.check.replay.driver"
#: a module, and the modules its import leaves unloaded
CASES = {"verity_vllm.pipeline.c2_replay": (DRIVER,), "verity_vllm.pipeline.replay_bundle": (DRIVER,), "verity_vllm.pipeline.cpu_replay": (DRIVER,)}
CHILD = """
import importlib, json, sys
importlib.import_module(sys.argv[1])
print(json.dumps([m for m in sys.argv[2:] if m in sys.modules]))
"""


@functools.cache
def loaded(module: str) -> list[str]:
    """A fresh process that imports `module`, and which of its case's modules it holds then.  It runs in the adapter's directory, so
    the `verity_vllm` it imports is this tree's."""
    child = subprocess.run([sys.executable, "-c", CHILD, module, *CASES[module]], cwd=(Path(__file__).resolve().parents[5] / "adapters" / "vllm"),
                           capture_output=True, text=True, check=False)
    assert child.returncode == 0, child.stderr[-2000:]
    return json.loads(child.stdout.splitlines()[-1])


@pytest.mark.parametrize("module", CASES)
def test_the_import_leaves_them_unloaded(module: str) -> None:
    assert loaded(module) == []
