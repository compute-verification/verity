"""The workload's execution label decides enforce_eager -- never a harness literal.

The adapter (execution_of_workload / build_engine refusal) needs torch and runs on a pod
(`/workspace/venv-cu129/bin/python -m pytest tests/recorder/test_execution_label.py`).  The build_engine
refusal is exercised WITHOUT a GPU: the mismatch is raised before LLM() (monkeypatched to fail loudly if reached).
"""
from __future__ import annotations

import json

import pytest

from tests import fake_vllm
from verity_vllm.recorder.served import ENFORCE_EAGER

EAGER_ROW = "llama32-1b__bf16__l40s__tp1__b1__i256__o32__mixed__greedy__bi-eager"
COMPILED_ROW = "llama32-1b__bf16__l40s__tp1__b8__i1024__o128__mixed__greedy__bi-compiled"


def _wl(tmp_path, row_id: str | None, execution: str | None = None) -> str:
    doc = {"schema": "verity-vllm/workload/v2", "requests": [], "sampling": {"variant": "greedy"}, "variants": {"greedy": {"temperature": 0.0}}}
    if row_id:
        doc["sweep"] = {"row_id": row_id}
    if execution:
        doc["execution"] = execution
    p = tmp_path / "wl.json"
    p.write_text(json.dumps(doc))
    return str(p)


def _va():
    return pytest.importorskip("verity_vllm.engine.vllm_adapter")   # per test: where torch is absent, each skips


def test_adapter_execution_of_workload_and_labels():
    va = _va()
    assert va.execution_of_workload({"sweep": {"row_id": EAGER_ROW}}) == "bi-eager"
    assert va.execution_of_workload({"sweep": {"row_id": COMPILED_ROW}}) == "bi-compiled"
    assert va.execution_of_workload({"execution": "bi-compiled", "sweep": {"row_id": EAGER_ROW}}) == "bi-compiled"
    assert va.execution_of_workload({"requests": []}) is None
    assert va.execution_of_workload(None) is None
    # the row id's own grammar: a top-level id is read as the sweep's is, the sweep's first; an id of one field names no execution
    assert va.execution_of_workload({"row_id": COMPILED_ROW}) == "bi-compiled"
    assert va.execution_of_workload({"row_id": COMPILED_ROW, "sweep": {"row_id": EAGER_ROW}}) == "bi-eager"
    assert va.execution_of_workload({"sweep": {"row_id": "one-field"}}) is None
    assert va.execution_of_workload({"sweep": {"row_id": 7}}) is None
    assert va.execution_label_of(True) == "bi-eager" and va.execution_label_of(False) == "bi-compiled" and va.execution_label_of(None) is None
    assert va.execution_label_of(True, False) == "eager" and va.execution_label_of(False, False) == "compiled"
    assert va.execution_label_of(False, None) is None
    assert va.EXECUTION_ENFORCE_EAGER is ENFORCE_EAGER


def test_load_workload_carries_row_id_and_execution(tmp_path):
    va = _va()
    p = _wl(tmp_path, COMPILED_ROW)
    wl = va.load_workload(p)
    assert wl["row_id"] == COMPILED_ROW and wl["execution"] == "bi-compiled"


def _no_llm(monkeypatch):
    """LLM() must never be reached by the refusal paths: make the vllm import site explode if it is."""
    _va()

    class LLM:
        def __init__(self, **kw):
            raise AssertionError("LLM() was reached: the execution check did not fail closed")
    fake_vllm.install(monkeypatch).set("vllm:LLM", LLM)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")             # build_engine applies the label's; the test's process gets its own back
    from verity_vllm.replay import engine_profile as prof
    monkeypatch.setattr(prof, "apply_env", lambda: {})
    monkeypatch.setattr(prof, "checkpoint_for", lambda case, ck: {"local_path": "/nonexistent", "repo": "x", "revision": "y"})


def test_build_engine_refuses_unknown_label(monkeypatch):
    va = _va()
    _no_llm(monkeypatch)
    with pytest.raises(RuntimeError, match="not modelled"):
        va.build_engine(case="B0", execution="bi-quantum")


def test_build_engine_refuses_contradicting_engine_arg(monkeypatch):
    va = _va()
    _no_llm(monkeypatch)
    with pytest.raises(RuntimeError, match="execution mismatch"):
        va.build_engine(case="B0", execution="bi-eager", engine_args={"enforce_eager": False})
    with pytest.raises(RuntimeError, match="execution mismatch"):
        va.build_engine(case="B0", execution="bi-compiled", engine_args={"enforce_eager": True})
