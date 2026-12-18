"""`check.call_match` on a capture of one GEMM (`tests.replay.test_call_eval.capture`): it exits 0 where every Call
agrees with the capture and 1 where one does not. The fold of the capture is its result as written there."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.replay.test_call_eval import capture
from verity_vllm.check import call_match
from verity_vllm.replay import recorded


@pytest.mark.parametrize("tampered", [False, True], ids=["match", "tampered-operand"])
def test_a_capture_that_matches_exits_0_and_a_tampered_operand_exits_1(tmp_path: Path, monkeypatch, tampered: bool) -> None:
    res = capture(tmp_path / "capture", tampered)
    asked = {}
    monkeypatch.setattr(recorded, "fold_events", lambda events, **kw: asked.update(kw) or res)
    code = call_match.main(["check", "--capture", str(tmp_path / "capture"), "--out", str(tmp_path / "out")])
    table = json.loads((tmp_path / "out" / "table.json").read_text())["by_role"]["?"]
    assert (code, table["exact"], table["mismatched"]) == ((1, 0, 1) if tampered else (0, 1, 0))
    assert (asked["role"], asked["world"], asked["repo"]) == ("TOY", 1, "toy/toy")
