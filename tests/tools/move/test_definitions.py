"""`definitions.py compare`: each difference of two snapshots is named by its kind, and ``--only`` refuses the others."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

MOVE = Path(__file__).resolve().parents[3] / "tools" / "move"
spec = importlib.util.spec_from_file_location("definitions_snapshot", MOVE / "definitions.py")
assert spec is not None and spec.loader is not None
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def _row(module: str = "op_circuits.registry.a", body: str = "b0", **pins: str) -> dict:
    return {"module": module, "body": body, "pins": dict(pins)}


BEFORE = {"definitions": {"A_v1": _row(**{"definitions A_v1{N=8}": "p"}), "B_v1": _row(), "C_v1": _row()}, "pins": {}}


def _run(tmp_path: Path, after: dict, *only: str) -> int:
    (tmp_path / "a.json").write_text(json.dumps(BEFORE))
    (tmp_path / "b.json").write_text(json.dumps(after))
    return D.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"), *(("--only", *only) if only else ())])


def test_a_deletion_is_removed_rows_only(tmp_path: Path, capsys) -> None:
    after = {"definitions": {"B_v1": _row(), "C_v1": _row()}, "pins": {}}
    assert _run(tmp_path, after, "removed") == 0
    assert "- A_v1 (op_circuits.registry.a, 1 pins)" in capsys.readouterr().out


def test_a_changed_body_fails_a_deletion_or_a_move(tmp_path: Path, capsys) -> None:
    after = {"definitions": {"A_v1": _row(**{"definitions A_v1{N=8}": "p"}), "B_v1": _row(module="op_circuits.b", body="b1"),
                             "C_v1": _row()}, "pins": {}}
    assert [k for k, _ in D.compare(BEFORE, after)] == ["module", "body"]
    assert _run(tmp_path, after, "module") == 1
    assert "~ B_v1 body" in capsys.readouterr().out
