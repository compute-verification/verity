"""`run.py`: every family's ε at every reading under the metric's one id, the H200's sheet row last with no member."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import run
from verity_machine_model import headline as H


def test_each_row_is_a_member_of_the_one_metric_and_the_h200_sheet_row_is_its_point(tmp_path, monkeypatch, capsys):
    (row,) = tomllib.loads((Path(run.__file__).parent / "metrics.toml").read_text())["metric"]
    assert run.main(["--out", str(tmp_path)]) == 0
    capsys.readouterr()
    ms = json.loads((tmp_path / "result.json").read_text())["numbers"]
    rows = [x for r in H.READINGS for x in H.rows(r)]
    assert {m["unit"] for m in ms} == {row["unit"]} and len(ms) == len(rows) + 1
    assert len({m["name"] for m in ms[:-1]}) == len(rows) and all(m["name"].startswith(row["id"] + "/") for m in ms[:-1])
    point = H.row(*run.POINT)
    assert ms[-1]["name"] == row["id"] and ms[-1]["value"] == round(100 * point.core, 6) and point.gpu == "H200"
    h200 = next(m for m in ms if m["name"] == row["id"] + "/h200-measured")
    assert h200["value"] == round(100 * H.row("sm_90", "measured").core, 6)
