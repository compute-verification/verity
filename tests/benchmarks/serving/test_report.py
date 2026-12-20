"""Analysis of published runs needs neither an engine nor a checkpoint."""
from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.serving.benchmark import summary, write_json
from benchmarks.serving.report import report


def publish(root: Path, arm: str, seconds: float, **edit) -> None:
    provenance = {"commit": "a", "dirty": False, "configuration": "toy", "engine": {"seed": 0}, "seed": 0,
                  "warmup": True}
    row = {"pass": True, "name": "w", "dataset": "same", "workload": {"concurrency": 1},
           "served": summary([(seconds, 10)], seconds), "outputs": ["tokens:" + "a" * 64],
           "startup_s": 123, "warmup_s": 45, "close_s": 17}
    write_json(root / arm / f"{arm}.json", {"arm": arm, "provenance": provenance, "workloads": [row, row | edit]})


def test_pairwise_costs_exclude_setup_and_report_precheck_separately(tmp_path: Path) -> None:
    for arm, seconds in (("plain", 1), ("settings", 1.25), ("record", 2)):
        publish(tmp_path, arm, seconds)
    write_json(tmp_path / "close/close.json", {"epochs": [{"epoch": 0, "seconds": 1000, "pass": True,
                                                           "prechecked": {"accepted": 1, "calls": 5}}]})
    result = report(tmp_path)
    costs = result["comparisons"]
    assert costs["record_over_plain"]["w"]["median"] == {
        "throughput_ratio": 0.5, "latency_p50_ratio": 2, "latency_p90_ratio": 2, "extra_percent": 100}
    assert costs["record_over_settings"]["w"]["median"]["extra_percent"] == pytest.approx(60)
    assert costs["settings_over_plain"]["w"]["median"]["extra_percent"] == pytest.approx(25)
    assert result["other_phases"]["close"][0]["prechecked"] == {"accepted": 1, "calls": 5}


@pytest.mark.parametrize("edit", [{"outputs": []}, {"outputs": ["tokens:" + "b" * 64]}, {"warmup_s": None},
                                  {"pass": False}, {"dataset": "changed"}, {"served": summary([(1, 10)], 0.5) |
                                   {"tokens_per_s": 5}}])
def test_one_bad_repeat_disqualifies_the_pair(tmp_path: Path, edit: dict) -> None:
    publish(tmp_path, "plain", 1)
    publish(tmp_path, "record", 1, **edit)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_empty_directory_supplies_no_comparison(tmp_path: Path) -> None:
    assert not report(tmp_path)["comparisons"]


def test_report_rejects_reused_repeat_and_different_prefix_policy(tmp_path: Path) -> None:
    import json

    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["prefix_policy"] = "isolated"
        for i, row in enumerate(doc["workloads"]):
            row["repeat"] = i
        write_json(path, doc)
    assert report(tmp_path)["comparisons"]["record_over_plain"]["w"]["pairs"] == 2
    path = tmp_path / "record/record.json"
    doc = json.loads(path.read_text())
    doc["workloads"][1]["repeat"] = 0
    write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]
    doc["workloads"][1]["repeat"] = 1
    doc["provenance"]["prefix_policy"] = "shared"
    write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]
