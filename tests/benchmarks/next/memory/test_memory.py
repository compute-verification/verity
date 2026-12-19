"""The memory benchmark through a fake of its GPU seam, PoUB's harness: the phases' throughput, the seconds a pass,
the guard and its refusals."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.next import bench as B
from benchmarks.next.memory import benchmark as R


def verified(k: int, passes: list[int], accepted: bool = True) -> dict:
    return {"k": k, "accepted": accepted, "verdict": "lean" if accepted else None,
            "failure": None if accepted else {"failure": "late root"}, "windows": len(passes), "window_ns": 1_000_000_000,
            "windows_seen": [{"passes": n} for n in passes]}


def harness(out: Path, sessions: list[dict]) -> Path:
    """The records PoUB's harness leaves: the verifier's, and two engines' steps (one errored), 10 tokens in 0.1 s
    a step before the audit and in 0.125 s during it."""
    records = out / "out"
    records.mkdir(parents=True)
    (records / "verifier.json").write_text(json.dumps({"sessions": sessions}))
    for g in range(2):
        rows = [{"phase": R.BASELINE, "tokens": 10, "ms": 100.0}, {"phase": R.BASELINE, "tokens": 0, "ms": 9.0,
                                                                   "error": "x"}]
        rows += [{"phase": R.phase(s["k"]), "tokens": 10, "ms": 125.0} for s in sessions]
        (records / f"engine.{g}.steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return records


def test_each_phases_throughput_and_the_ratio_a_session() -> None:
    rates = R.throughput([{"phase": "a", "tokens": 10, "ms": 500.0}, {"phase": "a", "tokens": 30, "ms": 500.0},
                          {"phase": "b", "tokens": 5, "ms": 0.0}])
    assert rates == {"a": 40.0}
    assert R.ratios({R.BASELINE: 100.0, R.phase(0): 80.0}, [{"k": 0}]) == [0.8]
    with pytest.raises(RuntimeError, match="no plain-baseline phase or no phase of a session"):
        R.ratios({R.BASELINE: 100.0}, [{"k": 0}])


def test_a_pass_is_the_sessions_windows_over_the_passes_seen() -> None:
    assert R.pass_s(verified(0, [4, 4, 2])) == pytest.approx(0.3)


def test_the_guard_needs_every_session_accepted_by_the_lean_verifier() -> None:
    assert R.guard([verified(0, [1]), verified(1, [1])]).held
    g = R.guard([verified(0, [1]), verified(1, [1], accepted=False)])
    assert not g.held and g.checked.endswith("1 of 2 sessions: session 1: late root")
    assert not R.guard([{**verified(0, [1]), "verdict": "python"}]).held and not R.guard([]).held


def test_the_benchmark_measures_through_the_seam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "session", lambda p, out: harness(out, [verified(0, [2, 2]), verified(1, [4])]))
    r = B.run("memory", R.BENCHMARK, "poub", {"vllm_py": "/v/python"}, tmp_path)
    ratio, per_pass = r.numbers
    assert r.guard.held and (ratio.value, ratio.n) == (pytest.approx(0.8), 2)
    assert per_pass.value == pytest.approx(0.375)
    assert json.loads((tmp_path / "parts.json").read_text())["tokens_per_s"] == {
        R.BASELINE: pytest.approx(100.0), "session-0-honest": 80.0, "session-1-honest": 80.0}


def test_a_session_not_accepted_writes_no_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "session", lambda p, out: harness(out, [verified(0, [2], accepted=False)]))
    r = B.run("memory", R.BENCHMARK, "poub", {}, tmp_path)
    assert not r.guard.held and r.numbers == ()


@pytest.mark.parametrize(("configuration", "parameters", "refusal"), [
    ("pous", {}, "--configuration pous: the memory audit measured is poub"),
    ("poub", {"sessions": 0}, "--gpus and --sessions: positive integers"),
    ("poub", {"vllm_py": "/v/python"}, "memory needs an NVIDIA GPU"),
])
def test_a_wrong_configuration_and_a_machine_without_the_card_are_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configuration: str, parameters: dict, refusal: str) -> None:
    monkeypatch.setattr(R.shutil, "which", lambda _: None)
    with pytest.raises(B.Refused, match=refusal):
        B.run("memory", R.BENCHMARK, configuration, parameters, tmp_path)
    assert not (tmp_path / "result.json").exists()
