"""The proving benchmark through fakes of its stager, its GPU prover and its verifier: the served GPU-seconds, the
ratio, the guard, and its refusals, the missing stager's among them."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.next import bench as B
from benchmarks.next.proving import benchmark as R


def served(tmp_path: Path) -> Path:
    d = tmp_path / "served"
    d.mkdir()
    (d / "parts.json").write_text(json.dumps({"stock": [{"wall_s": 1.0}], "recording": [{"wall_s": 4.0}, {"wall_s": 6.0}]}))
    return d


def statement(name: str, d: Path) -> R.Statement:
    return R.Statement(name, *(d / f"{name}.{x}" for x in ("circuit", "public", "instances", "partition", "program")))


def test_the_served_gpu_seconds_are_the_recording_arms_passes_on_every_gpu() -> None:
    assert R.served_gpu_s({"recording": [{"wall_s": 4.0}, {"wall_s": 6.0}]}, 8) == 80.0


def test_the_guard_needs_every_session_accepted() -> None:
    assert R.guard([("a", True, "ok"), ("b", True, "ok")]).held
    g = R.guard([("a", True, "ok"), ("b", False, "refused: bad opening")])
    assert not g.held and "refused 1 of 2 sessions: b: refused: bad opening" in g.checked
    assert not R.guard([]).held


def test_the_benchmark_measures_through_its_seams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flock = tmp_path / "flock-circuit"
    flock.write_bytes(b"prover")
    monkeypatch.setattr(R, "stage", lambda store, out: [statement("a", out), statement("b", out)])
    seconds = {"a": 2.0, "b": 6.0}
    monkeypatch.setattr(R, "prove", lambda s, p, out: R.Proved(seconds[s.name], out / "session"))
    monkeypatch.setattr(R, "verify", lambda s, session: (session.parent.name == s.name, "accepted"))
    r = B.run("proving", R.BENCHMARK, "c", {"served": str(served(tmp_path)), "gpus": 2, "flock": str(flock)},
              tmp_path / "out")
    assert r.guard.held and r.numbers[0].value == pytest.approx(8.0 / 20.0) and r.numbers[0].n == 2
    assert list(r.binaries) == [str(flock)]
    assert json.loads((tmp_path / "out/parts.json").read_text()) == {"served_gpu_s": 20.0,
                                                                     "prover_gpu_s": {"a": [2.0, 2.0], "b": [6.0, 6.0]}}


def test_a_refused_session_writes_no_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "stage", lambda store, out: [statement("a", out)])
    monkeypatch.setattr(R, "prove", lambda s, p, out: R.Proved(1.0, out / "session"))
    monkeypatch.setattr(R, "verify", lambda s, session: (False, "refused"))
    r = B.run("proving", R.BENCHMARK, "c", {"served": str(served(tmp_path)), "reps": 1}, tmp_path / "out")
    assert not r.guard.held and r.numbers == ()


@pytest.mark.parametrize(("parameters", "refusal"), [
    ({}, "--served: a serving run's output directory"),
    ({"served": "x", "reps": 0}, "--gpus and --reps: positive integers"),
    ({"served": "/nowhere"}, "--served /nowhere: no parts.json there"),
    ({"served": "SERVED"}, "proving needs the Flock prover's stager"),
])
def test_a_missing_run_and_the_missing_stager_are_refused_by_name(tmp_path: Path, parameters: dict,
                                                                  refusal: str) -> None:
    if parameters.get("served") == "SERVED":
        parameters = {"served": str(served(tmp_path))}
    with pytest.raises(B.Refused, match=refusal):
        B.run("proving", R.BENCHMARK, "c", parameters, tmp_path / "out")
    assert not (tmp_path / "out/result.json").exists()


def test_the_prover_refuses_a_machine_without_a_gpu_or_its_build(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R.shutil, "which", lambda _: None)
    with pytest.raises(B.Refused, match="a GPU visible to nvidia-smi and Flock's CUDA prover built"):
        R.prove(statement("a", tmp_path), {"flock": ""}, tmp_path)
