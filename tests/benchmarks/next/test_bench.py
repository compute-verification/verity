"""The interface on a fake benchmark: a failed guard writes no numbers, the record round-trips, and the command lists
and runs."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from benchmarks.next import bench as B

N = (B.Number("ratio", "over stock", "higher"), B.Number("p90", "over stock", "lower"))


def fake(held: bool) -> B.Benchmark:
    def measure(configuration: str, parameters: Mapping[str, B.Parameter], out: Path) -> B.Measured:
        if parameters["arm"] != "a":
            raise B.Refused(f"arm {parameters['arm']}: no driver")
        return B.Measured({"ratio": [0.9, 1.0, 1.1], "p90": [1.2]}, B.Guard(held, f"{configuration} checked"),
                          {"k.so": "00"})
    return B.Benchmark("Does it?", N, "stock", "it checks", {"arm": "a", "reps": 3}, measure)


def test_a_benchmark_has_one_or_two_numbers() -> None:
    with pytest.raises(ValueError, match="one or two"):
        B.Benchmark("q", (), "stock", "g", {}, fake(True).measure)


def test_the_numbers_carry_their_interval_and_one_repetition_none(tmp_path: Path) -> None:
    r = B.run("fake", fake(True), "c", {}, tmp_path)
    ratio, p90 = r.numbers
    assert (ratio.value, ratio.n) == (pytest.approx(1.0), 3)
    assert (ratio.low, ratio.high) == (pytest.approx(1.0 - 4.303 * 0.1 / 3 ** 0.5), pytest.approx(1.0 + 4.303 * 0.1 / 3 ** 0.5))
    assert (p90.value, p90.low, p90.high, p90.n) == (1.2, None, None, 1)
    assert r.parameters == {"arm": "a", "reps": 3} and r.binaries == {"k.so": "00"} and len(r.commit) == 40


def test_a_failed_guard_yields_no_numbers(tmp_path: Path) -> None:
    r = B.run("fake", fake(False), "c", {"reps": 5}, tmp_path)
    assert r.numbers == () and r.guard == B.Guard(False, "c checked") and r.parameters["reps"] == 5
    assert B.Result.from_json((tmp_path / "result.json").read_text()).numbers == ()


def test_the_record_round_trips(tmp_path: Path) -> None:
    r = B.run("fake", fake(True), "c", {}, tmp_path)
    assert B.Result.from_json((tmp_path / "result.json").read_text()) == r


def test_an_unknown_parameter_and_a_refusal_write_no_record(tmp_path: Path) -> None:
    with pytest.raises(B.Refused, match="no parameter size"):
        B.run("fake", fake(True), "c", {"size": 1}, tmp_path)
    with pytest.raises(B.Refused, match="arm b: no driver"):
        B.run("fake", fake(True), "c", {"arm": "b"}, tmp_path)
    assert not (tmp_path / "result.json").exists()


def test_the_command_lists_and_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def found() -> dict[str, B.Benchmark]:
        return {"fake": fake(True), "fails": fake(False)}

    assert B.main([], found) == 0
    assert "fake: Does it?\n  ratio (over stock, higher is better)" in capsys.readouterr().out
    assert B.main(["fake", "--configuration", "c", "--reps", "4", "--out", str(tmp_path / "a")], found) == 0
    assert "ratio = 1 [" in capsys.readouterr().out
    assert B.Result.from_json((tmp_path / "a/result.json").read_text()).parameters == {"arm": "a", "reps": 4}
    assert B.main(["fails", "--configuration", "c", "--out", str(tmp_path / "b")], found) == 1
    assert B.main(["fake", "--configuration", "c", "--arm", "b", "--out", str(tmp_path / "c")], found) == 2
    assert B.main(["absent"], found) == 2
    assert "refused: arm b" in capsys.readouterr().err


def test_the_registry_holds_every_benchmark_directory() -> None:
    assert set(B.registry()) == {d.name for d in B.HERE.iterdir() if (d / "benchmark.py").is_file()}


def test_the_file_run_as_a_script_reaches_the_registry(tmp_path: Path) -> None:
    """`python benchmarks/next/bench.py`, from anywhere, lists what `verity bench` lists."""
    import subprocess
    import sys

    p = subprocess.run([sys.executable, str(B.HERE / "bench.py")], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert [line.split(":")[0] for line in p.stdout.splitlines()
            if line and not line.startswith(" ")] == list(B.registry())
