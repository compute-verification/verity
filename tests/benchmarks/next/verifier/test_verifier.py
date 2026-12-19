"""The verifier benchmark on a CPU: its refusals, the instances it builds from the adapter's Programs, and its measure
with the Lean check faked as a run of constant seconds."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.next import bench as B
from benchmarks.next.verifier import benchmark as V


@pytest.mark.parametrize(("configuration", "parameters", "refusal"), [
    ("served", {}, "--configuration served: one of layered"),
    ("layered", {"largest": 2}, "--largest: at least 4"),
    ("layered", {"repetitions": 0}, "--repetitions: a positive integer"),
    ("layered", {"executable": "/no/verifier"}, "/no/verifier: build it with `lake build inference-only-verifier`"),
])
def test_a_bad_parameter_or_a_machine_without_the_lean_verifier_is_refused_by_name(
        tmp_path: Path, configuration: str, parameters: dict, refusal: str) -> None:
    with pytest.raises(B.Refused, match=refusal):
        B.run("verifier", V.BENCHMARK, configuration, parameters, tmp_path)
    assert not (tmp_path / "result.json").exists()


def test_the_instance_registers_the_weights_and_gives_each_computed_root_node_its_block() -> None:
    """The adapter's Program is the token input, the registered weights, a batch over the tokens and a scan over the
    layers: its description stays the same size while its unrolled gates grow."""
    small, large = (V.instance(V.emitted(n)) for n in (4, 16))
    inst, size = small
    assert (inst["owner"], inst["theta"], inst["gamma"]) == (["input", "input", 0, 1], [0], size["unrolled_gates"])
    assert json.loads(inst["program"])["root"]
    assert large[1]["stated_nodes"] == size["stated_nodes"]
    assert large[1]["unrolled_gates"] > 8 * size["unrolled_gates"]
    assert large[1]["description_bytes"] < 1.01 * size["description_bytes"]


def test_the_exponent_is_the_slope_of_log_seconds_against_log_gates() -> None:
    assert V.slope([1, 10, 100], [2, 2, 2]) == 0
    assert V.slope([1, 10, 100], [3, 30, 300]) == pytest.approx(1)


def test_measure_times_every_point_and_reports_both_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = tmp_path / "inference-only-verifier"
    exe.write_bytes(b"")
    seen: list[str] = []

    def verify(executable: Path, path: Path) -> tuple[float, dict]:
        seen.append(path.name)
        return 0.5, {"complies": True}

    monkeypatch.setattr(V, "verify", verify)
    r = B.run("verifier", V.BENCHMARK, "layered", {"largest": 8, "repetitions": 2, "executable": str(exe)},
              tmp_path / "out")
    parts = json.loads((tmp_path / "out" / "parts.json").read_text())
    assert r.guard.held and seen == ["instance-2.json", "instance-4.json", "instance-8.json"] * 2
    assert [q["layers"] for q in parts["points"]] == [2, 4, 8] and not list((tmp_path / "out").glob("instance-*"))
    per_byte, exponent = r.numbers
    assert per_byte.value == pytest.approx(0.5 / parts["points"][-1]["description_bytes"])
    assert exponent.value == pytest.approx(0) and exponent.n == 2


def test_a_check_that_does_not_accept_fails_the_guard() -> None:
    assert V.guard([{"complies": True}] * 2).held
    g = V.guard([{"complies": True}, {"error": "exit 1: bad"}])
    assert not g.held and "1 of 2 checks did not accept" in g.checked
