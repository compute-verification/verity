"""The PoUW benchmark through a fake of its GPU seam: the sides read from the traced items, the useful share, the
control and the guard, and its refusals."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.next import bench as B
from benchmarks.next.pouw import benchmark as R

F = "fp8-e4m3-rowwise"


def run(shapes: list[str], stock_ns: float, arm_ns: float, twin_ns: float, reps: int = 3,
        accepted: bool = True) -> R.Traced:
    """A harness result over ``shapes`` and its busy SM-time: two stock kernels (the faster by wall time is ``k1``),
    the arm, and the control's twin; each traced item one call of a burst of 2."""
    items, traced, busy = [], [], {}
    for shape in shapes:
        for kernel, ms in (("k1", 1.0), ("k2", 2.0)):
            items += [{"key": ["baseline", shape, F, kernel], "method": "graph", "ms_per_call": ms}] * 3
        for r in range(reps):
            for key, ns in ((["baseline", shape, F, "k1"], stock_ns), (["baseline", shape, F, "k2"], 1e9),
                            (["arm", shape, "pearl", "hash"], arm_ns), (["twin", shape, F, "k1"], twin_ns)):
                busy[f"item {len(traced)}"] = {"sm_ns": 2 * ns}
                traced.append({"key": key, "rep": r, "burst": 2})
    verification = {"ok": accepted, "rows": [{"arm": "pearl", "shape": s, "accepted": accepted,
                                              "why": None if accepted else "the verifier rejected it",
                                              "accept_line": "ACCEPT sha256:00"} for s in shapes]}
    return R.Traced({"items": items, "traced_items": traced, "arms": {"pearl": {}}, "verification": verification},
                    busy, {"pearl.cubin": "00"})


def test_the_sides_sum_each_shapes_fastest_stock_kernel_the_arm_and_the_control() -> None:
    t = run(["a", "b"], 100.0, 250.0, 101.0)
    s = R.sides(t.result, t.busy, F, ["a", "b"])
    assert s["stock"] == {0: pytest.approx(200e-9), 1: pytest.approx(200e-9), 2: pytest.approx(200e-9)}
    assert s["arm"][0] == pytest.approx(500e-9) and s["original"] == s["stock"]
    assert R.useful(s) == [pytest.approx(0.4)] * 3 and R.control(s) == pytest.approx(1.01)


def test_a_run_missing_a_side_is_an_error_naming_it() -> None:
    t = run(["a"], 100.0, 250.0, 101.0)
    with pytest.raises(RuntimeError, match="b: no traced stock; b: no traced arm"):
        R.sides(t.result, t.busy, F, ["a", "b"])


@pytest.mark.parametrize(("accepted", "twin", "held", "why"), [
    (True, 101.0, True, "accepted 1 transcripts"),
    (False, 101.0, False, "a: the verifier rejected it"),
    (True, 110.0, False, "control is 1.1000, beyond 0.02"),
])
def test_the_guard_is_the_verifiers_accept_and_a_resolving_control(accepted: bool, twin: float, held: bool,
                                                                    why: str) -> None:
    t = run(["a"], 100.0, 250.0, twin, accepted=accepted)
    g = R.guard(t.result, R.control(R.sides(t.result, t.busy, F, ["a"])), 0.02)
    assert g.held is held and why in g.checked


def test_the_benchmark_measures_through_the_seam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "traced", lambda scheme, p, out: run(str(p["shapes"]).split(","), 100.0, 125.0, 100.0))
    r = B.run("pouw", R.BENCHMARK, "pearl-plus", {"shapes": "a,b"}, tmp_path)
    assert r.guard.held and r.numbers[0].value == pytest.approx(0.8) and r.binaries == {"pearl.cubin": "00"}
    assert json.loads((tmp_path / "parts.json").read_text())["control"] == pytest.approx(1.0)


@pytest.mark.parametrize(("configuration", "parameters", "refusal"), [
    ("nothing", {}, "--configuration nothing: a scheme, one of pearl-plus"),
    ("pearl-plus", {"reps": 1}, "--reps: at least 2"),
    ("pearl-plus", {}, "pouw needs an sm_90 card"),
])
def test_a_wrong_configuration_and_a_machine_without_the_card_are_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configuration: str, parameters: dict, refusal: str) -> None:
    monkeypatch.setattr(R.shutil, "which", lambda _: None)
    with pytest.raises(B.Refused, match=refusal):
        B.run("pouw", R.BENCHMARK, configuration, parameters, tmp_path)
    assert not (tmp_path / "result.json").exists()
