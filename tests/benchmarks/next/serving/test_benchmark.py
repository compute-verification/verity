"""The serving benchmark's pure parts: its refusals, the server's flags and environment, the workload, the numbers and
the guard."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.next import bench as B
from benchmarks.next.serving import benchmark as R


@pytest.mark.parametrize(("parameters", "refusal"), [
    ({"arm": "pouw"}, "--arm pouw: its driver does not exist yet"),
    ({"arm": "attester"}, "--arm attester: its driver does not exist yet"),
    ({"arm": "nothing"}, "--arm nothing: one of recording, commitment, pouw, poub, attester"),
    ({}, "--checkpoint"),
    ({"checkpoint": "/ck", "requests": 0}, "--requests: a positive integer"),
])
def test_an_arm_with_no_driver_and_a_missing_or_empty_size_are_refused_by_name(
        tmp_path: Path, parameters: dict, refusal: str) -> None:
    with pytest.raises(B.Refused, match=refusal):
        B.run("serving", R.BENCHMARK, "c", parameters, tmp_path)
    assert not (tmp_path / "result.json").exists()


def test_engine_arguments_become_the_servers_flags() -> None:
    assert R.flags({"tensor_parallel_size": 8, "enable_prefix_caching": True, "async_scheduling": False,
                    "speculative_config": None, "compilation_config": {"mode": "NONE", "cudagraph_mode": "PIECEWISE"}}) == [
        "--tensor-parallel-size", "8", "--enable-prefix-caching", "--no-async-scheduling", "--compilation-config",
        '{"cudagraph_mode": "PIECEWISE", "mode": "NONE"}']


def test_serving_captures_graphs_at_the_configurations_sizes_or_runs_eager() -> None:
    base = {"model": "m", "compilation_config": {"mode": "NONE"}}
    assert R.serving(base, (1, 2, 4))["compilation_config"] == {"mode": "NONE", "cudagraph_capture_sizes": [1, 2, 4]}
    assert R.serving(base, ())["enforce_eager"] is True and base == {"model": "m", "compilation_config": {"mode": "NONE"}}


def test_the_stock_arm_is_stock_vllm_and_only_the_recording_arm_has_the_adapters_settings() -> None:
    """The stock arm: the launch's environment with no plugin, and the model's own engine arguments alone."""
    base = {"PATH": "/bin", "REC": "left over", "PYTHONPATH": "/tree"}
    base_env = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", None, "/site")
    recording = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", R.recording("c", Path("/s"), 64), "/site")
    assert base_env == {"PATH": "/bin", "PYTHONPATH": "/tree"}
    assert json.loads(recording.pop("REC")) == {"configuration": "c", "store": "/s", "every_steps": 64,
                                                 "extensions": "verity_vllm.extensions:DEFAULT"}
    assert recording == {"PATH": "/bin", "V": "1", "BI": "0", "PYTHONPATH": "/site:/tree"}
    served = {"model": "/ck", "tensor_parallel_size": 8, "kv_cache_dtype": "fp8", "seed": 0,
              "speculative_config": {"method": "mtp"}, "async_scheduling": True, "block_size": 32,
              "compilation_config": {"mode": "NONE"}}
    assert R.stock(served) == {k: served[k] for k in R.STOCK}


def test_both_arms_send_the_same_requests_for_one_seed() -> None:
    one, two = R.bodies("m", 3, 5, 7, 100, 1), R.bodies("m", 3, 5, 7, 100, 1)
    assert one == two and one != R.bodies("m", 3, 5, 7, 100, 2)
    assert [b["seed"] for b in one] == [1, 2, 3]
    assert all(len(b["prompt"]) == 5 and max(b["prompt"]) < 100 and b["max_tokens"] == 7 and b["ignore_eos"] and "min_tokens" not in b for b in one)


def test_a_pass_and_the_numbers_one_sample_a_pass() -> None:
    stock = R.summary([(1.0, 10), (2.0, 10), (3.0, 10)], 2.0)
    assert stock == {"requests": 3, "output_tokens": 30, "wall_s": 2.0, "tokens_per_s": 15.0, "latency_p50_s": 2.0,
                     "latency_p90_s": pytest.approx(2.8), "latency_max_s": 3.0}
    recorded = R.summary([(1.5, 10), (3.0, 10), (4.5, 10)], 2.5)
    s = R.samples([stock, stock], [recorded, stock])
    assert s["throughput_ratio"] == [pytest.approx(0.8), 1.0]
    assert s["latency_p90_ratio"] == [pytest.approx(4.2 / 2.8), 1.0]
    assert set(s) == {n.name for n in R.BENCHMARK.numbers}


def test_the_replay_and_precheck_figures_with_their_parts_and_the_guard() -> None:
    def row(step: int, rank: int, planned: int, done: int, reason: str | None = None, tokens: bool = True) -> SimpleNamespace:
        return SimpleNamespace(replay_block=0, step=step, rank=rank, planned=planned, aligned=done, reason=reason,
                               detail=None if reason is None else "launch 3", tokens=tokens)
    rows = [row(0, 0, 10, 10), row(0, 1, 10, 3, "launch-diverged"), row(1, 0, 10, 10, tokens=False), row(1, 1, 10, 10)]
    a = R.aligned(rows)
    assert (a["ratio"], a["aligned"], a["planned"], a["steps"], a["steps_tokens_equal"]) == (0.825, 33, 40, 2, 2)
    assert a["first_divergence"] == {**vars(rows[1])} and len(a["rows"]) == 4
    assert R.aligned([])["ratio"] == 1.0 and R.aligned([])["first_divergence"] is None
    e = R.prechecked(SimpleNamespace(calls=8, accepted=3, refused={"size": 3, "small": 2}, messages={"t": "why"}))
    assert e == {"ratio": 0.375, "accepted": 3, "calls": 8, "refused": {"size": 3, "small": 2}, "messages": {"t": "why"}}
    assert R.guard(None, a) == B.Guard(True, "the recorded epoch closed and its replay aligned 33 of 40 planned "
                                             "launches; 2 of 2 steps replayed the served tokens")
    assert not R.guard(None, R.aligned([])).held and not R.guard(None, None).held
    assert R.guard("serving did not close the epoch in 30 steps", None) == B.Guard(
        False, "the recorded epoch did not close: serving did not close the epoch in 30 steps")


def test_the_second_engine_is_set_to_replay_the_configuration_with_the_recorders_extensions() -> None:
    assert json.loads(R.replaying("c")) == {"configuration": "c", "extensions": json.loads(R.recording("c", Path("/s"), 1))["extensions"]}


def test_the_plugin_site_declares_the_adapters_entry_points_as_its_pyproject_states(tmp_path: Path) -> None:
    """vLLM finds general plugins by `importlib.metadata`: the site holds the adapter's distribution with the entry
    points adapters/vllm/pyproject.toml declares."""
    import importlib.metadata
    import tomllib

    pyproject = Path(__file__).resolve().parents[4] / "adapters/vllm/pyproject.toml"
    site = R.plugin_site(tmp_path / "site", pyproject)
    (dist,) = importlib.metadata.distributions(path=[str(site)])
    want = tomllib.loads(pyproject.read_text())["project"]
    assert (dist.metadata["Name"], dist.version) == (want["name"], want["version"])
    assert {(e.group, e.name, e.value) for e in dist.entry_points} == {
        (g, k, v) for g, points in want["entry-points"].items() for k, v in points.items()}
    assert ("vllm.general_plugins", "verity_vllm", "verity_vllm.recorder.plugin:register") in {
        (e.group, e.name, e.value) for e in dist.entry_points}


def test_the_launch_unsets_what_the_header_states_and_refuses_an_arm_that_ran_no_recorder(tmp_path: Path) -> None:
    environ = {"PATH": "/bin", "NCCL_ALGO": "ring", "VLLM_USE_V2_MODEL_RUNNER": "0"}
    R.unset(environ, {"NCCL_ALGO", "VLLM_USE_V2_MODEL_RUNNER", "VERITY_VLLM_RECORD"})
    assert environ == {"PATH": "/bin"}
    advice = tmp_path / "store" / "0" / "advice"
    with pytest.raises(RuntimeError, match="no recorder.*did not load the plugin verity_vllm"):
        R.recorded(advice, tmp_path / "recording.log")
    advice.parent.mkdir(parents=True)
    advice.write_bytes(b"")
    R.recorded(advice, tmp_path / "recording.log")


def test_the_command_refuses_an_arm_with_no_driver(tmp_path: Path) -> None:
    """`verity bench serving` runs bench.py as a module: a refusal raised in the benchmark is the command's exit 2."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[4]
    module = ".".join(B.HERE.relative_to(root).parts) + ".bench"
    p = subprocess.run([sys.executable, "-m", module, "serving", "--configuration", "c", "--arm", "poub", "--out",
                        str(tmp_path)], cwd=root, capture_output=True, text=True)
    assert (p.returncode, p.stderr) == (2, "verity bench serving: refused: --arm poub: its driver does not exist yet; "
                                           "serving measures recording\n")
