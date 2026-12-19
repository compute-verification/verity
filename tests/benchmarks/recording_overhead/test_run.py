"""The recording overhead's pure parts: the arguments, the server's flags and environment, the workload and the figures."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("recording_overhead_run", Path(__file__).resolve().parents[3] / "benchmarks/recording_overhead/run.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_the_arguments_need_a_configuration_and_positive_sizes() -> None:
    a = R.parse(["--configuration", "c", "--checkpoint", "/ck", "--out", "/o"])
    assert (a.configuration, a.checkpoint, a.blocks, a.requests) == ("c", Path("/ck"), "0", 64)
    for argv in ([], ["--configuration", "c", "--checkpoint", "/ck", "--out", "/o", "--requests", "0"]):
        with pytest.raises(SystemExit):
            R.parse(argv)


def test_engine_arguments_become_the_servers_flags() -> None:
    assert R.flags({"tensor_parallel_size": 8, "enable_prefix_caching": True, "async_scheduling": False,
                    "speculative_config": None, "compilation_config": {"mode": "NONE", "cudagraph_mode": "PIECEWISE"}}) == [
        "--tensor-parallel-size", "8", "--enable-prefix-caching", "--no-async-scheduling", "--compilation-config",
        '{"cudagraph_mode": "PIECEWISE", "mode": "NONE"}']


def test_serving_captures_graphs_at_the_configurations_sizes_or_runs_eager() -> None:
    base = {"model": "m", "compilation_config": {"mode": "NONE"}}
    assert R.serving(base, (1, 2, 4))["compilation_config"] == {"mode": "NONE", "cudagraph_capture_sizes": [1, 2, 4]}
    assert R.serving(base, ())["enforce_eager"] is True and base == {"model": "m", "compilation_config": {"mode": "NONE"}}


def test_only_the_recording_arm_sets_the_plugins_variable() -> None:
    base = {"PATH": "/bin", "REC": "left over"}
    plain = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", None)
    recording = R.environment(base, {"V": "1"}, ("BI", "0"), "REC", R.recording("c", Path("/s"), 64))
    assert plain == {"PATH": "/bin", "V": "1", "BI": "0"}
    assert json.loads(recording.pop("REC")) == {"configuration": "c", "store": "/s", "every_steps": 64,
                                                 "extensions": "verity_vllm.extensions:DEFAULT"}
    assert recording == plain


def test_both_arms_send_the_same_requests_for_one_seed() -> None:
    one, two = R.bodies("m", 3, 5, 7, 100, 1), R.bodies("m", 3, 5, 7, 100, 1)
    assert one == two and one != R.bodies("m", 3, 5, 7, 100, 2)
    assert [b["seed"] for b in one] == [1, 2, 3]
    assert all(len(b["prompt"]) == 5 and max(b["prompt"]) < 100 and b["max_tokens"] == 7 and b["ignore_eos"] and "min_tokens" not in b for b in one)


def test_the_figures_and_the_cost() -> None:
    plain = R.summary([(1.0, 10), (2.0, 10), (3.0, 10)], 2.0)
    assert plain == {"requests": 3, "output_tokens": 30, "wall_s": 2.0, "tokens_per_s": 15.0, "latency_p50_s": 2.0,
                     "latency_p90_s": pytest.approx(2.8), "latency_max_s": 3.0}
    recorded = R.summary([(1.5, 10), (3.0, 10), (4.5, 10)], 2.5)
    c = R.cost(plain, recorded)
    assert c["throughput_ratio"] == pytest.approx(0.8) and c["extra_percent"] == pytest.approx(25.0)
    assert c["latency_p50_ratio"] == pytest.approx(1.5)


def test_blocks_are_chosen_by_index() -> None:
    assert R.chosen("all", 3) == [0, 1, 2] and R.chosen("2,0", 3) == [2, 0]
    with pytest.raises(ValueError, match="3 blocks"):
        R.chosen("3", 3)
