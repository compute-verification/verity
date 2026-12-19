"""`verity bench prove` as a command: its runner, the Lean verifier's runner's record read by the table, what a
runner records under a research run, the marks and target of the recorded figures, and the validation."""

from __future__ import annotations


import pytest
from prove_helpers import (
    REPO,
    _outside_a_research_run,  # noqa: F401  (autouse)
    designed,
    fixture,
    recorded,
)
from verity_bench import kit
from verity_bench import prove as P
from verity_bench import prove_records as R

# ---- the command ---------------------------------------------------------------------------------------------------------------


def test_the_proving_totals_marks_give_the_plans_own_prices_where_its_record_states_them(tmp_path):
    mix = fixture("mix.json")
    s, _ = recorded(tmp_path, cells=[c | {"prove_s": 0.002 * c["taken"]} for c in mix["cells"]])
    doc = R.build("spot", "glm53", store=s.fresh(), root=REPO)
    head, seconds = R.measurements(doc, {"a/x": "gpus_per_serving_gpu", "a/y": "gpu_seconds_per_token"})
    marks = [head["inputs"][1], seconds["inputs"][0]]
    planned = doc["totals"]["planned"]
    assert [m.rsplit("; ", 1)[1] for m in marks] == [
        f"at the sampling plan's own prices, which its planner sized the sample at: {planned[k]:.6g}"
        for k in ("gpus_per_serving_gpu", "gpu_seconds_per_token")]


def test_the_prover_gpus_a_serving_gpu_take_the_weaker_of_provings_and_the_serving_rates_marks(tmp_path):
    """The headline is the proving total over a stated serving rate, so its mark is the weaker of the two's (measured,
    then partial, then modeled), and its inputs list both; the proving GPU-seconds keep proving's own."""

    mix = fixture("mix.json")
    s, _ = recorded(tmp_path, cells=[c | {"prove_s": 0.002 * c["taken"]} for c in mix["cells"]])
    doc = R.build("spot", "glm53", store=s.fresh(), root=REPO)
    assert R.STRENGTH == ("measured", "partial", "modeled") and set(R.STRENGTH) == set(kit.MARKS)
    metrics = {"a/x": "gpus_per_serving_gpu", "a/y": "gpu_seconds_per_token"}
    for proving, missing, serving, weaker in (("measured", [], "modeled", "modeled"), ("measured", [], "measured", "measured"),
                                              ("measured", ["t"], "measured", "partial"), ("modeled", [], "measured", "modeled"),
                                              ("measured", ["t"], "modeled", "modeled")):
        given = doc | {"totals": doc["totals"] | {"status": proving, "missing": missing},
                       "serving": doc["serving"] | {"status": serving}}
        head, seconds = R.measurements(given, metrics)
        own = "partial" if missing else proving
        assert (head["mark"], seconds["mark"]) == (weaker, own), (proving, missing, serving)
        assert head["inputs"][0] == weaker and head["inputs"][1].startswith(f"proving: {own}")
        assert head["inputs"][2].startswith(f"serving rate ({serving}, a stated input): ")
        assert seconds["inputs"][0].startswith(own)
        w = kit.writer(tmp_path / f"{proving}-{len(missing)}-{serving}")
        assert w.measurement(**head)["inputs"] == head["inputs"] and w.measurement(**seconds)["mark"] == own


def test_the_prover_gpus_a_serving_gpu_carry_the_goals_target_and_meet_it_at_or_under_it(tmp_path):
    """Both prover GPUs a serving GPU carry the goal's target, lower being better: a value at or under it `meets` it,
    one over it `misses` it, and a figure with no value carries the target and no verdict. The kit writes both."""

    s, _ = recorded(tmp_path)
    designed(s, tmp_path)
    doc = R.build("spot", "glm53", store=s.fresh(), root=REPO)
    metrics = {"a/x": "gpus_per_serving_gpu", "a/r": R.AT_RECORD, "a/y": "gpu_seconds_per_token"}
    target = R.GPUS_PER_SERVING_GPU_TARGET
    for value, verdict in ((target, "meets"), (0.9 * target, "meets"), (1.1 * target, "misses")):
        given = doc | {"totals": doc["totals"] | {"gpus_per_serving_gpu": value},
                       "at_record": doc["at_record"] | {"gpus_per_serving_gpu": value}}
        head, design, seconds = R.measurements(given, metrics)
        assert [(m["target"], m["verdict"]) for m in (head, design)] == [(target, verdict)] * 2, value
        assert "target" not in seconds and "verdict" not in seconds
        w = kit.writer(tmp_path / verdict / str(value))
        assert [(m["target"], m["verdict"]) for m in (w.measurement(**head), w.measurement(**design))] == [(target, verdict)] * 2
    unread = doc | {"at_record": doc["at_record"] | {"gpus_per_serving_gpu": None, "why": "no record"}}
    (design,) = R.measurements(unread, {"a/r": R.AT_RECORD})
    assert design["target"] == target and "verdict" not in design and design["value"] is None


def test_the_validation_fails_where_no_steady_state_row_prices_a_type_or_a_total_leaves_a_type_out():
    sources = [{"source": P.STEADY, "block_types": 3}, {"source": P.SINGLE, "block_types": 2}]
    doc = {"sources": sources, "totals": {"steady_time_share": 0.25, "missing": []}}
    assert R.validation(doc)[0] == "passed"
    status, detail = R.validation(doc | {"totals": {"steady_time_share": 0.25, "missing": [{"block": "X"}]}})
    assert status == "failed" and detail.endswith("; 1 block type(s) have no figure, and every total leaves them out")
    status, detail = R.validation(doc | {"sources": [{"source": P.STEADY, "block_types": 0}]})
    assert status == "failed" and detail.startswith("no steady-state row passed `accepted`, ")
    with pytest.raises(ValueError, match="no total of the table is named blocks_per_token"):
        R.measurements(doc, {"benchmarks/x": "blocks_per_token"})
