"""What these readers make of a record that leaves an optional field out: the field absent, null and empty read alike.

* `verity_vllm.pipeline.match_fold`: the Program writer's request table and instance rows list nothing for a request with no
  prompt ids or samples and an instance with no views.
* `verity_vllm.pipeline.global_program`: a component states its applicability at its record's top, else under `artifact`; a
  declaration without components, or without a sampler, is a greedy one; a weights record without `unresolved` or `checkpoint`
  lists none and names no directory; the command's summary states null for a block the result does not have.
* `verity_vllm.pipeline.build`: a workload without `requests` is a sampler batch of one; one without `sweep`, `variants` or
  `sampling` is greedy, or has the policy its requests state; a launch context without its by-step lengths has none; a Program
  with no correspondence annotation and a derive with no KV rewrite record none; a result without `tp` or `declared_derived` is
  a single-GPU manifest that declares nothing; the command's summary states null for a result without `target` or `artifact`.
"""
from __future__ import annotations

import gc
import json
from types import SimpleNamespace

import pytest

from verity_vllm import gc_tuning
from verity_vllm.pipeline import build as B
from verity_vllm.pipeline import cli
from verity_vllm.pipeline import global_program as GP
from verity_vllm.pipeline import match_fold as MF
from verity_vllm.program.frontend.target_profile import TargetProfile

SWEEP = {"sampling": "greedy", "sampling_params": {"top_k": 4}, "batch": 2, "sampling_seeds": [7, 8]}


@pytest.fixture(autouse=True)
def _the_collector_as_pytest_has_it(monkeypatch):
    """`build`, `manifest` and `global-program` tune the collector of the process their `main` runs in, which here is pytest's:
    `tune` is stood in for, and a command that reads it from anywhere else fails the test that ran it.  Each test runs one over
    the process's first threshold, so a command that tunes fails it in a process that is tuned already too."""
    monkeypatch.setattr(gc_tuning, "tune", lambda: None)
    before = gc.get_threshold()
    held = (before[0] + 1, before[1], before[2])
    gc.set_threshold(*held)
    yield
    after = gc.get_threshold()
    gc.set_threshold(*before)
    assert after == held, "a command's `main` tuned this process's collector: it does not read `verity_vllm.gc_tuning.tune`"


class _Engine:
    cp = {"repo": "tiny/model", "revision": "abc"}


def _fold(**stated) -> SimpleNamespace:
    """A fold result that holds no Program: what the Program writer reads of it for `instances.jsonl`."""
    return SimpleNamespace(program=None, body=None, digest="d" * 64, accesses=None, **stated)


def test_the_program_writer_lists_nothing_for_a_request_without_ids_or_samples_and_an_instance_without_views(tmp_path, monkeypatch):
    monkeypatch.setenv(MF.INSTANCES_FORM_ENV, "runs")
    requests = [{"request_id": "r0", "prompt_token_ids": [1, 2, 3], "max_tokens": 4}, {"request_id": "r1", "prompt_token_ids": None},
                {"request_id": "r2", "prompt_token_ids": []}, {"request_id": "r3"}, {"prompt_token_ids": [9]}]
    instances = [{"step": 0, "name": "a"}, {"step": 1, "name": "b", "operand_views": None, "output_views": []},
                 {"step": 2, "name": "c", "operand_views": [{"alloc": 1}], "output_views": [{"alloc": 2}, {"alloc": 3}]}]
    table = {}
    for name, sampled in (("none", {}), ("null", {"sampled": None}), ("empty", {"sampled": {}}),
                          ("some", {"sampled": {"r0": [5, 6], "r1": [], "r2": None, None: [1]}})):
        d = tmp_path / name
        d.mkdir()
        written = MF.persist_program(_fold(requests=requests, instances=instances, **sampled), d, profile_name="toy", log_path="log")
        assert written == {"instances": {"path": str(d / "instances.jsonl"), "bytes": (d / "instances.jsonl").stat().st_size, "n": 3,
                                         "operand_refs_form": "runs"}}
        head, *rows = [json.loads(line) for line in (d / "instances.jsonl").read_text().splitlines()]
        assert [(r["operand_views"], r["output_views"]) for r in rows] == [([], []), ([], []), ([{"alloc": 1}], [{"alloc": 2}, {"alloc": 3}])]
        assert [(r["index"], r["request_id"], r["prompt_len"], r["max_tokens"]) for r in head["requests"]] == [
            (0, "r0", 3, 4), (1, "r1", 0, None), (2, "r2", 0, None), (3, "r3", 0, None), (4, None, 1, None)]
        table[name] = [r["served_samples"] for r in head["requests"]]
    assert table == {"none": [0] * 5, "null": [0] * 5, "empty": [0] * 5, "some": [2, 0, 0, 0, 1]}
    for name, absent in (("no requests", {}), ("null requests", {"requests": None}), ("empty requests", {"requests": []})):
        d = tmp_path / name
        d.mkdir()
        MF.persist_program(_fold(instances=[], **absent), d, profile_name="toy", log_path="log")
        assert json.loads((d / "instances.jsonl").read_text())["requests"] == []


@pytest.mark.parametrize("sampled", [{}, {"sampled": None}, {"sampled": {}}, {"sampled": {"r0": [5]}}])
def test_the_program_writer_looks_a_request_s_id_up_whether_or_not_the_fold_sampled(sampled, tmp_path):
    """An id that is no key raises where it is looked up, in the fold's samples or in the empty table of a fold with none; a
    prompt with no length raises first."""
    with pytest.raises(TypeError, match="unhashable type: 'list'"):
        MF.persist_program(_fold(requests=[{"request_id": ["r0"]}], instances=[], **sampled), tmp_path, profile_name="toy", log_path="log")
    with pytest.raises(TypeError, match="object of type 'int' has no len"):
        MF.persist_program(_fold(requests=[{"request_id": ["r0"], "prompt_token_ids": 7}], instances=[], **sampled), tmp_path,
                           profile_name="toy", log_path="log")


APPLICABILITY = {"components": {"num_sms": 132}}


@pytest.mark.parametrize("result, artifact, want", [
    ({"applicability": APPLICABILITY}, None, APPLICABILITY),
    ({"artifact": {"applicability": APPLICABILITY}}, None, APPLICABILITY),
    ({"applicability": {}, "artifact": {"applicability": APPLICABILITY}}, None, APPLICABILITY),
    ({"applicability": APPLICABILITY, "artifact": {"applicability": {"other": 1}}}, None, APPLICABILITY),
    ({}, {"applicability": APPLICABILITY}, APPLICABILITY),
    ({"artifact": None}, {"artifact": {"applicability": APPLICABILITY}}, APPLICABILITY),
    ({"artifact": {}}, None, {}), ({"artifact": {"applicability": None}}, {"applicability": None, "artifact": {}}, {}),
    (None, None, {}),
])
def test_a_component_states_its_applicability_at_its_record_s_top_else_under_artifact(tmp_path, result, artifact, want):
    for name, doc in (("result.json", result), ("artifact.json", artifact)):
        if doc is not None:
            (tmp_path / name).write_text(json.dumps(doc))
    assert GP.component_applicability(str(tmp_path)) == want


@pytest.mark.parametrize("app", [{}, {"components": None}, {"components": {}}, {"components": {"sampler": None}},
                                 {"components": {"sampler": "top-p"}}, {"components": {"sampler": {}}},
                                 {"components": {"sampler": {"kind": None}}}, {"components": {"sampler": {"kind": "greedy"}}}])
def test_a_declaration_without_components_or_without_a_stochastic_sampler_declares_no_split_geometry(app):
    assert GP.sampler_geometry(app, []) is None


@pytest.mark.parametrize("components, num_sms", [
    ({"num_sms": 132, "sampler": {"kind": "stochastic", "geometry": {"num_sms": 7}}}, 132),
    ({"sampler": {"kind": "stochastic", "geometry": {"num_sms": 132}}}, 132),
    ({"num_sms": None, "sampler": {"kind": "stochastic", "geometry": {"num_sms": 132, "other": 1}}}, 132),
    ({"sampler": {"kind": "stochastic"}}, None), ({"sampler": {"kind": "stochastic", "geometry": None}}, None),
    ({"sampler": {"kind": "stochastic", "geometry": {}}}, None), ({"sampler": {"kind": "stochastic", "geometry": [132]}}, None),
])
def test_a_stochastic_sampler_s_sm_count_is_the_components_else_its_own_geometry_s_else_a_refusal(components, num_sms):
    out = GP.sampler_geometry({"components": components}, [])
    assert out is not None and out["num_sms"] == num_sms
    assert ("refusal" in out and "splits" not in out) if num_sms is None else out["splits"] > 0


def _weights_record(tmp_path, name: str, **stated) -> dict:
    d = tmp_path / name
    d.mkdir()
    (d / "weights_of_record.json").write_text(json.dumps({"root_of_record": "A" * 64, "program_digest": "d" * 64, "complete": True, **stated}))
    return {"dir": str(d), "recorded_digest": "d" * 64}


@pytest.mark.parametrize("stated, unresolved, directory", [
    ({}, [], None), ({"unresolved": None, "checkpoint": None}, [], None), ({"unresolved": [], "checkpoint": {}}, [], None),
    ({"checkpoint": {"all_shards_pinned": True}}, [], None),
    ({"checkpoint": {"all_shards_pinned": True, "dir": "/ck"}}, [], "/ck"),
    ({"unresolved": ["model.w"], "checkpoint": {"dir": "/ck"}}, ["model.w"], "/ck"),
])
def test_a_weights_record_without_unresolved_or_checkpoint_lists_none_and_names_no_directory(tmp_path, stated, unresolved, directory):
    out = GP.weights_of_record_binding({"8,3": _weights_record(tmp_path, "c", **stated)})
    entry = out["components"]["8,3"]
    assert (entry["unresolved"], entry["checkpoint_dir"]) == (unresolved, directory)
    pinned = (stated.get("checkpoint") or {}).get("all_shards_pinned") is True
    assert (out["refusal"] is None) == (pinned and not unresolved)
    assert ("self-contradicting" in out["refusal"]) if unresolved else (pinned or "pinned shards" in out["refusal"])


RESULT = {"ok": True, "workload_digest": "w" * 128, "gates": 10, "input_gates": 4, "requests": [{}, {}], "descriptor": {"bytes": 99},
          "cost": {"units": 3}}
SUMMARY = {"workload_digest": "w" * 128, "gates": 10, "input_gates": 4, "requests": 2, "descriptor_bytes": 99, "cost": {"units": 3}}
NO_BLOCK = {"eos_token_ids": None, "lag": None, "async_scheduling": None, "moe_construction": None, "moe_block_present": None}


@pytest.mark.parametrize("blocks, stated", [
    ({}, NO_BLOCK), ({"stop_rule": None, "lag": None, "moe_construction": None}, NO_BLOCK),
    ({"stop_rule": {}, "lag": {}, "moe_construction": {}}, NO_BLOCK),
    ({"stop_rule": {"eos_token_ids": [2]}, "lag": {"value": 1}, "moe_construction": {"moe_block_present": False}},
     {**NO_BLOCK, "eos_token_ids": [2], "lag": 1, "moe_block_present": False}),
    ({"stop_rule": {"eos_token_ids": [2, 7], "rule": "r"}, "lag": {"value": 0, "async_scheduling": True},
      "moe_construction": {"value": "block", "moe_block_present": True}},
     {"eos_token_ids": [2, 7], "lag": 0, "async_scheduling": True, "moe_construction": "block", "moe_block_present": True}),
])
def test_the_workload_program_s_summary_states_null_for_a_block_its_result_does_not_have(tmp_path, monkeypatch, capsys, blocks, stated):
    monkeypatch.setattr(GP, "build", lambda *_a, **_k: {**RESULT, **blocks})
    (tmp_path / "w.json").write_text("{}")
    a = cli.parse(GP, ["--workload", str(tmp_path / "w.json"), "--derived", str(tmp_path), "--out", str(tmp_path)], {})
    assert GP.main(a) == 0
    assert json.loads(capsys.readouterr().out) == {**SUMMARY, **stated}
    monkeypatch.setattr(GP, "build", lambda *_a, **_k: {"ok": False, "reason": "refused", "message": "why"})
    assert GP.main(a) == 4 and json.loads(capsys.readouterr().out) == {"reason": "refused", "message": "why"}


UNSTATED: list[dict] = [{}, {"requests": None}, {"requests": []}]


@pytest.mark.parametrize("doc", UNSTATED)
def test_the_sampler_geometry_of_a_workload_that_states_no_request_is_a_batch_of_one_s(doc, tmp_path):
    wl = tmp_path / "wl.json"
    wl.write_text(json.dumps(doc))
    policy: dict = {"kind": "stochastic", "seeded": True, "workload": str(wl)}
    assert B.sampler_geometry(policy, TargetProfile.default().with_overrides(num_sms=142)) is None
    assert policy["geometry"]["num_sms"] == 142 and policy["splits"] == policy["geometry"]["splits"]


@pytest.mark.parametrize("doc", [{}, {"sweep": None, "variants": None, "sampling": None}, {"sweep": {}, "variants": {}, "sampling": {}}])
def test_the_policy_of_a_workload_that_states_no_sweep_no_variant_and_no_sampling_is_its_requests(doc, tmp_path):
    wl = tmp_path / "wl.json"
    wl.write_text(json.dumps(doc))
    assert B.sampling_policy(None, str(wl)) == {"kind": "greedy", "source": "workload", "workload": str(wl)}
    wl.write_text(json.dumps({**doc, "requests": [{"variant": "v", "seed": 7}]}))
    seeded = B.sampling_policy(None, str(wl))
    assert (seeded["kind"], seeded["temperature"], seeded["label"]) == ("stochastic", 1.0, "v"), "a variant the workload does not define"
    wl.write_text(json.dumps({**doc, "sampling": {"variant": "v"}}))
    assert B.sampling_policy(None, str(wl))["kind"] == "greedy", "a top variant the workload does not define, and no request"
    wl.write_text(json.dumps({**doc, "sampling": {"variant": "v"}, "variants": {"v": {"temperature": 0.5}}}))
    assert B.sampling_policy(None, str(wl))["temperature"] == 0.5


@pytest.mark.parametrize("named", [{}, {"variants": None}, {"variants": {}}, {"variants": {"v": {"temperature": 0.5}}}])
def test_a_variant_s_name_is_looked_up_whether_or_not_the_workload_names_a_policy(named, tmp_path):
    """A name that is no key raises where it is looked up, in the workload's named policies or in the empty table of a workload
    with none, for a request's variant and for the workload's own."""
    wl = tmp_path / "wl.json"
    for doc in ({"requests": [{"variant": ["v"]}]}, {"sampling": {"variant": ["v"]}}):
        wl.write_text(json.dumps({**named, **doc}))
        with pytest.raises(TypeError, match="unhashable type: 'list'"):
            B.sampling_policy(None, str(wl))


@pytest.mark.parametrize("params", [{}, {"sampling_params": None}, {"sampling_params": {}}])
def test_a_sweep_that_states_no_sampling_parameters_samples_at_the_defaults(params, tmp_path):
    wl = tmp_path / "wl.json"
    wl.write_text(json.dumps({"sweep": {"sampling": "stoch-t1-p1", **params}}))
    policy = B.sampling_policy(None, str(wl))
    assert (policy["kind"], policy["temperature"], policy["top_p"], policy["top_k"], policy["label"]) == ("stochastic", 1.0, 1.0, 0, "stoch-t1-p1")


@pytest.mark.parametrize("launch", [{"conflict": True}, {"conflict": True, "max_seqlen_q_by_step": None},
                                    {"conflict": True, "max_seqlen_q_by_step": {}}])
def test_a_launch_context_that_states_no_length_by_step_conditions_on_none(launch):
    cond = B.applicability_conditions(TargetProfile.default(), {}, {}, {}, launch=launch)
    assert cond["launch_context"] == {"max_seqlen_q_by_step": {}, "conflict": True}
    stated = B.applicability_conditions(TargetProfile.default(), {}, {}, {}, launch={**launch, "max_seqlen_q_by_step": {3: 9, 1: 4}})
    assert stated["launch_context"]["max_seqlen_q_by_step"] == {"1": 4, "3": 9}


@pytest.mark.parametrize("unstated", [{}, {"tp": None, "declared_derived": None}, {"tp": {}, "declared_derived": {}}])
def test_the_construction_manifest_of_a_result_that_states_no_tp_and_no_declaration_is_a_single_gpu_one(unstated, tmp_path):
    B._write_manifest(str(tmp_path), {"LP": 4, **unstated})
    m = json.loads((tmp_path / "construction_manifest.json").read_text())
    assert (m["structural_inputs"]["tp"], m["structural_inputs"]["rank"], m["tp"], m["declared"], m["derived"]) == (1, 0, None, None, None)
    tp = {"world": 2, "rank": 1, "collectives": {"record": [1], "n": 3}}
    B._write_manifest(str(tmp_path), {"tp": tp, "declared_derived": {"declared": {"a": 1}, "derived": {"b": 2}}})
    m = json.loads((tmp_path / "construction_manifest.json").read_text())
    assert (m["structural_inputs"]["tp"], m["structural_inputs"]["rank"], m["declared"], m["derived"]) == (2, 1, {"a": 1}, {"b": 2})
    assert m["tp"] == {"world": 2, "rank": 1, "collectives": {"n": 3}}


@pytest.mark.parametrize("unstated", [{}, {"target": None, "artifact": None}, {"target": {}, "artifact": {}}])
def test_the_build_command_s_summary_states_null_for_a_result_with_no_target_and_no_artifact(unstated, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "run", lambda *args, **kw: {"ok": False, **unstated})
    assert B.main(B.Options(out=str(tmp_path / "out"))) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["target"] == {"declared": None, "applied": None} and summary["artifact_identity"] is None
    stated = {"ok": False, "target": {"declared": {"d": 1}, "applied": {"a": 2}, "host": "h"}, "artifact": {"identity": "i" * 64}}
    monkeypatch.setattr(B, "run", lambda *args, **kw: stated)
    assert B.main(B.Options(out=str(tmp_path / "out"))) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["target"] == {"declared": {"d": 1}, "applied": {"a": 2}} and summary["artifact_identity"] == "i" * 64
