"""`compiler.epoch_circuit`: an epoch's circuit description compiled from its advice a record at a time."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from verity_vllm.compiler.epoch_circuit import (
    SCHEMA,
    Compiler,
    compile_records,
    read,
    sampling_kinds,
)
from verity_vllm.compiler.phi import Phi, workload_phi
from verity_vllm.compiler.step_needs import StepNeeds

CLASS_G_ROW = "glm53__fp8__h200__tp8__b8__i256__o32__mixed-arrivals__greedy__eager"
GREEDY = {"temperature": 0.0}
SEEDED = {"temperature": 0.7, "top_p": 0.95, "seed": 3}


@pytest.fixture(scope="module")
def phi():
    return workload_phi(CLASS_G_ROW, "GLM53")


def advice():
    """Two requests: a's 40-token prompt in one step, then both decode, a boundary between the steps."""
    return [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": {}},
            {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 40, "sampling": GREEDY},
            {"kind": "boundary", "boundary": 0, "before_step": 0},
            {"kind": "step", "step": 0, "rows": [["a", 0, 40]], "emitted": {"a": 1}, "finished": {}},
            {"kind": "arrive", "request": "b", "before_step": 1, "prompt_len": 8, "sampling": SEEDED},
            {"kind": "step", "step": 1, "rows": [["a", 40, 1], ["b", 0, 8]], "emitted": {"a": 1, "b": 1}, "finished": {}},
            {"kind": "boundary", "boundary": 1, "before_step": 2},
            {"kind": "step", "step": 2, "rows": [["a", 41, 1], ["b", 8, 1]], "emitted": {"a": 1, "b": 1},
             "finished": {"a": {"reason": "length"}}},
            {"kind": "step", "step": 3, "rows": [["a", 42, 1], ["b", 9, 1]], "emitted": {"b": 1}, "finished": {}},
            {"kind": "step", "step": 4, "rows": [["b", 10, 1]], "emitted": {"b": 1}, "finished": {"b": {"reason": "length"}}}]


def test_sampling_kinds_are_the_samplers_routes():
    assert sampling_kinds(GREEDY) == ("greedy",)
    assert sampling_kinds(SEEDED) == ("seeded", "top_p")
    assert sampling_kinds({"temperature": 1.0, "top_k": 20, "min_p": 0.1, "repetition_penalty": 1.1}) == (
        "random", "top_k", "min_p", "penalties")
    assert sampling_kinds({"temperature": 0.0, "top_k": 20, "presence_penalty": 0.5}) == ("greedy", "penalties")


def test_a_steps_units_are_what_the_decoder_calls_for_it(phi):
    """Each step's units by template are `StepNeeds.step`'s calls for the step's rows at its tokens, a gap where the
    decoder writes none; unit numbers run on from step to step, and a boundary opens the block its steps are in."""
    records = list(compile_records(phi, advice()))
    assert records[0] == {"kind": "header", "schema": SCHEMA, "ranks": 8}
    templates = {r["template"]: r for r in records if r["kind"] == "template"}
    steps = [r for r in records if r["kind"] == "step"]
    assert [(r["step"], r["block"]) for r in steps] == [(0, 0), (1, 0), (2, 1), (3, 1), (4, 1)]
    assert [r for r in records if r["kind"] == "boundary"] == [
        {"kind": "boundary", "boundary": 0, "before_step": 0}, {"kind": "boundary", "boundary": 1, "before_step": 2}]
    S = StepNeeds(phi)
    want = [S.step(40, 40, [(40, 0)], [], 1, {"greedy": 1}, True),
            S.step(9, 9, [(1, 40), (8, 0)], [], 2, {"greedy": 1, "seeded": 1, "top_p": 1}, True),
            S.step(2, 2, [(1, 41), (1, 8)], [], 2, {"greedy": 1, "seeded": 1, "top_p": 1}, True),
            S.step(2, 2, [(1, 42), (1, 9)], [], 2, {"greedy": 1, "seeded": 1, "top_p": 1}, True),
            S.step(1, 1, [(1, 10)], [], 1, {"seeded": 1, "top_p": 1}, True)]
    seen: Counter[int] = Counter()
    for step, need in zip(steps, want):
        got = {}
        for t, n, at in step["units"]:
            assert at == seen[t]
            seen[t] += n
            got[templates[t].get("id") or templates[t].get("what") or templates[t]["ids"][0]] = n
        called: Counter[str] = Counter()
        for nd, n in need.items():
            called[nd.id] += n
        assert got == called
    assert all(("gap" in t) != ("id" in t or "ids" in t) for t in templates.values())


def test_the_embeddings_template_names_each_ranks_shard(phi):
    records = list(compile_records(phi, advice()))
    shards = [r["ids"] for r in records if r["kind"] == "template" and "ids" in r]
    assert len(shards) == 1 and len(shards[0]) == 8 and len(set(shards[0])) == 8
    assert all(i.startswith("EmbeddingShard") for i in shards[0])


def test_a_description_reads_back_as_it_was_written(phi):
    records = list(compile_records(phi, advice()))
    d = read(records)
    assert d.ranks == 8 and [r["step"] for r in d.steps] == [0, 1, 2, 3, 4] and d.closed == {0}
    assert d.templates == {r["template"]: r for r in records if r["kind"] == "template"}
    t = next(r["template"] for r in records if r["kind"] == "template" and "ids" in r)
    assert [d.definition(t, rank) for rank in (0, 7)] == [d.templates[t]["ids"][0], d.templates[t]["ids"][7]]


def test_the_state_kept_is_the_open_requests(phi):
    """A request's sampling is dropped one step after it finishes, and nothing else grows with the steps."""
    c = Compiler(phi)
    for record in advice():
        c.feed(record)
    assert c.sampling == {"b": ("seeded", "top_p")} and c._finished == ["b"]
    templates = len(c.templates)
    c.feed({"kind": "arrive", "request": "c", "before_step": 5, "prompt_len": 1, "sampling": SEEDED})
    for s in range(5, 9):
        c.feed({"kind": "step", "step": s, "rows": [["c", s - 5, 1]], "emitted": {"c": 1}, "finished": {}})
    assert set(c.sampling) == {"c"} and len(c.templates) - templates <= 2


SERVED = {"scheduler": "AsyncScheduler", "max_num_seqs": 1024, "max_num_batched_tokens": 16384, "kv_cache_dtype": "fp8",
          "speculative": {"method": "mtp", "num_speculative_tokens": 5}}


def _served(phi: Phi, advice: list[dict]) -> tuple[dict[int, dict], dict[int, dict]]:
    doc = phi.to_json()
    target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": "b300-sxm-270gb"}
    made = list(compile_records(Phi.from_json({**doc, "target": target}), advice))
    return ({r["template"]: r for r in made if r["kind"] == "template"}, {r["step"]: r for r in made if r["kind"] == "step"})


def test_an_engine_drafting_over_an_fp8_cache_compiles_to_what_it_serves(phi):
    """Where the advice's header states MTP drafting over an fp8 cache, a decode step's units are the served engine's
    (`served_needs`): for a step the fold of the engine's log covers (`fixtures/served_needs_decode.json`), each rank's
    Definitions with the fold's Calls and no gap, its second request's start read less the rows the step before it rejected."""
    fixture = json.loads((Path(__file__).parent / "fixtures" / "served_needs_decode.json").read_text())
    folds = {f["rank"]: f for f in fixture["folds"] if f["step"] == 707}
    a, b = folds[0]["requests"]
    advice = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
              {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
              {"kind": "arrive", "request": "b", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
              {"kind": "step", "step": 0, "rows": [["a", a["start"] - 6, 6], ["b", b["start"] - 4, 6]],
               "emitted": {"a": 6, "b": 4}, "finished": {}},
              {"kind": "step", "step": 1, "rows": [["a", a["start"], 6], ["b", b["start"] + 2, 6]],
               "emitted": {"a": a["kept"], "b": b["kept"]}, "finished": {}}]
    templates, steps = _served(phi, advice)
    assert not any("gap" in t for t in templates.values())
    for rank, fold in folds.items():
        got: Counter[str] = Counter()
        for t, n, _ in steps[1]["units"]:
            got[templates[t]["id"] if "id" in templates[t] else templates[t]["ids"][rank]] += n
        assert got == Counter(fold["units"])


def test_a_prompts_chunk_past_topk_keys_compiles_with_no_gap_and_a_finish_reads_what_the_step_kept(phi):
    """A step holding a prompt's chunk past TOPK keys compiles with no gap, each of its rows a sparse MLA call a layer; a
    request finishing inside its verified tokens compiles with no gap where the record states what the step's sample kept, and
    to a gap of its later draft passes' rows where it does not."""
    step = {"kind": "step", "step": 1, "rows": [["a", 16384, 6]], "emitted": {"a": 2}, "finished": {"a": {"reason": "stop"}}}
    advice = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
              {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 16384, "sampling": GREEDY},
              {"kind": "step", "step": 0, "rows": [["a", 0, 16384]], "new": ["a"], "emitted": {"a": 1}, "finished": {}}]
    templates, steps = _served(phi, [*advice, step])
    gaps = [[templates[t]["route"] for t, _, _ in steps[s]["units"] if "gap" in templates[t]] for s in (0, 1)]
    assert gaps[0] == [] and gaps[1] and set(gaps[1]) <= {"dsa-sparse-mla-rows", "sparse-mla"}
    ids = [i for t, _, _ in steps[0]["units"] for i in ([templates[t]["id"]] if "id" in templates[t] else templates[t]["ids"])]
    assert any(i.startswith("SparseMlaE4m3Trtllm_v1{") for i in ids) and not any(i.startswith("RaggedMha") for i in ids)
    templates, steps = _served(phi, [*advice, {**step, "kept": {"a": 6}}])
    assert not any("gap" in templates[t] for t, _, _ in steps[1]["units"])


def test_at_one_rank_a_drafting_engine_compiles_to_what_it_serves(phi):
    """At one rank the compiler takes the served engine's needs too: for the checkpoint of `fixtures/served_needs_prefill.json`,
    a prompt's chunk of dense prefill compiles to the whole embedding table, no collective and no gap, with wires whose
    calls are its units."""
    prefill = json.loads((Path(__file__).parent / "fixtures" / "served_needs_prefill.json").read_text())
    doc = phi.to_json()
    target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": prefill["card"]}
    model = {**doc["model"], "hf_config": {**doc["model"]["hf_config"], **prefill["hf_config"]}}
    one = Phi.from_json({**doc, "model": model, "target": target, "tp": {"world": 1, "rank": 0},
                         "engine": {**doc["engine"], "tensor_parallel_size": 1}})
    compiler = Compiler(one)
    made = [r for rec in [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
                          {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 8, "sampling": GREEDY},
                          {"kind": "step", "step": 0, "rows": [["a", 0, 8]], "emitted": {"a": 1}, "finished": {}}]
            for r in compiler.feed(rec)]
    assert compiler.served is not None and compiler.served.world == 1 and made[0]["ranks"] == 1
    templates = {r["template"]: r for r in made if r["kind"] == "template"}
    steps = [r for r in made if r["kind"] == "step" and r["units"]]
    assert [r["step"] for r in steps] == [0]
    ids = [templates[t].get("id") or templates[t]["ids"][0] for t, _, _ in steps[0]["units"] if "gap" not in templates[t]]
    assert not any("gap" in templates[t] for t, _, _ in steps[0]["units"])
    assert any(i.startswith("Embedding_") for i in ids) and not any(i.startswith(("EmbeddingShard", "AllReduce", "AllGather"))
                                                                    for i in ids)
    from verity_vllm.compiler.wiring import expand
    segments = {r["segment"]: r["units"] for r in made if r["kind"] == "segment"}
    wiring = next(r["items"] for r in made if r["kind"] == "wiring")
    called: Counter[str] = Counter()
    for definition, _, _, n in expand(wiring, segments, steps[0]["wires"]["params"], 0):
        if not definition.startswith("Const"):
            called[definition] += n
    assert called == Counter({templates[t].get("id") or templates[t]["ids"][0]: n for t, n, _ in steps[0]["units"]})


def test_a_decoding_steps_wires_are_its_units_in_the_folds_order(phi):
    """A served engine's decoding step is described with wires (`served_wires`): at each rank its calls by Definition, the
    constants the fold makes aside, are the step's units and the fold's Calls (`fixtures/served_needs_decode.json`); two
    steps of as many requests share one wiring, named once with its segments, and differ in their parameters alone; a prompt's
    chunk of dense prefill has a wiring of its own, whose calls are the step's units."""
    from verity_vllm.compiler.wiring import expand
    fixture = json.loads((Path(__file__).parent / "fixtures" / "served_needs_decode.json").read_text())
    folds = {f["rank"]: f for f in fixture["folds"] if f["step"] == 707}
    a, b = folds[0]["requests"]
    advice = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
              {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
              {"kind": "arrive", "request": "b", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
              {"kind": "arrive", "request": "c", "before_step": 0, "prompt_len": 8, "sampling": GREEDY},
              {"kind": "step", "step": 0, "rows": [["a", a["start"] - 6, 6], ["b", b["start"] - 4, 6]],
               "emitted": {"a": 6, "b": 4}, "finished": {}},
              {"kind": "step", "step": 1, "rows": [["a", a["start"], 6], ["b", b["start"] + 2, 6]],
               "emitted": {"a": a["kept"], "b": b["kept"]}, "finished": {}},
              {"kind": "step", "step": 2, "rows": [["c", 0, 8]], "new": ["c"], "emitted": {"c": 1}, "finished": {}}]
    doc = phi.to_json()
    target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": "b300-sxm-270gb"}
    made = list(compile_records(Phi.from_json({**doc, "target": target}), advice))
    templates = {r["template"]: r for r in made if r["kind"] == "template"}
    segments = {r["segment"]: r["units"] for r in made if r["kind"] == "segment"}
    wirings = {r["wiring"]: r["items"] for r in made if r["kind"] == "wiring"}
    steps = {r["step"]: r for r in made if r["kind"] == "step"}
    assert len(wirings) == 2 and len(segments) == sum(r["kind"] == "segment" for r in made)
    assert steps[0]["wires"]["wiring"] == steps[1]["wires"]["wiring"] != steps[2]["wires"]["wiring"]
    assert steps[0]["wires"]["params"] != steps[1]["wires"]["params"]

    def calls(step: dict, rank: int) -> tuple[list, Counter[str], Counter[str]]:
        units = expand(wirings[step["wires"]["wiring"]], segments, step["wires"]["params"], rank)
        called: Counter[str] = Counter()
        for definition, _, _, n in units:
            if not definition.startswith("Const"):
                called[definition] += n
        counted: Counter[str] = Counter()
        for t, n, _ in step["units"]:
            counted[templates[t]["id"] if "id" in templates[t] else templates[t]["ids"][rank]] += n
        return units, called, counted
    for rank, fold in folds.items():
        units, called, counted = calls(steps[1], rank)
        assert called == counted == Counter(fold["units"])
        assert units[0][0] == templates[next(t for t in templates if "ids" in templates[t])]["ids"][rank]
        _, called, counted = calls(steps[2], rank)
        assert called == counted and any(d.startswith("RaggedMhaTrtllm") for d in called)


def test_a_finishing_requests_step_is_wired_where_the_advice_states_its_kept_rows(phi):
    """A request's last step emits fewer tokens than its sample kept (it stops at its finish while the draft passes run on):
    where the step's record states the rows kept (``kept``), the step is wired with them as the request's parameter; a record
    of a trace older than ``kept`` leaves the step unwired, saying so."""
    def steps(last: dict) -> list[dict]:
        return [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
                {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
                {"kind": "arrive", "request": "b", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
                {"kind": "step", "step": 0, "rows": [["a", 3000, 6], ["b", 5000, 6]], "emitted": {"a": 6, "b": 6}, "finished": {}},
                {"kind": "step", "step": 1, "rows": [["a", 3006, 6], ["b", 5006, 6]], "finished": {"a": {"reason": "length"}}, **last}]
    _, wired = _served(phi, steps({"emitted": {"a": 2, "b": 3}, "kept": {"a": 4}}))
    assert "wires" in wired[1] and wired[1]["wires"]["params"][4:7] == [3006, 6, 4]
    _, old = _served(phi, steps({"emitted": {"a": 2, "b": 3}}))
    assert "wires" not in old[1] and "kept rows the advice does not state" in old[1]["unwired"]


def test_a_row_whose_keys_fill_its_class_reads_its_rows_unpadded(phi):
    """A row of an exact multiple of TOPK keys selects at a class it fills, so the concentrator reads its rows unpadded
    (`DsaButterflyRows`): a step whose rows cross such a row is wired with its calls the step's units at every rank; a pass
    whose first row past TOPK fills its class, before which the fold states the padding row, stays unwired, saying so."""
    from verity_vllm.compiler.wiring import expand

    def compiled(a: int, b: int) -> tuple[dict, dict, list, dict]:
        advice = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
                  {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
                  {"kind": "arrive", "request": "b", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
                  {"kind": "step", "step": 0, "rows": [["a", a, 6], ["b", b, 6]], "emitted": {"a": 6, "b": 6}, "finished": {}}]
        doc = phi.to_json()
        target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": "b300-sxm-270gb"}
        made = list(compile_records(Phi.from_json({**doc, "target": target}), advice))
        return ({r["template"]: r for r in made if r["kind"] == "template"},
                {r["segment"]: r["units"] for r in made if r["kind"] == "segment"},
                next((r["items"] for r in made if r["kind"] == "wiring"), []),
                next(r for r in made if r["kind"] == "step" and r["step"] == 0))
    templates, segments, wiring, step = compiled(3000, 4093)
    for rank in (0, 5):
        called: Counter[str] = Counter()
        for definition, _, _, n in expand(wiring, segments, step["wires"]["params"], rank):
            if not definition.startswith("Const"):
                called[definition] += n
        counted: Counter[str] = Counter()
        for t, n, _ in step["units"]:
            counted[templates[t]["id"] if "id" in templates[t] else templates[t]["ids"][rank]] += n
        assert called == counted
        assert any(d.startswith("DsaButterflyRows") and not d.startswith("DsaButterflyRowsPad") for d in called)
    refused = compiled(4095, 5000)[3]
    assert "wires" not in refused and "fills its class" in refused["unwired"]


def test_a_prompts_chunk_its_indexer_scores_in_groups_is_wired_with_its_groups_rows(phi):
    """A prompt's chunk whose logits do not fit the indexer's buffer (`served_wires.LOGITS_ELEMS` over its keys) is scored
    a group of rows at a time: alone in its step it is wired, its group's rows the last parameter; beside another request
    it stays unwired, saying so."""
    from verity_vllm.compiler.served_wires import LOGITS_ELEMS

    def steps(rows: list) -> dict[int, dict]:
        advice = [{"kind": "header", "schema": "verity-vllm/step-trace/v1", "config": SERVED},
                  {"kind": "arrive", "request": "a", "before_step": 0, "prompt_len": 50000, "sampling": GREEDY},
                  {"kind": "arrive", "request": "b", "before_step": 0, "prompt_len": 64, "sampling": GREEDY},
                  {"kind": "step", "step": 0, "rows": rows, "emitted": {"a": 1, "b": 6}, "finished": {}}]
        return _served(phi, advice)[1]
    alone = steps([["a", 28480, 13504]])[0]
    assert alone["wires"]["params"][-1] == LOGITS_ELEMS // (28480 + 13504)
    beside = steps([["b", 3000, 6], ["a", 28480, 13504]])[0]
    assert "wires" not in beside and "scores its rows in groups" in beside["unwired"]
