"""`predict.served_needs`: the served engine's step under MTP drafting, counted from the advice, against the fold of the engine's
logged calls: `fixtures/served_needs_decode.json` (steps of two and three decoding requests and of one request's first row, at
ranks 0 and 5 of eight), `fixtures/served_needs_prefill.json` (at one rank, of a smaller checkpoint, its config's departures
from GLM-5.3's: a prompt's first chunk, a chunk past TOPK keys, and a chunk beside two decoding requests) and
`fixtures/served_needs_prefill_tp8.json` (a prompt's first chunk at rank 0 of eight, and two prompts' short last chunks at ranks
0 and 5), each step with its advice-level rows and the fold's Calls of each Definition, a run of ids alike but in their first
static as one entry."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from verity_vllm.models.dense_generic import HF_CONFIG_DIR
from verity_vllm.dispatch.target_profile import TargetProfile
from verity_vllm.compiler.served_needs import (
    Request,
    ServedNeeds,
    capture_sizes,
    step_requests,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "served_needs_decode.json").read_text())
FOLDS = FIXTURE["folds"]
PREFILL = json.loads((Path(__file__).parent / "fixtures" / "served_needs_prefill.json").read_text())
PREFILL8 = json.loads((Path(__file__).parent / "fixtures" / "served_needs_prefill_tp8.json").read_text())


@pytest.fixture(scope="module")
def needs():
    config = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())
    target = TargetProfile(card="b300-sxm-270gb", batch_invariant=False)
    return {rank: ServedNeeds(config, world=FIXTURE["world"], rank=rank, target=target, capture_sizes=FIXTURE["capture_sizes"],
                              k=FIXTURE["k"]) for rank in sorted({f["rank"] for f in FOLDS})}


@pytest.fixture(scope="module")
def prefill_needs():
    config = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text()) | PREFILL["hf_config"]
    target = TargetProfile(card=PREFILL["card"], batch_invariant=False)
    return ServedNeeds(config, world=PREFILL["world"], rank=0, target=target, capture_sizes=capture_sizes(PREFILL["k"], 1024, 16384),
                       k=PREFILL["k"])


def _units(fold: dict) -> Counter:
    want = Counter(fold["units"])
    for template, lo, hi, calls in fold["runs"]:
        want.update({template.replace("#", str(v), 1): calls for v in range(lo, hi + 1)})
    return want


def _requests(fold: dict, *, fold_kept: bool) -> list[Request]:
    return [Request(r["start"], r["rows"], r["drafts"], r["fold_kept"] if fold_kept and "fold_kept" in r else r["kept"])
            for r in fold["requests"]]


def _ids(need: Counter) -> Counter:
    return Counter({n.id: c for n, c in need.items() if not n.gap})


@pytest.mark.parametrize("fold", FOLDS, ids=[f"step{f['step']}-rank{f['rank']}" for f in FOLDS])
def test_a_folded_step_needs_what_the_fold_states(needs, fold):
    """Each Definition's Calls at the step's launch equal the fold's, with the kept rows of a finishing request taken from the fold
    where the advice does not state them."""
    S = needs[fold["rank"]]
    assert S.launch(sum(r["rows"] for r in fold["requests"])) == fold["launch"]
    got = S.step(_requests(fold, fold_kept=True), fold["launch"])
    assert [n for n in got if n.gap] == []
    want = Counter(fold["units"])
    mine = _ids(got)
    differ = sorted((k, mine.get(k, 0), want.get(k, 0)) for k in mine.keys() | want.keys() if mine.get(k) != want.get(k))
    assert differ == []


@pytest.mark.parametrize("fold", PREFILL["folds"], ids=[f"step{f['step']}" for f in PREFILL["folds"]])
def test_a_folded_prefill_step_at_one_rank_needs_what_the_fold_states(prefill_needs, fold):
    """A prompt's chunk runs dense MHA where its rows have at most TOPK keys and sparse MLA past them, beside decoding requests'
    sparse MLA; at one rank the embedding is the whole table and nothing is reduced or gathered.  Each Definition's Calls at the
    step's launch equal the fold's."""
    S = prefill_needs
    assert S.launch(sum(r["rows"] for r in fold["requests"])) == fold["launch"]
    got = S.step(_requests(fold, fold_kept=False), fold["launch"])
    assert [n for n in got if n.gap] == []
    want, mine = _units(fold), _ids(got)
    differ = sorted((k, mine.get(k, 0), want.get(k, 0)) for k in mine.keys() | want.keys() if mine.get(k) != want.get(k))
    assert differ == []


@pytest.mark.parametrize("fold", PREFILL8["folds"], ids=[f"step{f['step']}-rank{f['rank']}" for f in PREFILL8["folds"]])
def test_a_folded_prefill_step_at_eight_ranks_needs_what_the_fold_states(needs, fold):
    """A prompt's chunk at a tensor-parallel rank launches past the rows FlashInfer's fused all-reduce norm takes, so each
    residual norm is the all-reduce of the chunk's rows and the fused add and norm of the launch's; its later draft passes, one
    row each, keep the fused call, as does a launch of short chunks within those rows, at the statics the target's device
    captured for its rows.  Each Definition's Calls at the step's launch equal the fold's."""
    S = needs[fold["rank"]]
    assert S.launch(sum(r["rows"] for r in fold["requests"])) == fold["launch"]
    got = S.step(_requests(fold, fold_kept=False), fold["launch"])
    assert [n for n in got if n.gap] == []
    want, mine = _units(fold), _ids(got)
    differ = sorted((k, mine.get(k, 0), want.get(k, 0)) for k in mine.keys() | want.keys() if mine.get(k) != want.get(k))
    assert differ == []


def test_a_finishing_requests_unstated_kept_rows_are_refused_in_place(needs):
    """A request finishing at a step emits fewer tokens than its draft passes continued from: from the advice alone, each later
    draft pass's selected rows of it are one refusal, and every other Call is the fold's."""
    fold = next(f for f in FOLDS if any("fold_kept" in r for r in f["requests"]))
    S, k = needs[fold["rank"]], FIXTURE["k"]
    got = S.step(_requests(fold, fold_kept=False), fold["launch"])
    r = next(r for r in fold["requests"] if "fold_kept" in r)
    assert {(n.route, n.id): c for n, c in got.items() if n.gap} == {
        ("dsa-sparse-mla-rows", f"row{{KEYS={r['start'] + 1}..{r['start'] + r['drafts'] + 1}}}"): k - 1}
    want = Counter(fold["units"])
    unstated = next(i for i in want if i.startswith(f"DsaButterflyRowsPad_v1{{T={r['start'] + r['fold_kept']},"))
    want[unstated] -= k - 1
    mine = _ids(got)
    differ = sorted((i, mine.get(i, 0), want.get(i, 0)) for i in mine.keys() | want.keys() if mine.get(i, 0) != want.get(i, 0))
    assert differ == []


def test_a_prefill_this_does_not_count_refuses_the_step(needs):
    """Dense prefills of which some have context and some none are refused, one gap a prefill; the step's launch-wide counts
    read their rows, so it needs nothing else.  A prompt's chunk with a row past TOPK keys is counted, every row of the step
    as sparse MLA: over the fp8 cache vLLM has no masked MHA."""
    S = needs[0]
    decode = Request(44890, 6, 5, 3)
    got = S.step([Request(0, 100, 0, 1), Request(500, 100, 0, 1)], S.launch(200))
    assert {(n.route, n.id): c for n, c in got.items()} == {
        ("dsa-dense-prefill", "prefill{ROWS=100,KEYS=100}"): 1, ("dsa-dense-prefill", "prefill{ROWS=100,KEYS=600}"): 1}
    got = S.step([decode, Request(76480, 12, 0, 1)], S.launch(18))
    assert got and not any(n.gap for n in got)
    got = S.step([decode, Request(0, 16378, 0, 1)], S.launch(16384))
    assert not any(n.gap for n in got) and not any(n.id.startswith("RaggedMha") for n in got)
    assert sum(c for n, c in got.items() if n.id.startswith("SparseMlaE4m3Trtllm_v1{")) == 16384 * (S.NL + 1) + 2 * (S.k - 1)


def test_a_launch_the_fused_call_takes_binds_the_target_devices_captured_entry(needs):
    """FlashInfer's fused all-reduce norm takes a launch of up to `tp_allreduce.fused_max_tokens` rows on the target's device:
    the norm is the binding of the fused entry that device captured over the launch's rows, and a launch past the fused call's
    rows is the plain all-reduce and the fused add and norm.  The same rows on another target bind that device's entry."""
    S = needs[0]
    got = {rows: S.step([Request(0, rows, 0, 1)], S.launch(rows)) for rows in (150, 640)}
    assert not any(n.gap for need in got.values() for n in need)
    fused = {rows: sorted(n.id for n in need if n.id.startswith("AllReduceRmsNorm")) for rows, need in got.items()}
    # the one-row draft passes keep the fused call at any launch of the target pass
    one_row = "AllReduceRmsNormTrtllm_v1{WORLD=8,N=6144,SHOT=1,CLUSTER=4,EPS=1e-05,FMA=True}"
    assert fused == {150: ["AllReduceRmsNormTrtllm_v1{WORLD=8,N=6144,SHOT=1,CLUSTER=1,EPS=1e-05,FMA=True}", one_row], 640: [one_row]}
    config = json.loads((HF_CONFIG_DIR / "GLM53.config.json").read_text())
    other = ServedNeeds(config, world=FIXTURE["world"], rank=0, target=TargetProfile(card="h200-sxm-141gb", batch_invariant=False),
                        capture_sizes=FIXTURE["capture_sizes"], k=FIXTURE["k"])
    step = other.step([Request(0, 6, 0, 1)], other.launch(6))
    ids = {n.id for n in step if n.id.startswith("AllReduceRmsNorm")}
    assert ids == {"AllReduceRmsNormMnnvl_v1{WORLD=8,N=6144,SHOT=1,CLUSTER=8,EPS=1e-05,FMA=True}"}
    # the H200's step binds its own rows and names each operation it has none for, never the B300's
    assert {n.route for n in step if n.gap} == {"attention.latent_cache", "attention.query_quant", "indexer.query_quant",
                                                "attention.sparse_mla", "moe_experts", "moe_experts.input_quant"}
    assert all("sm_90" in n.gap for n in step if n.gap)
    assert not {n.route for n in step} & {"ScaledMmMxf8Rows", "DsaMqaLogitsBlackwell", "MoeFfnTrtllm", "SparseMlaE4m3Trtllm"}
    assert {n.route for n in step if n.route.startswith("FlashInferFp8") or n.route.startswith("DeepGemmFp8")} == {"FlashInferFp8Linear"}


def test_the_capture_sizes_are_vllms_for_the_engines_limits():
    """vLLM's sizes for an engine of 1,024 requests and 16,384 batched tokens drafting k tokens: the fold's launches."""
    assert list(capture_sizes(FIXTURE["k"], 1024, 16384)) == FIXTURE["capture_sizes"]
    assert capture_sizes(0, 4, 64) == (1, 2, 4, 8)


def test_an_advice_steps_requests_are_read_with_the_step_before_it():
    """A decoding request's stated start is corrected by the rows the step before it rejected; a request the step admits, or
    whose rows start inside its prompt, runs a prompt's rows with no draft; a finishing request's kept rows are the record's
    ``kept``, and unstated without it; a request whose rows ran after it finished has the kept rows the record states."""
    prompts = {"a": 40, "b": 40, "c": 9, "d": 40, "e": 40}
    before = {"kind": "step", "step": 6, "rows": [["a", 100, 6], ["b", 200, 6], ["e", 300, 6]], "emitted": {"a": 6, "b": 2, "e": 1},
              "kept": {"e": 4}, "finished": {"e": {"reason": "stop"}}}
    step = {"kind": "step", "step": 7, "rows": [["a", 106, 6], ["b", 206, 6], ["c", 8, 1], ["d", 0, 40], ["e", 306, 6]], "new": ["d"],
            "emitted": {"a": 3, "b": 2, "c": 1}, "finished": {"b": {"reason": "stop"}}}
    greedy = {"a": True, "b": True, "c": False, "d": True, "e": True}
    assert step_requests(step, before, prompts, greedy) == [
        Request(106, 6, 5, 3), Request(202, 6, 5, None), Request(8, 1, 0, 1, False), Request(0, 40, 0, None),
        Request(304, 6, 5, None)]
    stated = {**step, "kept": {"b": 6, "e": 5}}
    assert [r.kept for r in step_requests(stated, before, prompts, greedy)] == [3, 6, 1, None, 5]
    assert step_requests({**step, "rows": step["rows"][:1]}, None, prompts, greedy) == [Request(106, 6, 5, 3)]
    after = {"kind": "step", "step": 8, "rows": [["d", 40, 6]], "emitted": {"d": 6}, "finished": {}}
    assert step_requests(after, {**step, "emitted": {**step["emitted"], "d": 1}}, prompts, greedy) == [Request(40, 6, 5, 6)]
