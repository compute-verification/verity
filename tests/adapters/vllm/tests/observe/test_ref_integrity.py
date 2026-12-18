"""Reference integrity: the fail-closed rule R1 the fold's summary names, and the
fold's recompute token-wiring fix (a preempted request's re-fed generated token wires to the TokenSelect output that produced it,
or the fold fails loudly)."""

from __future__ import annotations

import pytest

from tests.observe import test_fold_synthetic as toy
from tests.observe.test_fold_synthetic import (
    REQ,
    SAMPLED,
    Ids,
    instance_nodes,
    preamble,
    step_events,
    toy_profile,
)
from verity_vllm.observe.events import StepLink
from verity_vllm.observe.fold.fold import FoldError, fold, summarize

memory = toy.memory  # the fixture (real memory model when importable, else the in-test stub)

RULE = "R1/2026-09-18"


# ---------------------------------------------------------------------------------------------------------
# the fold: re-fed generated tokens (preemption -> recompute) wire to their producing TokenSelect output
# ---------------------------------------------------------------------------------------------------------


def _strip_links(evs):
    return [e for e in evs if not isinstance(e, StepLink)]


def recompute_log():
    """step 0: prefill positions [0, 1] -> sample 9 (= the token at position 2).  The request is then preempted (nothing observed)
    and at step 1 the engine recomputes the whole sequence in one chunk, positions [0, 1, 2]: rows 0-1 are prompt rows, row 2 is
    the RE-FED generated token 9, and — as the adapter only links the request's most recent pending sample when the row is at
    its position — carries no StepLink.  seq_len 3 >= prompt 2 + 1 served -> the sample (3, position 3) is served."""
    ids = Ids()
    evs = preamble()
    evs += step_events(0, [0, 1], ids, 20, SAMPLED[0])
    evs += _strip_links(step_events(1, [0, 1, 2], ids, 40, SAMPLED[1]))
    return evs


def test_refed_generated_token_wires_to_its_sample(memory):
    r = fold(recompute_log(), toy_profile(), strict=True)
    assert r.errors == [] and r.report.unsupported == 0 and r.reference_eligible
    nodes = r.body.nodes
    ts0 = instance_nodes(r, spec_prefix="TokenSelect_v1", step=0)[0]["node"]
    embs1 = [m["node"] for m in instance_nodes(r, spec_prefix="Embedding_v1", step=1)]
    assert [list(nodes[k].args[0].refs) for k in embs1] == [[("p", 0, 0)], [("p", 0, 1)], [("n", ts0, 0)]]   # row 2 <- step 0's sample
    assert r.refed == [{"step": 1, "row": 2, "request": REQ, "position": 2, "src_step": 0, "token": SAMPLED[0]}]
    assert r.sampled == {REQ: [(0, 9), (1, 3)]} and r.discarded == {}
    s = summarize(r)
    assert s["refed"] == 1 and s["refed_examples"] == r.refed
    assert s["reference_integrity"] == {"rule": RULE, "eligible": True, "errors": 0, "unsupported": 0}
    # the fold is deterministic with the recompute path exercised
    assert fold(recompute_log(), toy_profile(), strict=True).digest == r.digest


def test_refed_token_without_a_producing_sample_fails_loudly(memory):
    """Position 3 was never sampled (the only served sample so far produced position 2): strict raises, development mode records
    a `TokenWiring` error naming the stale slot content, and the fold is not eligible as a reference."""
    ids = Ids()
    evs = preamble() + step_events(0, [0, 1], ids, 20, SAMPLED[0])
    evs += _strip_links(step_events(1, [0, 1, 2, 3], ids, 40, SAMPLED[1]))
    with pytest.raises(FoldError, match="no served sample of 'r0' produced position 3"):
        fold(evs, toy_profile(), strict=True, with_program=False)
    r = fold(evs, toy_profile(), strict=False, with_program=False)
    tw = [e for e in r.errors if e["class"] == "TokenWiring"]
    assert len(tw) == 1 and tw[0]["step"] == 1 and tw[0]["row"] == 3 and tw[0]["position"] == 3 and "stale_refs" in tw[0]
    assert not r.reference_eligible and summarize(r)["reference_integrity"]["eligible"] is False
    assert r.refed and r.refed[0]["position"] == 2        # row 2 was still wired correctly


def test_refed_token_value_mismatch_fails_loudly(memory):
    ids = Ids()
    evs = preamble() + step_events(0, [0, 1], ids, 20, SAMPLED[0])
    step1 = _strip_links(step_events(1, [0, 1, 2], ids, 40, SAMPLED[1]))
    start = step1[0]
    bad = list(start.input_token_ids)
    bad[2] = SAMPLED[0] + 1                                 # the log says the re-fed token is not the one sampled
    step1[0] = type(start)(**{**start.__dict__, "input_token_ids": bad})
    with pytest.raises(FoldError, match="re-fed token 10 at position 2 of 'r0' != token 9 sampled at step 0"):
        fold(evs + step1, toy_profile(), strict=True, with_program=False)


def test_partial_recompute_chunk_sample_is_discarded(memory):
    """vLLM discards the sample of a chunk that ends inside the tokens already generated (`seq_len < prompt + generated`):
    step 1 recomputes positions [0, 1] only (seq_len 2 < 2 + 1) -> its sample is discarded, not served, and never becomes a
    producer; step 2 re-feeds position 2 (no StepLink) and wires to step 0's sample; its own sample (seq_len 3) is served."""
    ids = Ids()
    evs = preamble() + step_events(0, [0, 1], ids, 20, SAMPLED[0])
    evs += _strip_links(step_events(1, [0, 1], ids, 40, 11))            # a chunk ending at seq_len 2: discarded
    evs += _strip_links(step_events(2, [2], ids, 60, SAMPLED[1]))       # the re-fed generated token, no link
    r = fold(evs, toy_profile(), strict=True)
    assert r.errors == []
    assert r.sampled == {REQ: [(0, 9), (2, 3)]} and r.discarded == {REQ: [(1, 11, 1)]}
    assert r.refed == [{"step": 2, "row": 0, "request": REQ, "position": 2, "src_step": 0, "token": 9}]
    ts0 = instance_nodes(r, spec_prefix="TokenSelect_v1", step=0)[0]["node"]
    emb2 = instance_nodes(r, spec_prefix="Embedding_v1", step=2)[0]["node"]
    assert list(r.body.nodes[emb2].args[0].refs) == [("n", ts0, 0)]
    assert any("partial recompute" in n for n in r.notes)
    # the Program returns only the served tokens
    assert r.body.ret_type.leaves == 2


def test_plain_decode_unchanged(memory):
    """The reference toy log (prefill + linked decode) folds to the same digest as before the fix: no preemption, no change."""
    r = fold(toy.toy_log(), toy_profile(), strict=True)
    assert r.errors == [] and r.refed == [] and r.sampled == {REQ: [(0, 9), (1, 3)]}
    ts0 = instance_nodes(r, spec_prefix="TokenSelect_v1", step=0)[0]["node"]
    emb1 = instance_nodes(r, spec_prefix="Embedding_v1", step=1)[0]["node"]
    assert list(r.body.nodes[emb1].args[0].refs) == [("n", ts0, 0)]
    assert summarize(r)["reference_integrity"]["eligible"] is True
