"""Decode with MTP: the draft layer's fused embed/eh-norm is `Embedding_v1` then `MtpEhNorm_v1` on the step's first draft pass and
refused on a later one; the greedy verify is one `Accept_v1{K}` a drafting request over its input rows, the argmax's output and
the bonus id's int64 source, and a move of the bonus id for a request with no draft; a verify step's sampled element and rejected
slots; and the transparent rules a verify step and the draft phase change."""
from __future__ import annotations

import dataclasses

import pytest

from tests.replay.test_fold_glm53_dsa_launches import view
from verity_vllm.replay.events import RunHeader, SampleEnd, StepStart, TritonLaunch
from verity_vllm.replay.patterns import draft, dsa_patterns
from verity_vllm.replay.patterns.embedding import (
    EMBED_EH_NORM_SRC_SHA,
    FusedEmbedEhNorm,
)
from verity_vllm.replay.patterns.sampling import LogitsGather, TokenSelectArgmax
from verity_vllm.replay.patterns.spec_verify import (
    REJECTION_GREEDY_SRC_SHA,
    RejectionGreedy,
    rejected_slot,
    sampled_element,
)
from verity_vllm.replay.patterns.transparent import (
    PREFILL_CHUNKS,
    SCRATCH_F32_UPCASTS,
    SCRATCH_INT_COPIES,
    TransparentAten,
    TransparentTritonMetadata,
    widened_source,
)
from verity_vllm.replay.profiles import profile_for_case
from verity_vllm.replay.fold.resolver import (
    Compute,
    Const,
    Gather,
    Group,
    PerRow,
    Pieces,
    Shared,
    StepContext,
    Transparent,
    Unsupported,
    spec_label,
)
from verity_vllm.replay.fold.tree import build_trees
from verity_vllm.replay.fold.views import row_view
from tests.replay.test_fold_glm53_defaults import H200

H, V = 6144, 1000
EMBED_EH = "vllm.model_executor.layers.fused_embed_norm._fused_embed_eh_norm_kernel"
REJECT = "vllm.v1.sample.rejection_sampler.rejection_greedy_sample_kernel"
SLOTS = "vllm.v1.worker.block_table.ComputeSlotMappingKernel.kernel"
INPUT_IDS = view(30, (7,), "int64")


def _ctx(rows, logits_rows, sampled=None):
    """A step over token `rows` = [(request, position)] whose sampled rows are `logits_rows`, its input ids at `INPUT_IDS`; with
    `sampled`, the ids its sample left in each logits row."""
    reqs = list(dict.fromkeys(r for r, _ in rows))
    hdr = RunHeader("verity-capture/log/v1", "2026-10-18T00:00:00Z", "pid", {"target": H200.to_json()}, {"repo": "zai-org/GLM-5.3", "config": {}}, {"requests": []})
    start = StepStart(1, list(rows), [0] * len(rows), [p for _, p in rows], {r: 0 for r in reqs}, {r: 0 for r in reqs}, {r: [0] for r in reqs},
                      64, [0] * len(rows), list(logits_rows), list(range(len(logits_rows))), len(reqs), len(rows), len(rows),
                      input_ids_view=INPUT_IDS)
    p = profile_for_case("QWEN3_4B_FP8")
    return StepContext(hdr, start, SampleEnd(1, None, list(sampled)) if sampled is not None else None, [], {}, p.config, p)


VERIFY_ROWS = [("a", p) for p in range(32, 38)] + [("b", 10)]


def _triton(fn, src, bound, consts, grid, phase="sample", warps=4, eid=9):
    return build_trees([TritonLaunch(eid, None, 1, phase, fn, src, {**bound, **consts}, consts, grid, warps, 3, 7, "drafter.model")])[0][0]


def _eh_launch(rows, src=EMBED_EH_NORM_SRC_SHA, eid=9, **args):
    bound = {"pos_ptr": view(20, (rows,), "int64"), "ids_ptr": view(21, (rows,), "int32"), "table_ptr": view(2, (V, H), "bfloat16"),
             "table_stride": H, "prev_ptr": view(22, (8, H), "bfloat16"), "prev_stride": H, "enorm_w_ptr": view(23, (H,), "bfloat16"),
             "hnorm_w_ptr": view(24, (H,), "bfloat16"), "eps": 1e-5, "out_ptr": view(25, (rows, 2 * H), "bfloat16"), "out_stride": 2 * H,
             **args}
    return _triton(EMBED_EH, src, bound, {"H": H, "BLOCK": 8192}, [rows], phase="draft", eid=eid)


def test_the_first_draft_pass_is_the_drafters_ids_gathered_then_one_eh_norm_a_token_at_the_steps_positions():
    ctx = _ctx(VERIFY_ROWS[:6], VERIFY_ROWS[:6])
    r = FusedEmbedEhNorm().match(_eh_launch(6), ctx)
    assert isinstance(r, Group) and r.consumed == (9,)
    gather, norm = r.parts
    assert [spec_label(p.spec) for p in r.parts] == ["Embedding_v1{V=1000,H=6144}", "MtpEhNorm_v1{H=6144,BLOCK=8192,WARPS=4,EPS=1e-05}"]
    assert isinstance(gather, Compute) and gather.operands == (PerRow(view(21, (6,), "int32")), Shared(view(2, (V, H), "bfloat16")))
    (e,) = gather.outputs
    assert isinstance(e, PerRow) and e.view.alloc < 0 and (e.view.shape, e.view.dtype) == ((6, H), "bfloat16")
    assert isinstance(norm, Compute) and norm.operands == (
        Pieces(tuple((Const(64, p, "pos", shared=True),) for p in range(32, 38))), e, PerRow(view(22, (6, H), "bfloat16")),
        Shared(view(23, (H,), "bfloat16")), Shared(view(24, (H,), "bfloat16")))
    assert norm.outputs == (PerRow(view(25, (6, 2 * H), "bfloat16")),)
    # the step's next draft pass runs over one row a request, which a step that records no sample does not place
    later = FusedEmbedEhNorm().match(_eh_launch(1, eid=11), ctx)
    assert isinstance(later, Unsupported) and later.reason.startswith("a draft pass after the step's first")
    assert later.detail["draft_pass"] == 2


def test_a_step_at_a_graphs_size_launches_its_rows_then_padding_in_its_forward_and_its_first_draft_pass():
    ctx = _ctx(VERIFY_ROWS[:6], VERIFY_ROWS[:6])
    ctx.start = dataclasses.replace(ctx.start, num_tokens_padded=8)
    assert (draft.live_rows(ctx, 8), draft.live_rows(ctx, 7), draft.live_rows(ctx, 6), draft.live_rows(ctx, 1)) == (6, 7, 6, 1)
    assert draft.padded(ctx, 8) and not draft.padded(ctx, 7) and not draft.padded(ctx, 6)
    off = FusedEmbedEhNorm().match(_eh_launch(7), ctx)
    assert isinstance(off, Unsupported) and off.reason == "the step's first draft pass does not run over the step's rows"
    ctx.scratch.clear()
    r = FusedEmbedEhNorm().match(_eh_launch(8), ctx)
    assert isinstance(r, Group) and draft.passes(ctx) == 1 and draft.live_rows(ctx, 8) == 6
    gather, norm = r.parts
    assert gather.rows == norm.rows == 6 and gather.operands[0] == PerRow(view(21, (6,), "int32"))
    assert norm.operands[2] == PerRow(view(22, (6, H), "bfloat16")) and norm.outputs == (PerRow(view(25, (6, 2 * H), "bfloat16")),)
    assert norm.attribution == tuple(VERIFY_ROWS[:6])


def test_a_later_draft_pass_runs_one_row_a_request_from_its_last_valid_row_of_the_step():
    # request a's sample kept its first two drafts and the token after them, so its passes continue from its third row; b drafted none
    ctx = _ctx(VERIFY_ROWS, VERIFY_ROWS, sampled=[5, 7, 9, -1, -1, -1, 4])
    step = ctx.start
    assert isinstance(FusedEmbedEhNorm().match(_eh_launch(7), ctx), Group) and ctx.start is step
    assert draft.continued_rows(ctx) == (2, 6) and draft.source_row(ctx, 0) is None and draft.live_rows(ctx, 7) == 7
    drafted = view(31, (2,), "int64")
    draft.token_ids(ctx, drafted)
    r = FusedEmbedEhNorm().match(_eh_launch(7, eid=11), ctx)      # the launch is padded to the first pass's rows
    assert isinstance(r, Group) and draft.passes(ctx) == 2
    assert ctx.start.rows == [("a", 35), ("b", 11)] and ctx.start.slot_mapping == [35, 11] and ctx.start.logits_indices == [0, 1]
    assert (draft.source_row(ctx, 0), draft.source_row(ctx, 1), draft.live_rows(ctx, 7), draft.live_rows(ctx, 2)) == ((2, 35), (6, 11), 2, 2)
    gather, norm = r.parts
    assert gather.rows == norm.rows == 2 and gather.operands[0] == PerRow(drafted)
    assert norm.operands[0] == Pieces(((Const(64, 35, "pos", shared=True),), (Const(64, 11, "pos", shared=True),))) and norm.operands[2] == PerRow(view(22, (2, H), "bfloat16"))
    assert norm.outputs == (PerRow(view(25, (2, 2 * H), "bfloat16")),) and norm.attribution == (("a", 35), ("b", 11))
    FusedEmbedEhNorm().match(_eh_launch(7, eid=13), ctx)
    assert ctx.start.rows == [("a", 36), ("b", 12)] and draft.source_row(ctx, 0) == (2, 35)


def test_a_later_draft_pass_past_a_requests_block_table_is_refused():
    rows = [("a", 62), ("a", 63)]
    ctx = _ctx(rows, rows, sampled=[5, 7])
    assert isinstance(FusedEmbedEhNorm().match(_eh_launch(2), ctx), Group)
    off = FusedEmbedEhNorm().match(_eh_launch(2, eid=11), ctx)
    assert isinstance(off, Unsupported) and off.reason == "a draft pass's row is past its request's block table"
    assert off.detail["positions"] == [64]


def test_a_sharded_draft_pass_begins_at_its_shards_lookup_and_each_padded_launch_states_the_passs_rows():
    """With the vocabulary sharded the draft layer's input is the shard's lookup, its all-reduce and the eh-norm of the sum: the
    lookup begins the pass, a later pass's launches are padded past its one row a request, and a collective of the drafter, whose
    module the capture names none for, is placed by its pass."""
    from verity_vllm.replay.patterns.collectives import (
        DRAFT_SITE,
        EmbeddingShardCuda,
        TpCollective,
        TpFusedAllReduceRmsNorm,
    )
    from verity_vllm.replay.patterns.embedding import EH_NORM_SRC_SHA, FusedEhNorm
    from verity_vllm.replay.fold.resolver import Collective

    def bf(alloc, rows, width=H):
        return view(alloc, (rows, width), "bfloat16")

    def lookup(rows, eid):
        return _aten("_C.vocab_parallel_embedding.default", [bf(40, rows), view(21, (rows,), "int32"), bf(2, V), 0, V, 0, 2 * V, 2 * V], [],
                     phase="draft", eid=eid)

    def eh(rows, eid, src=EH_NORM_SRC_SHA):
        bound = {"pos_ptr": view(20, (rows,), "int64"), "embeds_ptr": bf(41, rows), "embeds_stride": H, "prev_ptr": bf(22, rows),
                 "prev_stride": H, "enorm_w_ptr": view(23, (H,), "bfloat16"), "hnorm_w_ptr": view(24, (H,), "bfloat16"), "eps": 1e-5,
                 "out_ptr": bf(25, rows, 2 * H), "out_stride": 2 * H}
        return _triton("vllm.models.deepseek_v32.common.kernels._fused_eh_norm_kernel", src, bound, {"H": H, "BLOCK": 8192}, [rows],
                       phase="draft", eid=eid)

    ctx = _ctx(VERIFY_ROWS, VERIFY_ROWS, sampled=[5, 7, 9, -1, -1, -1, 4])
    refused = FusedEhNorm().match(eh(7, 8), ctx)
    assert isinstance(refused, Unsupported) and refused.reason == "fused eh-norm outside a draft pass its embedding began"
    first = EmbeddingShardCuda().match(lookup(7, 9), ctx)
    assert isinstance(first, Compute) and first.rows == 7 and draft.passes(ctx) == 1
    assert first.operands[0] == PerRow(view(21, (7,), "int32")) and first.outputs == (PerRow(bf(40, 7)),)
    norm = FusedEhNorm().match(eh(7, 10), ctx)
    assert isinstance(norm, Compute) and spec_label(norm.spec) == "MtpEhNorm_v1{H=6144,BLOCK=8192,WARPS=4,EPS=1e-05}" and norm.rows == 7
    assert norm.operands[0] == Pieces(tuple((Const(64, p, "pos", shared=True),) for _, p in VERIFY_ROWS)) and norm.operands[1] == PerRow(bf(41, 7))
    assert isinstance(FusedEhNorm().match(eh(7, 10, src="0" * 64), ctx), Unsupported)
    # the first pass's results are gathered at one row a request, which its LM head's all-gather runs over
    head = TpCollective(world=2).match(_aten("vllm.all_gather.default", [bf(42, 2, V), -1, 2, "tp:0"], [bf(43, 2, 2 * V)], phase="draft", eid=16), ctx)
    assert isinstance(head, Compute) and head.attribution == (("a", 34), ("b", 10))
    assert head.operands == (Collective(bf(42, 2, V), "all_gather", f"{DRAFT_SITE}1"),)

    drafted = view(31, (2,), "int64")
    draft.token_ids(ctx, drafted)
    later = EmbeddingShardCuda().match(lookup(4, 11), ctx)        # two requests' rows in a launch of four
    assert isinstance(later, Compute) and later.rows == 2 and draft.passes(ctx) == 2 and ctx.start.rows == [("a", 35), ("b", 11)]
    assert later.operands[0] == PerRow(drafted) and later.outputs == (PerRow(bf(40, 2)),) and later.attribution == (("a", 35), ("b", 11))
    reduce = TpCollective(world=2).match(_aten("vllm.all_reduce.default", [bf(40, 4), "tp:0"], [bf(41, 4)], phase="draft", eid=12), ctx)
    assert isinstance(reduce, Compute) and reduce.rows == 2 and reduce.attribution == (("a", 35), ("b", 11))
    assert reduce.operands == (Collective(bf(40, 2), "all_reduce", f"{DRAFT_SITE}2", call=bf(40, 4)),) and reduce.outputs == (PerRow(bf(41, 2)),)
    norm = FusedEhNorm().match(eh(4, 13), ctx)
    assert isinstance(norm, Compute) and norm.rows == 2 and norm.attribution == (("a", 35), ("b", 11))
    assert norm.operands[:3] == (Pieces(((Const(64, 35, "pos", shared=True),), (Const(64, 11, "pos", shared=True),))), PerRow(bf(41, 2)),
                                 PerRow(bf(22, 2)))
    assert norm.outputs == (PerRow(bf(25, 2, 2 * H)),)
    # the layer's fused all-reduce and norm over the padded launch: the pass's rows of each view, a part of the launch's call
    from tests.replay.test_fold_glm53_defaults import FAR_SCHEMA
    from verity_vllm.replay.events import DispatchEnter, DispatchExit
    args = [bf(60, 4), bf(61, 4), view(23, (H,), "bfloat16"), 1e-05, 8, True, True, 42, 1, bf(62, 4)]
    far = build_trees([DispatchEnter(14, None, 1, "draft", "vllm.flashinfer_trtllm_fused_allreduce_norm.default", FAR_SCHEMA, args, {}, 7, None),
                       DispatchExit(14, None)])[0][0]
    fused = TpFusedAllReduceRmsNorm(world=8).match(far, ctx)
    assert isinstance(fused, Compute) and fused.rows == 2, fused
    assert fused.operands[:2] == (Collective(bf(60, 2), "fused_allreduce_rms_norm", f"{DRAFT_SITE}2", call=bf(60, 4)), PerRow(bf(61, 2)))
    assert fused.outputs == (PerRow(bf(62, 2)), PerRow(bf(60, 2)))
    # the served model's collective keeps its module, and one no module or pass places is refused
    served = _aten("vllm.all_reduce.default", [bf(40, 7), "tp:0"], [bf(41, 7)], phase="forward", eid=15)
    assert isinstance(TpCollective(world=2).match(served, ctx), Unsupported)


def test_a_draft_pass_selects_its_token_by_argmax_whatever_the_sampling():
    ctx = _ctx(VERIFY_ROWS, VERIFY_ROWS)
    logits, out = view(50, (2, V), "bfloat16"), view(51, (2,), "int64")
    r = TokenSelectArgmax().match(_aten("aten.argmax.default", [logits, -1], [out], phase="draft"), ctx)
    assert isinstance(r, Compute) and spec_label(r.spec) == f"TokenSelect_v1{{V={V}}}" and draft.token_ids(ctx) == out
    served = TokenSelectArgmax().match(_aten("aten.argmax.default", [logits, -1], [out]), ctx)
    assert isinstance(served, Unsupported) and "outside greedy sampling" in served.reason


def test_the_first_draft_passs_results_are_gathered_at_the_rows_its_later_passes_continue_from():
    ctx = _ctx(VERIFY_ROWS, VERIFY_ROWS, sampled=[5, 7, 9, -1, -1, -1, 4])
    FusedEmbedEhNorm().match(_eh_launch(7), ctx)
    hidden, out = view(52, (7, H), "bfloat16"), view(53, (2, H), "bfloat16")
    r = LogitsGather().match(_aten("aten.index.Tensor", [hidden, [view(54, (2,), "int32")]], [out], phase="draft"), ctx)
    assert isinstance(r, Transparent) and r.effect == "move" and r.src == Gather(hidden, (2, 6)) and r.dst == PerRow(out)


@pytest.mark.parametrize("kw,reason", [
    ({"src": "0" * 64}, "fused embed/eh-norm source differs from vLLM d9105ea80's"),
    ({"out_stride": H}, "fused embed/eh-norm launch differs from its [M,2H] row of bf16 [M,H] inputs"),
    ({"eps": None}, "fused embed/eh-norm launch differs from its [M,2H] row of bf16 [M,H] inputs"),
], ids=["source", "out-stride", "eps"])
def test_a_fused_eh_norm_off_its_source_or_layout_is_refused(kw, reason):
    off = FusedEmbedEhNorm().match(_eh_launch(6, **kw), _ctx(VERIFY_ROWS[:6], VERIFY_ROWS[:6]))
    assert isinstance(off, Unsupported) and off.reason == reason


def _reject_launch(src=REJECTION_GREEDY_SRC_SHA, synthetic=False, **args):
    bound = {"output_token_ids_ptr": view(40, (2, 6), "int32"), "cu_num_draft_tokens_ptr": view(45, (2,), "int32"),
             "draft_token_ids_ptr": view(41, (5,), "int32"), "target_argmax_ptr": view(42, (5,), "int64"),
             "bonus_token_ids_ptr": view(43, (2, 1), "int32"), "is_greedy_ptr": None, "max_spec_len": 5, "uniform_probs_ptr": None,
             "synthetic_conditional_rates_ptr": None, **args}
    return _triton(REJECT, src, bound, {"SYNTHETIC_MODE": synthetic}, [2])


def _verify_ctx():
    ctx = _ctx(VERIFY_ROWS, VERIFY_ROWS)
    ctx.scratch[SCRATCH_INT_COPIES] = {43: (view(44, (2,), "int64"), view(43, (2,), "int32"))}
    return ctx


def test_the_greedy_verify_is_one_accept_a_drafting_request_and_a_bonus_move_for_one_without_drafts():
    r = RejectionGreedy().match(_reject_launch(), _verify_ctx())
    assert isinstance(r, Group) and r.consumed == (9,)
    accept, move = r.parts
    assert isinstance(accept, Compute) and spec_label(accept.spec) == "Accept_v1{K=5}" and accept.rows == 1
    # request a's drafts are its input rows at positions 33..37 (rows 1..5), against the argmax's five words and the bonus source
    assert accept.operands == (Pieces((tuple(row_view(INPUT_IDS, i) for i in range(1, 6)),)),
                               Pieces(((view(42, (5,), "int64"), view(44, (1,), "int64")),)))
    assert accept.outputs == (None, None, PerRow(view(40, (1, 6), "int32")))
    assert accept.attribution == (("a", 32),)
    assert isinstance(move, Transparent) and move.effect == "move" and move.token, "the int64 source's id into the int32 output"
    assert (move.src, move.dst) == (PerRow(view(44, (1,), "int64", offset=1)), PerRow(view(40, (1,), "int32", offset=6)))


@pytest.mark.parametrize("launch,reason", [
    (lambda: _reject_launch(src="0" * 64), "greedy rejection source differs from vLLM d9105ea80's"),
    (lambda: _reject_launch(is_greedy_ptr=view(46, (2,), "bool")), "greedy rejection of a batch that is not all greedy, or in synthetic mode"),
    (lambda: _reject_launch(synthetic=True), "greedy rejection of a batch that is not all greedy, or in synthetic mode"),
    (lambda: _reject_launch(max_spec_len=4), "greedy rejection's arguments differ from the step's logits rows"),
    (lambda: _reject_launch(draft_token_ids_ptr=view(41, (4,), "int32")), "greedy rejection's arguments differ from the step's logits rows"),
], ids=["source", "random", "synthetic", "spec-len", "drafts"])
def test_a_greedy_verify_off_its_source_path_or_rows_is_refused(launch, reason):
    off = RejectionGreedy().match(launch(), _verify_ctx())
    assert isinstance(off, Unsupported) and off.reason == reason


def test_a_draft_that_is_no_input_row_of_the_step_is_refused():
    ctx = _ctx(VERIFY_ROWS[:5] + VERIFY_ROWS[6:], VERIFY_ROWS)
    off = RejectionGreedy().match(_reject_launch(), ctx)
    assert isinstance(off, Unsupported) and off.reason == "a draft is not one of the step's input rows"
    assert off.detail["missing"] == [("a", 37)]


def test_a_verify_steps_sampled_element_is_its_requests_slot_and_a_minus_one_past_slot_zero_is_rejected():
    out = view(40, (2, 6), "int32")
    assert sampled_element(out, VERIFY_ROWS, 3) == view(40, (1,), "int32", offset=3)
    assert sampled_element(out, VERIFY_ROWS, 6) == view(40, (1,), "int32", offset=6)
    one = view(47, (2, 1), "int32")
    assert sampled_element(one, [("a", 3), ("b", 1)], 1) == row_view(one, 1)
    assert [rejected_slot(VERIFY_ROWS, j, t) for j, t in enumerate([5, 7, -1, -1, -1, -1, -1])] == [False] * 2 + [True] * 4 + [False]


def _aten(op, ins, outs, phase="sample", eid=5):
    from verity_vllm.replay.events import DispatchEnter, DispatchExit
    enter = DispatchEnter(eid, None, 1, phase, op, "", list(ins), {}, 7, "")
    return build_trees([enter, DispatchExit(eid, list(outs))])[0][0]


def test_a_copy_of_an_exact_widening_is_one_whose_consumers_read_the_bf16_source():
    ctx = _verify_ctx()
    bf16, f32, clone = view(50, (5, V), "bfloat16"), view(51, (5, V)), view(52, (5, V))
    ctx.scratch[SCRATCH_F32_UPCASTS] = {51: (bf16, f32)}
    r = TransparentAten().match(_aten("aten.clone.default", [f32], [clone]), ctx)
    assert isinstance(r, Transparent) and r.effect == "noop"
    assert widened_source(clone, ctx) == bf16


def test_a_verify_steps_logits_are_gathered_at_its_requests_last_rows_then_at_the_rows_before_them():
    ctx = _verify_ctx()
    logits, idx = view(50, (7, V), "bfloat16"), view(54, (2,), "int64")
    bonus, target, hidden = view(51, (2, V), "bfloat16"), view(52, (5, V), "bfloat16"), view(53, (7, H), "bfloat16")
    r = LogitsGather().match(_aten("aten.index.Tensor", [logits, [idx]], [bonus]), ctx)
    assert isinstance(r, Transparent) and r.effect == "move" and r.src == Gather(logits, (5, 6)) and r.dst == PerRow(bonus)
    r = LogitsGather().match(_aten("aten.index.Tensor", [logits, [view(55, (5,), "int64")]], [target]), ctx)
    assert isinstance(r, Transparent) and r.src == Gather(logits, (0, 1, 2, 3, 4)) and r.dst == PerRow(target)
    # each select over a part is of the part's own rows
    ctx.header.workload["sampling"] = {"greedy": True, "temperature": 0.0}
    for part, rows in ((bonus, [("a", 37), ("b", 10)]), (target, [("a", p) for p in range(32, 37)])):
        out = view(56, (part.shape[0],), "int64")
        c = TokenSelectArgmax().match(_aten("aten.argmax.default", [part, -1], [out]), ctx)
        assert isinstance(c, Compute) and c.attribution == tuple(rows)
    off = LogitsGather().match(_aten("aten.index.Tensor", [logits, [view(57, (3,), "int64")]], [view(58, (3, V), "bfloat16")]), ctx)
    assert isinstance(off, Unsupported) and off.reason == "gather rows differ from the step's logits_indices"
    # a gather of the step's own rows is not the split
    r = LogitsGather().match(_aten("aten.index.Tensor", [hidden, [view(59, (7,), "int64")]], [view(60, (7, H), "bfloat16")]), ctx)
    assert isinstance(r, Transparent) and r.src == Gather(hidden, tuple(range(7)))


def test_only_the_proposers_integer_launches_are_metadata_in_the_draft_phase_and_only_the_slot_mapping_on_a_verify_step():
    ctx = _verify_ctx()
    ints = {"a_ptr": view(60, (7,), "int64"), "b_ptr": view(61, (7,), "int64")}
    for kernel in ("eagle_prepare_next_token_padded_kernel", "eagle_prepare_inputs_padded_kernel", "eagle_step_slot_mapping_metadata_kernel"):
        own = TransparentTritonMetadata().match(_triton(f"vllm.v1.spec_decode.utils.{kernel}", "", ints, {}, [2], phase="draft"), ctx)
        assert isinstance(own, Transparent) and own.effect == "noop"
    off = TransparentTritonMetadata().match(_triton("vllm.x._combine_kernel", "", ints, {}, [2], phase="draft"), ctx)
    assert isinstance(off, Unsupported) and "in the draft phase" in off.reason
    slots = TransparentTritonMetadata().match(_triton(SLOTS, "", ints, {}, [2], phase="other"), ctx)
    assert isinstance(slots, Transparent) and slots.effect == "noop"
    # the indexer's prefill chunks read row geometry alone: metadata in either phase of a step that prefills under drafting
    for phase in ("draft", "other"):
        chunks = TransparentTritonMetadata().match(_triton(PREFILL_CHUNKS, "", ints, {}, [2], phase=phase), ctx)
        assert isinstance(chunks, Transparent) and chunks.effect == "noop"
    other = TransparentTritonMetadata().match(_triton("vllm.x._combine_kernel", "", ints, {}, [2], phase="other"), ctx)
    assert isinstance(other, Unsupported) and "verifies draft tokens" in other.reason


def test_glm53s_patterns_hold_the_draft_layers_gather():
    assert any(isinstance(p, FusedEmbedEhNorm) for p in dsa_patterns())
    assert any(isinstance(p, RejectionGreedy) for p in profile_for_case("QWEN3_4B_FP8").patterns)
