"""vLLM V1's sampler on a step that samples request `r0` (seeded, at a temperature) beside the greedy request `r1`
(`patterns.seeded_sampler`, `patterns.spec_verify`): the greedy argmax, where(temperature < eps, 1, T), the final where over
token ids and, under drafting, the greedy rows of the rejection sampler, resolved against the pinned profile with no gap."""

from __future__ import annotations

import dataclasses

import pytest

from tests.observe.test_fold_seeded_sampler import (
    ARGMAX,
    B300,
    CLONE,
    CUDA,
    DIV_,
    EQ,
    EXPONENTIAL_,
    GEN,
    INDEX,
    RAND,
    RECIPROCAL,
    SAMPLED,
    SOFTMAX,
    TO_COPY,
    TOPP,
    UNIFORM_,
    V,
    f32,
)
from tests.observe.test_patterns_synthetic import PROF, Builder, by_spec
from verity_vllm.observe.events import RunHeader, SampleEnd, StepEnd, StepStart, ViewDesc
from verity_vllm.observe.fold.patterns import seeded_sampler as SS
from verity_vllm.observe.fold.patterns.spec_verify import REJECTION_GREEDY_SRC_SHA
from verity_vllm.observe.fold.resolver import Const, PerRow, StepContext, Unsupported, resolve_step
from verity_vllm.observe.fold.tree import step_events

LT = "aten::lt.Scalar(Tensor self, Scalar other) -> Tensor"
WHERE_ONE = "aten::where.ScalarSelf(Tensor condition, Scalar self, Tensor other) -> Tensor"
WHERE_OUT = "aten::where.self_out(Tensor condition, Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)"
GREEDY = {"seed": None, "temperature": 0.0, "top_p": 1.0, "top_k": 0}
POS = {"r0": 32, "r1": 40}


def _header() -> RunHeader:
    reqs = [{"request_id": rid, "prompt_token_ids": list(range(POS[rid])), "max_tokens": 16, **s}
            for rid, s in (("r0", SAMPLED), ("r1", GREEDY))]
    return RunHeader("verity-capture/log/v1", "2026-09-16T00:00:00Z", "88e1b098d719", {"vllm": "d9105ea80", "gpu": B300},
                     {"repo": "HuggingFaceTB/SmolLM2-135M", "config": {}}, {"requests": reqs, "sampling": {"greedy": False}})


def _topp(b: Builder, rows: int, x: ViewDesc, p: ViewDesc, S: int) -> None:
    kernels = ["_topp_sb_stats_kernel"] + ["_topp_sb_step_kernel"] * 5 + ["_topp_sb_mask_kernel"]
    for r, k in enumerate(kernels):
        consts = {"HAS_K": False, "VOCAB_SIZE": V, "S": S, **TOPP[k]}
        args = {"LOGITS": x, "K": x, "P": p, **({"ROUND": r - 1} if k == "_topp_sb_step_kernel" else {}), **consts}
        b.triton(f"vllm.v1.sample.ops.topk_topp_triton.{k}", args, consts, [rows * S], 4, 3, phase="sample")


def mixed_step(drafts: int = 0):
    """One step of `r0` (sampled) and `r1` (greedy), each with ``drafts`` drafts: V1's sampler on their bonus rows, then under
    drafting the rejection sampler on the rows before them."""
    n = drafts + 1
    rows = [(rid, POS[rid] + j) for rid in ("r0", "r1") for j in range(n)]
    N = len(rows)
    input_ids = ViewDesc(300, 0, (N,), (1,), "int32", CUDA) if drafts else None
    start = StepStart(1, rows, [7] * N, [p for _, p in rows], {r: POS[r] + n for r in POS}, dict(POS), {"r0": [0, 1, 2], "r1": [3, 4, 5]},
                      16, [p for _, p in rows], rows, list(range(N)), 2, N, N, input_ids, None, "decode")
    b = Builder(1)
    logits = ViewDesc(310, 0, (N, V), (V, 1), "bfloat16", CUDA)
    temp, top_p = f32(403, (2,)), f32(404, (2,))
    bonus = logits
    if drafts:
        bonus = ViewDesc(401, 0, (2, V), (V, 1), "bfloat16", CUDA)
        b.leaf("aten.index.Tensor", INDEX, [logits, [ViewDesc(320, 0, (2,), (1,), "int32", CUDA)]], outs=bonus, phase="sample")
    l32 = f32(410, (2, V))
    b.leaf("aten._to_copy.default", TO_COPY, [bonus], {"dtype": "torch.float32"}, outs=l32, phase="sample")
    greedy = ViewDesc(425, 0, (2,), (1,), "int64", CUDA)
    b.leaf("aten.argmax.default", ARGMAX, [l32, -1], outs=greedy, phase="sample")
    b.leaf("aten.lt.Scalar", LT, [temp, 1e-5], outs=f32(405, (2,), dtype="bool"), phase="sample")
    b.leaf("aten.where.ScalarSelf", WHERE_ONE, [f32(405, (2,), dtype="bool"), 1.0, temp], outs=f32(406, (2,)), phase="sample")
    b.leaf("aten.div_.Tensor", DIV_, [l32, ViewDesc(406, 0, (2, 1), (1, 1), "float32", CUDA)], outs=l32, phase="sample")
    _topp(b, 2, l32, top_p, 32)
    probs = f32(412, (2, V))
    b.leaf("aten.softmax.int", SOFTMAX, [l32, -1, "torch.float32"], outs=probs, phase="sample")
    q = f32(420, (2, V))
    b.leaf("aten.exponential_.default", EXPONENTIAL_, [q], outs=q, phase="sample")
    b.leaf("aten.exponential_.default", EXPONENTIAL_, [f32(420, (V,))], GEN, outs=f32(420, (V,)), phase="sample")
    b.leaf("aten.div_.Tensor", DIV_, [probs, q], outs=probs, phase="sample")
    sampled = ViewDesc(421, 0, (2,), (1,), "int64", CUDA)
    b.leaf("aten.argmax.default", ARGMAX, [probs, -1], outs=sampled, phase="sample")
    b.leaf("aten.lt.Scalar", LT, [temp, 1e-5], outs=f32(407, (2,), dtype="bool"), phase="sample")
    b.leaf("aten.where.self_out", WHERE_OUT, [f32(407, (2,), dtype="bool"), greedy, sampled], {"out": greedy}, outs=greedy, phase="sample")
    if drafts:
        D = 2 * drafts
        target = ViewDesc(430, 0, (D, V), (V, 1), "bfloat16", CUDA)
        b.leaf("aten.index.Tensor", INDEX, [logits, [ViewDesc(321, 0, (D,), (1,), "int32", CUDA)]], outs=target, phase="sample")
        t32, t = f32(450, (D, V)), f32(451, (D, V))
        b.leaf("aten._to_copy.default", TO_COPY, [target], {"dtype": "torch.float32"}, outs=t32, phase="sample")
        b.leaf("aten.clone.default", CLONE, [t32], outs=t, phase="sample")
        cu = ViewDesc(322, 0, (2,), (1,), "int32", CUDA)
        for out, src, to in ((f32(440, (D,)), temp, 1), (f32(441, (D,)), top_p, 0)):
            b.triton("vllm.v1.sample.rejection_sampler.expand_kernel", {"output_ptr": out, "input_ptr": src, "cu_num_tokens_ptr": cu,
                                                                        "replace_from": 0, "replace_to": to, "MAX_NUM_TOKENS": 128},
                     {"MAX_NUM_TOKENS": 128}, [2], 4, 3, phase="sample")
        b.leaf("aten.div_.Tensor", DIV_, [t, ViewDesc(440, 0, (D, 1), (1, 1), "float32", CUDA)], outs=t, phase="sample")
        _topp(b, D, t, f32(441, (D,)), 16)
        is_greedy = f32(460, (2,), dtype="bool")
        b.leaf("aten.eq.Scalar", EQ, [temp, 0], outs=is_greedy, phase="sample")
        u = f32(461, (D,), dtype="float64")
        b.leaf("aten.rand.default", RAND, [[D]], {"dtype": "torch.float64"}, outs=u, phase="sample")
        b.leaf("aten.uniform_.default", UNIFORM_, [f32(461, (drafts,), dtype="float64")], GEN, outs=f32(461, (drafts,), dtype="float64"),
               phase="sample")
        t_argmax = ViewDesc(455, 0, (D,), (1,), "int64", CUDA)
        b.leaf("aten.argmax.default", ARGMAX, [t, -1], outs=t_argmax, phase="sample")
        out, draft_ids = ViewDesc(473, 0, (2, n), (n, 1), "int32", CUDA), f32(474, (D,), dtype="int32")
        b.triton("vllm.v1.sample.rejection_sampler.rejection_greedy_sample_kernel",
                 {"output_token_ids_ptr": out, "cu_num_draft_tokens_ptr": cu, "draft_token_ids_ptr": draft_ids,
                  "target_argmax_ptr": t_argmax, "bonus_token_ids_ptr": greedy, "is_greedy_ptr": is_greedy, "max_spec_len": drafts,
                  "uniform_probs_ptr": u, "synthetic_conditional_rates_ptr": None}, {"SYNTHETIC_MODE": False}, [2], 4, 3, phase="sample")
        b.events[-1] = dataclasses.replace(b.events[-1], src_sha=REJECTION_GREEDY_SRC_SHA)
        t_probs = f32(452, (D, V))
        b.leaf("aten.softmax.int", SOFTMAX, [t, -1, "torch.float32"], outs=t_probs, phase="sample")
        rq = f32(470, (2, V))
        b.leaf("aten.exponential_.default", EXPONENTIAL_, [rq], outs=rq, phase="sample")
        b.leaf("aten.exponential_.default", EXPONENTIAL_, [f32(470, (V,))], GEN, outs=f32(470, (V,)), phase="sample")
        inv_q = f32(471, (2, V))
        b.leaf("aten.reciprocal.default", RECIPROCAL, [rq], outs=inv_q, phase="sample")
        recovered = f32(472, (D,), dtype="int32")
        drafted = {"cu_num_draft_tokens_ptr": cu, "draft_token_ids_ptr": draft_ids, "draft_probs_ptr": None, "target_probs_ptr": t_probs,
                   "vocab_size": V}
        b.triton("vllm.v1.sample.rejection_sampler.sample_recovered_tokens_kernel",
                 {"output_token_ids_ptr": recovered, **drafted, "inv_q_ptr": inv_q, "BLOCK_SIZE": 8192},
                 {"BLOCK_SIZE": 8192, "NO_DRAFT_PROBS": True, "USE_FP64_GUMBEL": False}, [2, drafts], 4, 3, phase="sample")
        b.events[-1] = dataclasses.replace(b.events[-1], src_sha=SS.RECOVERED_SRC_SHA)
        b.triton("vllm.v1.sample.rejection_sampler.rejection_random_sample_kernel",
                 {"output_token_ids_ptr": out, **drafted, "bonus_token_ids_ptr": greedy, "recovered_token_ids_ptr": recovered,
                  "uniform_probs_ptr": u, "is_greedy_ptr": is_greedy, "max_spec_len": drafts, "synthetic_conditional_rates_ptr": None},
                 {"NO_DRAFT_PROBS": True, "SYNTHETIC_MODE": False}, [2], 4, 3, phase="sample")
        b.events[-1] = dataclasses.replace(b.events[-1], src_sha=SS.RANDOM_SRC_SHA)
    events = [start, *b.events, SampleEnd(1, logits, [5] * N, greedy), StepEnd(1)]
    se = step_events(events)
    ctx = StepContext(_header(), start, se.sample, [], {}, PROF.C, PROF.PROFILE)
    return se, ctx, resolve_step(se, ctx)


def _counts(res) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, v in by_spec(res).items():
        out[k.split("{")[0]] = out.get(k.split("{")[0], 0) + len(v)
    return out


def test_a_greedy_request_beside_a_sampled_one_folds_with_no_gap():
    se, _, res = mixed_step()
    assert [r.reason for r in res if isinstance(r, Unsupported)] == []
    assert _counts(res) == {"TokenSelect_v1": 1, "TemperatureOrOne_v1": 2, "F32RowDivBy_v1": 2, "TopPMask_v2": 2, "SoftmaxF32RowWords_v1": 1,
                            "CurandExponentialRowWords_v1": 1, "CurandOffsetAfterWords_v1": 1, "F32RowDiv_v1": 1,
                            "F32ArgmaxNanFirstWords_v1": 1, "TokenWhere_v1": 1}
    specs = by_spec(res)
    select, = specs[f"TokenSelect_v1{{V={V}}}"]
    assert select.rows == 2 and select.operands[0].view.dtype == "bfloat16"
    ones = sorted(next(v for k, v in specs.items() if k.startswith("TemperatureOrOne_v1")), key=lambda c: c.attribution)
    assert [c.operands[0] for c in ones] == [Const(1, 0, "greedy"), Const(1, 1, "greedy")]
    assert [c.outputs[0].view.offset for c in ones] == [0, 1]
    divs = specs[f"F32RowDivBy_v1{{V={V}}}"]
    assert [c.operands[1] for c in divs] == [PerRow(ViewDesc(406, i, (1, 1), (1, 1), "float32", CUDA)) for i in (0, 1)]
    where, = next(v for k, v in specs.items() if k.startswith("TokenWhere_v1"))
    assert where.operands[0] == Const(1, 0, "greedy") and where.attribution == (("r0", 32),)
    assert where.operands[2] == PerRow(ViewDesc(421, 0, (1, 1), (1, 1), "int64", CUDA))
    assert where.outputs == (PerRow(ViewDesc(425, 0, (1, 1), (1, 1), "int64", CUDA)),)
    quotient, = specs[f"F32RowDiv_v1{{V={V}}}"]
    assert quotient.rows == 1 and quotient.attribution == (("r0", 32),)
    consumed = [i for r in res for i in r.consumed]
    assert sorted(consumed) == sorted(i for root in se.roots for i in root.ids())


def test_a_mixed_verify_step_takes_the_greedy_rows_to_the_greedy_verify_with_no_gap():
    se, _, res = mixed_step(drafts=2)
    assert [r.reason for r in res if isinstance(r, Unsupported)] == []
    assert _counts(res) == {"TokenSelect_v1": 1, "TemperatureOrOne_v1": 6, "F32RowDivBy_v1": 6, "TopPMask_v2": 6, "SoftmaxF32RowWords_v1": 2,
                            "CurandExponentialRowWords_v1": 2, "CurandOffsetAfterWords_v1": 2, "F32RowDiv_v1": 1,
                            "F32ArgmaxNanFirstWords_v1": 2, "TokenWhere_v1": 1, "F32RowReciprocal_v1": 1,
                            "CurandUniformDoubleRowWords_v1": 1, "CurandOffsetAfterDoubleWords_v1": 1, "RecoveredTokenWords_v1": 2,
                            "RejectionRandomSampleWords_v1": 1, "Accept_v1": 1}
    specs = by_spec(res)
    accept, = specs["Accept_v1{K=2}"]
    assert accept.attribution == (("r1", 40),)
    assert accept.outputs[2] == PerRow(ViewDesc(473, 3, (1, 3), (3, 1), "int32", CUDA))
    random, = specs[f"RejectionRandomSampleWords_v1{{K=2,V={V}}}"]
    assert random.attribution == (("r0", 32),)
    assert [c.attribution for c in specs[f"RecoveredTokenWords_v1{{V={V}}}"]] == [(("r0", 32),), (("r0", 33),)]
    target_argmax = [c for c in specs[f"F32ArgmaxNanFirstWords_v1{{V={V}}}"] if c.rows == 4]
    assert len(target_argmax) == 1 and target_argmax[0].outputs == (PerRow(ViewDesc(455, 0, (4, 1), (1, 1), "int64", CUDA)),)
    expanded = [c for c in next(v for k, v in specs.items() if k.startswith("TemperatureOrOne_v1")) if c.outputs[0].view.alloc == 440]
    assert [c.operands[0].bits for c in expanded] == [0, 0, 1, 1]
    consumed = [i for r in res for i in r.consumed]
    assert sorted(consumed) == sorted(i for root in se.roots for i in root.ids())


@pytest.mark.parametrize("drafts", [0, 2])
def test_an_all_sampled_step_keeps_its_calls(drafts):
    """The mixed binding is the mixed step's alone: a step that samples every request binds what it bound before."""
    from tests.observe.test_fold_seeded_sampler import sample_step

    _, _, res = sample_step(drafts=drafts)
    assert not {"TokenSelect_v1", "TemperatureOrOne_v1", "TokenWhere_v1", "Accept_v1"} & set(_counts(res))
