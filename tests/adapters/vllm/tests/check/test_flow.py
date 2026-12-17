"""Which bytes of a recorded step hold request values its record does not state (`check.match.flow`)."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np

from verity_vllm.check.match import recorded as R
from verity_vllm.check.match.flow import Spans, flow, written
from verity_vllm.engine.profiles.family_facts import KERNEL_FACTS
from verity_vllm.observe.events import (
    DispatchEnter,
    DispatchExit,
    SampleEnd,
    StepStart,
    TritonLaunch,
    ViewDesc,
)

EAGLE = "vllm.v1.spec_decode.utils."


def view(alloc: int, n: int = 2, dtype: str = "int32", offset: int = 0) -> ViewDesc:
    return ViewDesc(alloc, offset, (n,), (1,), dtype, "cuda:0")


def call(i: int, op: str, args: list, result: object, schema: str = "", phase: str = "draft", **kwargs) -> tuple:
    return DispatchEnter(i, None, 1, phase, op, schema, args, kwargs, 0), DispatchExit(i, result)


def launch(i: int, fn: str, args: dict, grid: list[int]) -> TritonLaunch:
    return TritonLaunch(i, None, 1, "draft", fn, "", args, {}, grid, None, None, 0)


def test_spans_merge_where_they_meet_and_split_where_a_part_is_removed() -> None:
    s = Spans()
    s.add((1, 0, 4))
    s.add((1, 4, 4))
    s.add((1, 16, 4))
    assert s.overlaps((1, 7, 9)) and not s.overlaps((1, 8, 8))
    s.remove((1, 2, 2))
    assert s.overlaps((1, 0, 2)) and s.overlaps((1, 4, 4)) and not s.overlaps((1, 2, 2)) and not s.overlaps((2, 0, 9))


def test_the_spans_a_step_wrote_overlap_a_span_exactly_where_one_of_them_does() -> None:
    """The union by allocation answers as every written span asked in turn would, a span of no bytes aside."""
    rng = np.random.default_rng(0)

    def spans(n: int, least: int) -> list[tuple[int, int, int]]:
        return [(int(a), int(lo), int(k)) for a, lo, k in zip(rng.integers(0, 3, n), rng.integers(0, 400, n), rng.integers(least, 9, n))]

    def meet(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
        return a[0] == b[0] and a[1] < b[1] + b[2] and b[1] < a[1] + a[2]

    union, written = Spans(), spans(200, 0)
    for i, w in enumerate(written):
        union.add(w)
        for s in spans(20, 1):
            assert union.overlaps(s) == any(meet(s, t) for t in written[:i + 1] if t[2])


def test_a_call_writes_what_it_returns_and_what_its_schema_or_its_kernels_fact_marks_written() -> None:
    put = "aten::index_put_(Tensor(a!) self, Tensor?[] indices, Tensor values, bool accumulate=False) -> Tensor(a!)"
    diff = "aten::diff.out(Tensor self, int n=1, int dim=-1, Tensor? prepend=None, Tensor? append=None, *, Tensor(a!) out) -> Tensor(a!)"
    fn = EAGLE + "eagle_step_slot_mapping_metadata_kernel"
    events = (*call(1, "aten.index_put_.default", [view(1), [view(2)], view(3)], view(1), put),
              *call(2, "aten.diff.out", [view(4, 3)], view(5), diff, out=view(5)),
              launch(3, fn, {k.removeprefix("args."): view(9 + i) for i, k in enumerate(["args.positions_ptr", *KERNEL_FACTS[fn]["writes"]])}, [2]),
              launch(4, "unknown", {"a": view(20), "b": view(21)}, [1]))
    rec = R.Recorded(NS(instances=[], resolved={}), None, None, frozenset(), events)
    assert written(rec, 1) == ["args[0]", "outs"] and written(rec, 2) == ["kwargs.out", "outs"]
    assert written(rec, 3) == KERNEL_FACTS[fn]["writes"] and written(rec, 4) == ["args.a", "args.b"]


def test_a_kernel_that_reads_the_token_rows_or_the_positions_writes_only_its_outputs() -> None:
    """The embedding gathers, the query kernel and the rejection sampler read the token rows, the positions or the
    draft counts; a launch with no fact would be taken to write those too."""
    reads = {"vllm.model_executor.layers.fused_embed_norm._fused_embed_norm_kernel": "args.ids_ptr",
             "vllm.model_executor.layers.fused_embed_norm._fused_embed_eh_norm_kernel": "args.ids_ptr",
             "vllm.models.deepseek_v32.common.kernels._fused_q_kernel": "args.pos_ptr",
             "vllm.v1.worker.block_table.ComputeSlotMappingKernel.kernel": "args.positions_ptr",
             "vllm.v1.sample.rejection_sampler.rejection_random_sample_kernel": "args.cu_num_draft_tokens_ptr",
             "vllm.v1.sample.rejection_sampler.expand_kernel": "args.cu_num_tokens_ptr",
             "vllm.v1.sample.rejection_sampler.sample_recovered_tokens_kernel": "args.cu_num_draft_tokens_ptr"}
    events = tuple(launch(i, fn, {k.removeprefix("args."): view(10 * i + j) for j, k in enumerate([read, *KERNEL_FACTS[fn]["writes"]])}, [1])
                   for i, (fn, read) in enumerate(reads.items(), 1))
    rec = R.Recorded(NS(instances=[], resolved={}), None, None, frozenset(), events)
    assert all(written(rec, i) == KERNEL_FACTS[fn]["writes"] for i, fn in enumerate(reads, 1))


def _drafting(ids: list[int], sampled: list[int]) -> R.Recorded:
    """A step of two requests, each one token row: the rejection sampler stores the sampled ids from a Call's results
    and only reads the draft counts, a move narrows the ids into the sampled view, a launch takes each request's next
    token from them, a Call's results gathered at those rows, and adds on the token rows and the draft counts."""
    tokens, out, nxt, count = view(40, 2), view(41, 2), view(42, 2), view(43, 2)
    fn = EAGLE + "eagle_prepare_next_token_padded_kernel"
    events = (StepStart(1, [("a", 3), ("b", 4)], ids, [3, 4], {"a": 4, "b": 5}, {"a": 3, "b": 4}, {"a": [0], "b": [1]}, 16, [3, 4],
                        [("a", 3), ("b", 4)], [0, 1], 2, 2, 2, input_ids_view=tokens, positions_view=view(44, 2, "int64")),
              *call(10, "aten.mm.default", [tokens], view(10, 2, "float32"), phase="forward"),
              launch(11, "vllm.v1.sample.rejection_sampler.rejection_greedy_sample_kernel",
                     {"output_token_ids_ptr": view(50, 2, "int64"), "cu_num_draft_tokens_ptr": view(51, 2), "target_argmax_ptr": view(10, 2, "float32")}, [2]),
              *call(12, "aten.copy_.default", [out, view(50, 2, "int64")], out),
              SampleEnd(1, view(10, 2, "float32"), sampled, out),
              launch(17, fn, {"sampled_token_ids_ptr": ViewDesc(41, 0, (2, 1), (1, 1), "int32", "cuda:0"),
                              "discard_request_mask_ptr": ViewDesc(45, 0, (2,), (1,), "bool", "cuda:0"),
                              "backup_next_token_ids_ptr": view(46, 2), "next_token_ids_ptr": nxt, "valid_sampled_tokens_count_ptr": count,
                              "vocab_size": 100, "num_sampled_tokens_per_req": 1, "num_reqs": 2, "stride_sampled_token_ids": 1}, [2]),
              *call(13, "aten.add.Tensor", [tokens, 1], view(47, 2)),
              *call(14, "aten.add.Tensor", [out, 1], view(48, 2)),
              *call(15, "aten.index.Tensor", [view(10, 2, "float32"), [view(48, 2)]], view(49, 2, "float32")),
              *call(16, "aten.mm.default", [view(47, 2), view(48, 2), nxt, view(49, 2, "float32")], view(16, 2, "float32")),
              *call(18, "aten.add.Tensor", [view(51, 2), 1], view(52, 2)))
    integer = {"as": "noop", "hint": "integer metadata op", "pattern": "transparent.aten"}
    resolved = {10: {"as": "compute", "anchor": 10}, 11: {"as": "group", "anchor": 11}, 12: {"as": "move", "token": True}, 17: {**integer, "pattern": "transparent.triton"},
                13: integer, 14: integer, 15: integer, 16: {"as": "compute", "anchor": 16}, 18: integer}
    res = NS(instances=[], body=NS(nodes={}), params=[], resolved=resolved,
             accesses=[{"kind": "token", "step": 1, "event": None, "view": tokens}, {"kind": "write", "step": 1, "event": 10, "view": view(10, 2, "float32")},
                       {"kind": "write", "step": 1, "event": 11, "view": view(50, 2, "int64")}])
    return R.Recorded(res, None, None, frozenset(), events)


def test_the_token_rows_and_the_sampled_ids_are_the_records_and_a_calls_results_are_not() -> None:
    """An add on the token rows or on the sampled ids is computed from the record; a gather of a Call's results at
    rows they give is moved, not a gap, and the draft counts the sampler only reads hold no request value."""
    of = flow(_drafting([1, 2], [7, 8]), 1)
    assert of.from_values == {11, 12, 15} and of.gathers == {15}


def test_a_steps_template_is_a_function_of_its_log_alone_whatever_its_record_states() -> None:
    one, other = _drafting([1, 2], [7, 8]), _drafting([3, 4], [5, 6])
    assert one.template(1) == other.template(1) and one.template(1)["gaps"] == {}
