"""What a value no Call answers is, by what the fold's own resolution makes of its call, and what holds it
(`check.match.classes`)."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace as NS

import numpy as np

from verity_vllm.check.match import recorded as R
from verity_vllm.check.match.classes import constant_bytes, metadata_gaps, value_class
from verity_vllm.observe.events import (
    DispatchEnter,
    DispatchExit,
    StepStart,
    TritonLaunch,
    ViewDesc,
)


def view(alloc: int, n: int = 4, dtype: str = "float32", offset: int = 0, stride: int = 1) -> ViewDesc:
    return ViewDesc(alloc, offset, (n,), (stride,), dtype, "cuda:0")


def call(i: int, op: str, args: list, out: object, **kwargs) -> tuple:
    return DispatchEnter(i, None, 1, "forward", op, "", args, kwargs, 0), DispatchExit(i, out)


def aten(effect: str, hint: str = "", token: bool = False) -> dict:
    return {"as": effect, "hint": hint, "pattern": "transparent.aten", "token": token}


POSITIONS = view(40, 3, "int64")
TOKENS = view(41, 3, "int64")
LOGITS = view(42, 8)
EVENTS = (StepStart(1, [("a", 5), ("a", 6), ("a", 7)], [1, 2, 3], [5, 6, 7], {"a": 8}, {"a": 5}, {"a": [0]}, 16, [5, 6, 7],
                    [("a", 7)], [2], 1, 3, 3, input_ids_view=TOKENS, positions_view=POSITIONS),
          *call(10, "aten.mm.default", [], LOGITS),
          *call(11, "aten.view.default", [LOGITS], view(42, 8)),
          *call(12, "aten.new_zeros.default", [LOGITS, [4]], view(12)),
          *call(13, "aten.full.default", [[4], 2.5], view(13, 4, "bfloat16"), dtype="bfloat16"),
          *call(14, "aten.fill_.Scalar", [view(14, 4, offset=0, stride=2), 1.0], view(14, 4, offset=0, stride=2)),
          *call(15, "aten._to_copy.default", [TOKENS], view(15, 3, "int32")),
          *call(16, "aten.add.Tensor", [TOKENS, 1], view(16, 3, "int64")),
          *call(17, "aten.add.Tensor", [POSITIONS, 0], view(17, 3, "int64")),
          *call(18, "aten.copy_.default", [POSITIONS, view(17, 3, "int64")], POSITIONS),
          *call(19, "aten.add.Tensor", [view(18, 3, "int64"), 1], view(19, 2, "int64")),
          *call(20, "aten.empty_like.default", [TOKENS], view(20, 3, "int64")),
          TritonLaunch(21, None, 1, "forward", "stats", "", {"x": LOGITS, "out": view(21, 2)}, {}, [], None, None, 0),
          *call(22, "aten.mm.default", [view(21, 2), POSITIONS, view(19, 3, "int64"), view(16, 3, "int64")], view(22)),
          *call(23, "aten._to_copy.default", [view(42, 4, "bfloat16")], view(23, 4, "float32")))
RESOLVED = {10: {"as": "compute", "pattern": "gemm", "anchor": 10}, 11: aten("alias"), 12: aten("alloc"), 13: aten("alloc"),
            14: aten("noop", "integer metadata op"), 15: aten("move", token=True), 16: aten("noop", "integer metadata op"),
            17: aten("noop", "integer metadata op"), 18: aten("noop", "integer metadata copy"),
            19: aten("noop", "integer metadata op"), 20: aten("noop", "integer metadata allocation"),
            21: {"as": "noop", "hint": "stats", "pattern": "sampler.topp", "token": False},
            22: {"as": "compute", "pattern": "gemm", "anchor": 22}, 23: aten("noop", "exact bf16->f32 widening")}
CALLS = [{"event": e, "step": 1, "node": e, "name": "mm", "_spec": NS(id="Gemm_v1"), "output_views": [view(e)]} for e in (10, 22)]


def recorded() -> R.Recorded:
    """The step above folded: token ids written at its start, two Calls, and between them the calls that compute
    nothing a Definition states."""
    res = NS(instances=CALLS, body=NS(nodes={}), params=[], resolved=RESOLVED,
             accesses=[{"kind": "token", "step": 1, "event": None, "view": TOKENS},
                       {"kind": "write", "step": 1, "event": 10, "view": LOGITS}])
    return R.Recorded(res, None, None, frozenset(), EVENTS)


def test_a_view_is_a_wire_held_to_its_source_and_a_copy_across_widths_is_held_by_none() -> None:
    rec = recorded()
    records = [(e, "outs") for e in range(10, 24)]
    assert value_class(rec, 11, "outs", records) == {"kind": "wire", "as": "alias", "source": {"of": "step", "event": 10, "path": "outs"}}
    moved = {"kind": "moved", "as": "move", "why": "a move across widths or dtypes, which no digest holds"}
    assert value_class(rec, 15, "outs", records) == moved                       # a token move, int64 to int32
    assert value_class(rec, 23, "outs", records) == {**moved, "as": "noop"}     # an exact widening
    assert value_class(rec, 18, "outs", records) == {"kind": "wire", "as": "move", "source": {"of": "step", "event": 17, "path": "outs"}}


def test_a_constant_is_held_to_the_bytes_its_calls_scalar_arguments_give() -> None:
    rec = recorded()
    assert value_class(rec, 12, "outs") == {"kind": "constant", "as": "alloc", "digest": hashlib.sha512(bytes(16)).hexdigest()}
    assert value_class(rec, 13, "outs") == {"kind": "constant", "as": "alloc", "digest": hashlib.sha512(b"\x20\x40" * 4).hexdigest()}
    assert value_class(rec, 20, "outs")["kind"] == "metadata"        # an empty_like is no constant
    assert value_class(rec, 14, "outs") == {"kind": "constant", "as": "noop",
                                            "why": "a fill of a view whose bytes are not its elements alone"}
    assert constant_bytes(float("-inf"), "bfloat16") == b"\x80\xff" and constant_bytes(1.5, "int32") is None
    assert constant_bytes(True, "bool") == b"\x01" and constant_bytes(-1, "int64") == b"\xff" * 8


def test_integer_metadata_is_the_records_or_read_by_none_and_from_request_values_a_gap() -> None:
    """The integer rule's values split four ways: one the host computes from the step's record (here from its token
    ids and positions) is held to those bytes, and one that is none of them fails; one no later call is handed fails as
    read by none; one computed from a Call's results is a gap the template counts, and one that gathers rows of them is
    moved."""
    rec = recorded()
    plus_one = hashlib.sha512(np.array([2, 3, 4], "<i8").tobytes()).hexdigest()
    assert value_class(rec, 16, "outs") == {"kind": "metadata", "of": "the record", "digests": [plus_one]}
    assert metadata_gaps(rec, 1) == {}
    assert value_class(rec, 20, "outs") == {"kind": "metadata", "of": "read by none",
                                            "why": "integer metadata no later call of the step is handed"}
    positions = hashlib.sha512(np.array([5, 6, 7], "<i8").tobytes()).hexdigest()
    assert value_class(rec, 17, "outs") == {"kind": "metadata", "of": "the record", "digests": [positions]}
    assert value_class(rec, 19, "outs") == {"kind": "metadata", "of": "the record",
                                            "why": "integer metadata of the step's record that is none of its fields"}
    held = R.Recorded(rec.res, None, None, frozenset(), [*EVENTS, *call(24, "aten.add.Tensor", [view(17, 3, "int64"), 0], POSITIONS),
                                                          *call(25, "aten.mm.default", [POSITIONS], view(25))])
    held.res.resolved = {**RESOLVED, 24: aten("noop", "integer metadata op")}
    assert value_class(held, 24, "outs") == {"kind": "metadata", "of": "the record", "digests": [positions]}
    ids = view(30, 3, "int64")
    valued = R.Recorded(NS(**{**vars(rec.res), "accesses": [*rec.res.accesses, {"kind": "write", "step": 1, "event": 30, "view": ids}],
                              "resolved": {**RESOLVED, 30: {"as": "compute", "pattern": "rows", "anchor": 30},
                                           **{e: aten("noop", "integer metadata op") for e in (31, 32, 33)},
                                           34: {"as": "compute", "pattern": "gemm", "anchor": 34}}}),
                        None, None, frozenset(),
                        [*EVENTS, TritonLaunch(30, None, 1, "forward", "rows", "", {"out": ids}, {}, [], None, None, 0),
                         *call(31, "aten.add.Tensor", [ids, 1], view(31, 3, "int64")),
                         *call(32, "aten.index.Tensor", [ids, [view(17, 3, "int64")]], view(32, 3, "int64")),
                         *call(33, "aten.add.Tensor", [ids, 2], view(33, 3, "int64")),
                         *call(34, "aten.mm.default", [view(31, 3, "int64"), view(32, 3, "int64")], view(34))])
    assert value_class(valued, 31, "outs") == {"kind": "gap", "as": "metadata",
                                               "why": "an integer computed from request values, which no Definition states"}
    assert R._staged(valued, {"values": [(31, "outs")]})[0]["31:outs"]["kind"] == "gap"
    assert value_class(valued, 32, "outs")["as"] == "gather"
    assert value_class(valued, 33, "outs")["of"] == "read by none" and metadata_gaps(valued, 1) == {"aten.add.Tensor": 1}


def test_a_value_staged_for_a_later_call_is_that_calls_and_a_compute_answers_its_own_events() -> None:
    rec = recorded()
    got = value_class(rec, 21, "args.out")
    assert got["kind"] == "call" and got["as"] == "staged" and [m["event"] for m in got["calls"]] == [22]
    values, staged = R._staged(rec, {"values": [(21, "args.out")]})
    assert list(staged) == [21] and values["21:args.out"] == {"kind": "call", "as": "staged"}
    one, picked = R._pick(rec, 21, 0, staged)
    assert one == {"kind": "call", "op": "stats", "as": "staged", "definition": "Gemm_v1", "of": 1} and picked is CALLS[1]
    assert value_class(rec, 21, "args.x") == {"kind": "staged", "as": "noop",
                                              "why": "staged for a Call, and no later Call of the step is handed it"}
    assert [m["event"] for m in rec.produced(10)["calls"]] == [10]
