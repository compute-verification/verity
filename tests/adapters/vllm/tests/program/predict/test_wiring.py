"""`program.predict.wiring`: a step's wires as a description states them, expanded to the fold's units."""
from __future__ import annotations

from verity_vllm.program.predict.wiring import digest, expand, first_difference, named

SEGMENT = [
    ["Embed_v1{START=$(10*r)}", "t=N/embed", [[["h"]], [["w", "$(a0)", 40, []]]], 2],
    ["Reduce_v1{N=4}", "t=N/layers.$(a1)/reduce", [[["ring", ["n", 2, 0, 4, []], 4, 4, False]]], 1],
    ["Reduce_v1{N=4}", "t=N/layers.$(a1)/reduce", [[["ring", ["n", 2, 0, 4, []], 4, 4, True]]], 1],
    ["Const64[0x$h16(p0+1)]_v1", "t=N/pos", [], 1],
    ["Rows_v1{T=$(p0+p1)}", "t=N/rows", [[["h"], ["h"], ["rows", "$(a2+4-(p1-1))", "$(p1)", 8, 8]], [["n", 1, 0, "$((p0-1)*2)", [1, 0, 0]]]], 1],
]


def test_a_segment_expands_at_a_rank_under_its_args_and_the_steps_parameters():
    """Numbers and ids take the step's parameters, the segment's args and the rank; a collective's operand puts its own part
    at the rank's place, its peers' merged where they are adjacent and stated so; ``rows`` reads consecutive calls; adjacent
    carried values are one; adjacent equal units are one, across segments too."""
    seg = named(SEGMENT)
    units = expand([[seg, [100, 3, 7]], [seg, [100, 3, 7]]], {seg: SEGMENT}, [5, 2], 1)
    assert units[0] == ["Embed_v1{START=10}", "t=N/embed", [[["h"]], [["w", 100, 40, []]]], 2]
    assert units[1][1:3] == ["t=N/layers.3/reduce", [[["p", "peers_N", 4, []], ["n", 2, 0, 4, []], ["p", "peers_N", 4, []],
                                                       ["p", "peers_N", 4, []]]]]
    assert units[2][2] == [[["p", "peers_N", 4, []], ["n", 2, 0, 4, []], ["p", "peers_N", 8, []]]]
    assert units[3][0] == "Const64[0x0000000000000006]_v1"
    assert units[4] == ["Rows_v1{T=7}", "t=N/rows", [[["h"], ["n", 10, 8, 8, []], ["n", 9, 8, 8, []]], [["n", 1, 0, 8, [1, 0, 0]]]], 1]
    assert units[5:] == units[:5] and len(units) == 10
    head = named(SEGMENT[:1])
    assert expand([[head, [100]], [head, [100]]], {head: SEGMENT[:1]}, [], 0) == [
        ["Embed_v1{START=0}", "t=N/embed", [[["h"]], [["w", 100, 40, []]]], 4]]


def test_an_operands_repeated_sources_are_abbreviated_as_the_fold_abbreviates_them():
    """``each`` in an operand repeats its sources under its name; past `SOURCES` sources the operand is its first and last
    halves around ``["more"]``, whether they come from one repetition or several."""
    seg = [["Mha_v1{T=$(p0)}", "t=N/mha", [[["each", "j", "$(p0)", [["n", "$(10+j)", 0, 4, []], ["n", 3, "$(8*j)", 8, []]]]]], 1]]
    name = named(seg)
    two = expand([[name, []]], {name: seg}, [2], 0)[0][2][0]
    assert two == [["n", 10, 0, 4, []], ["n", 3, 0, 8, []], ["n", 11, 0, 4, []], ["n", 3, 8, 8, []]]
    many = expand([[name, []]], {name: seg}, [40], 0)[0][2][0]
    assert len(many) == 33 and many[16] == ["more"]
    assert many[:2] == [["n", 10, 0, 4, []], ["n", 3, 0, 8, []]] and many[15] == ["n", 3, 56, 8, []]
    assert many[17] == ["n", 42, 0, 4, []] and many[-1] == ["n", 3, 312, 8, []]


def test_the_first_difference_names_the_call_and_what_differs():
    seg = named(SEGMENT)
    units = expand([[seg, [100, 3, 7]]], {seg: SEGMENT}, [5, 2], 0)
    assert first_difference(units, units) is None and digest(units) == digest([list(u) for u in units])
    other = [list(u) for u in units]
    other[4] = [other[4][0], other[4][1], [other[4][2][0], [["n", 2, 0, 8, [1, 0, 0]]]], 1]
    assert first_difference(units, other) == ('call 5 (Rows_v1{T=7} at t=N/rows): operand 1\'s source [["n", 1, 0, 8, [1, 0, 0]]] '
                                              'where the fold has [["n", 2, 0, 8, [1, 0, 0]]]')
    other[1] = ["Reduce_v2{N=4}", *other[1][1:]]
    assert first_difference(units, other).startswith("call 2: the Definition Reduce_v1{N=4} where the fold has Reduce_v2{N=4}")
    assert first_difference(units, units[:-1]) == "6 calls where the fold has 5"
