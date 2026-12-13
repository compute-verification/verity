"""`members._reaching`, the per-member index `_wired_roots` reads, gives the wires a scan of every range and wire by
`_wire_reaches` gives, in their order, on random partitions with empty ranges and wires of every reader; and
`_wired_roots` names a cut port's rows as the block circuit does."""

from __future__ import annotations

import random

import pytest

from verity.protocols.proof.spot.verifier.one_stage import members as M


def test_reaching_is_the_scan_of_every_range_and_wire():
    rnd = random.Random(1)
    for _ in range(600):
        ranges, at = [], 0
        for k in range(rnd.randint(1, 8)):
            c = rnd.choice([0, 1, 2, 3, 5, 8])
            ranges.append((k, rnd.choice("ABC"), at, c))
            at += c
        lbase = M._local_bases(ranges)
        wires = [{"reader": rnd.choice("ABC"), "cut": (0, rnd.choice([0, 1, 2, 4])), "at": rnd.randint(0, 10),
                  "radix": [rnd.randint(1, 6), rnd.randint(1, 3)], "i": i} for i in range(rnd.randint(0, 6))]
        reach = M._reaching(ranges, lbase, wires)
        for first in range(at + 1):
            for n in range(1, 5):
                assert reach(first, n) == [w for w in wires if M._wire_reaches(ranges, lbase, first, n, w)]


@pytest.mark.parametrize("cuts,rows", [({"R": {"x": 2}}, ["x#0", "x#1"]), ({}, ["x"])])
def test_a_wired_ports_rows_take_their_writers_tree_under_the_block_circuits_names(monkeypatch, cuts, rows):
    """`OneStageZk`'s `cutWiringT` guards: a reader `R/c0` whose port ``x`` C cuts two ways, a wire a row from `W`'s
    output ``y``, holds that field's tree under ``x#0`` and ``x#1`` and never under ``x``; uncut, under ``x``. A root
    of the member's own at such a row is refused by the row's name."""
    wire = {"reader": "R", "port": "x", "writer": "W", "out": "y", "at": 0, "radix": [2], "base": 0, "step": [1]}
    wires = [wire | {"cut": [j, 1]} for j in range(len(rows))]
    monkeypatch.setattr(M.EG, "has_edge", lambda desc: True)
    monkeypatch.setattr(M.EG, "io_cuts", lambda desc, ranges: cuts)
    monkeypatch.setattr(M.EG, "edges", lambda desc, ranges, wiring: {"wires": wires})
    ranges, ms = [(0, "W", 0, 2), (1, "R", 2, 2)], {"W/c0": {"units": [[0, 2]]}, "R/c0": {"units": [[2, 4]]}}
    ft = {"W": [("y", {"domain": "dd", "leaves": 2, "root": "aa"})]}
    got = M._wired_roots({}, ranges, ms, ft, {"R/c0": [{"port": "z", "root": "bb"}]})
    assert got["W/c0"] == [] and [(r["port"], r["root"]) for r in got["R/c0"]] == [("z", "bb")] + [(p, "aa") for p in rows]
    with pytest.raises(M._Refused) as e:
        M._wired_roots({}, ranges, ms, ft, {"R/c0": [{"port": rows[-1], "root": "bb"}]})
    assert str(e.value) == M.own_root_why("R/c0", rows[-1])
