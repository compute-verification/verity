"""`compiler.joined`: a description of two steps on two ranks, written by hand, as one circuit joined from its
ranks. Each rank's step is a ``Gemm_v2{K=16, N=256}`` of its own registered shard, the two ranks' results all-reduced with
the residual and normed (``AllReduceRmsNormMnnvl_v1``, two outputs, each rank's reading the other's part), and two
``Gemm_v2{K=256, N=8}``, one on each output."""
from __future__ import annotations

import json

import pytest

from verity.circuits import partition_object as PO
from verity.circuits.codec import descriptor_id
from verity.circuits.defs import bind
from verity.circuits.ops import gemm as G
from verity.commitments.periods import interface as I
from verity_vllm import adapter as A
from op_circuits.registry import tp_allreduce as AR
from verity_vllm.recorder import epoch_plugin as EP
from verity_vllm.compiler import joined as J
from verity_vllm.compiler.epoch_circuit import read
from verity_vllm.compiler.wiring import named

#: each Definition as the description names it (its own id) and as the circuit does (its descriptor id)
DEFS = (bind(G.Gemm, K=16, N=256, **G.GEMM_AMPERE),
        bind(AR.AllReduceRmsNormMnnvl, WORLD=2, N=256, SHOT=1, CLUSTER=1, EPS=1e-5, FMA=True),
        bind(G.Gemm, K=256, N=8, **G.GEMM_AMPERE))
(ID16, IDNORM, ID8), (G16, NORM, G8) = (fn.id for fn in DEFS), (descriptor_id(fn) for fn in DEFS)
#: a rank's weights as the wires number them: the first GEMM's, its x, the norm's and the second GEMM's
X, NW, W8, LEAVES = 4096, 4112, 4368, 6416
REGISTERED = {f"r{r}/weights": (LEAVES, 16) for r in (0, 1)}
SEGMENT = [[ID16, "gemm", [[["w", X, 16, []]], [["w", 0, 4096, []]]], 1],
           [IDNORM, "allreduce", [[["ring", ["n", 1, 0, 256, []], 256, 2, False]], [["n", 1, 0, 256, []]],
                                  [["w", NW, 256, []]]], 1],
           [ID8, "normed", [[["n", 1, 0, 256, []]], [["w", W8, 2048, []]]], 1],
           [ID8, "residual", [[["n", 2, 256, 256, []]], [["w", W8, 2048, []]]], 1]]
WIRING = [[named(SEGMENT), []]]


def step(s: int, **edit) -> dict:
    return {"kind": "step", "step": s, "block": s, "units": [[0, 1, s], [1, 1, s], [2, 2, 2 * s]],
            "wires": {"wiring": named(WIRING), "params": []}, **edit}


def boundary(k: int) -> dict:
    return {"kind": "boundary", "boundary": k, "before_step": k}


HEAD = [{"kind": "header", "schema": "x", "ranks": 2},
        *({"kind": "template", "template": t, "id": i} for t, i in enumerate((ID16, IDNORM, ID8))),
        {"kind": "segment", "segment": named(SEGMENT), "units": SEGMENT},
        {"kind": "wiring", "wiring": named(WIRING), "items": WIRING}]
FIRST = [*HEAD, boundary(0), step(0), boundary(1)]
BOTH = [*FIRST, step(1), boundary(2)]


@pytest.fixture(scope="module")
def both() -> J.Joined:
    return J.translate(read(BOTH), REGISTERED)


def positions(c: I.Circuit, tid: str) -> list[int]:
    return [u for t, at, n in c.order for u in range(at, at + n) if t == tid]


def test_the_circuit_is_joined_from_the_ranks_and_its_partition_verifies(both):
    """The circuit builds with its order checked, states its two ranks (each rank's units and own wires), reads each rank's
    shard under its own name, and its partition, a stage-one block a coarse block and a call a fine one, verifies."""
    c = both.circuit
    I.check_order(c.units, c.wires, c.order)
    assert c.units == {G16: 4, NORM: 4, G8: 8} and [r.units for r in c.ranks.of] == [{G16: 2, NORM: 2, G8: 4}] * 2
    assert c.cuts == {NORM: {"parts": 2}}
    assert {r.param for r in c.reads if r.reader == G16 and r.at in (0, 1)} == {"r0/weights"}
    assert {r.param for r in c.reads if r.reader == G16 and r.at in (2, 3)} == {"r1/weights"}
    joins = c.wires[sum(r.wires for r in c.ranks.of):]
    assert joins and all(w.reader == NORM and w.writer == G16 and w.port == "parts" for w in joins)
    assert PO.levels(both.partition) == [[(0, 8), (8, 16)], [(i, i + 1) for i in range(16)]]
    assert PO.verify(both.partition, both.program).ok
    assert both.partition["program"] == PO.build(*c.program())["program"]


def test_root_order_puts_a_collectives_parts_first_and_keeps_its_calls_as_the_epoch_grows(both):
    """In a step each rank's calls keep their order, and the all-reduce waits on the other rank's part: rank 0's GEMM, rank
    1's, then each rank's all-reduce and its two readers. One GEMM a rank a step sits at template positions [0, 1] after
    the first step and [0, 2, 1, 3] after the second, while the first step's root calls and blocks stay as they were."""
    calls = both.map.calls
    assert [(c.rank, c.definition) for c in calls[:8]] == [(0, G16), (1, G16), (0, NORM), (0, G8), (0, G8), (1, NORM),
                                                           (1, G8), (1, G8)]
    first = J.translate(read(FIRST), REGISTERED)
    assert positions(first.circuit, G16) == [0, 1] and positions(both.circuit, G16) == [0, 2, 1, 3]
    assert first.map.calls == calls[:8] and first.map.blocks == both.map.blocks[:1]
    assert [lv[:len(lv1)] for lv, lv1 in zip(PO.levels(both.partition), PO.levels(first.partition))] == \
        PO.levels(first.partition)


def test_the_map_names_each_calls_sources_and_its_inverse_agrees(both):
    """Every root call is its rank, step, template and unit, and the inverse gives it back; the all-reduce has two outputs,
    reads its own rank's GEMM and the peer's, and the second GEMM reads its second output."""
    calls, roots = both.map.calls, both.map.roots
    assert len(roots) == len(calls) and all(roots[(c.rank, c.template, c.unit)] == i for i, c in enumerate(calls))
    norm = calls[5]
    assert (norm.rank, norm.step, norm.template, norm.unit, norm.results) == (1, 0, 1, 0, (256, 256))
    parts = norm.operands[0]
    assert [(s.kind, s.rank, s.root) for s in parts] == [("result", 0, 0), ("result", 1, 1)]
    assert norm.operands[2] == (J.Source("registered", 1, None, "r1/weights", NW, 256),)
    assert calls[7].operands[0] == (J.Source("result", 1, 5, "", 256, 256),)
    assert any(w.reader == G8 and w.out == "o1" for w in both.circuit.wires)


def test_a_gap_and_an_unwired_step_are_refused_by_name():
    """A template no Definition states and a step the description states no wires for are each refused, by step, with the
    calls they cover, before anything is built."""
    gap = {"kind": "template", "template": 3, "gap": "no Definition", "route": "topk", "what": "TopK{}"}
    with pytest.raises(J.Refused) as got:
        J.translate(read([*HEAD, gap, boundary(0), step(0, units=[[0, 1, 0], [1, 1, 0], [2, 2, 0], [3, 1, 0]]), boundary(1)]),
                    REGISTERED)
    assert [(r.step, r.kind, r.calls) for r in got.value.why] == [(0, "gap", 2)] and "topk" in got.value.why[0].what
    unwired = {k: v for k, v in step(1).items() if k != "wires"} | {"unwired": "a step of no request"}
    with pytest.raises(J.Refused) as got:
        J.translate(read([*FIRST, unwired, boundary(2)]), REGISTERED)
    assert [(r.step, r.kind, r.what, r.calls) for r in got.value.why] == [(1, "unwired", "a step of no request", 8)]


def test_the_closed_epochs_circuit_is_the_translation(tmp_path):
    """An epoch read back from its directory gives the translation as its circuit once its advice ends with its close,
    and each root call is the call block the map names; before the close it refuses."""
    (tmp_path / EP.CIRCUIT).write_text("".join(json.dumps(r) + "\n" for r in BOTH))
    epoch = A.Epoch(tmp_path, None, A.Adapter(tmp_path, None, tmp_path, registered=REGISTERED))
    with pytest.raises(RuntimeError, match="not closed"):
        epoch.circuit
    (tmp_path / EP.ADVICE).write_text(json.dumps({"kind": "close"}) + "\n")
    got = epoch.circuit
    assert PO.verify(got.partition, got.program).ok
    c = got.map.calls[got.map.roots[(1, 2, 3)]]
    assert (c.rank, c.step, c.template, c.unit) == (1, 1, 2, 3)
