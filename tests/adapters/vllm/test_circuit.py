"""`compiler.circuit` on hand-built plans: two ranks, each step two GEMMs of a prompt's tokens, their outputs
normed together, and a GEMM of the norm's output that emits the step's token."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path

import pytest

from verity.circuits import partition_object as PO
from verity.circuits.ops import gemm as G
from verity.commitments.periods import interface as I
from op_circuits.registry import tp_allreduce as AR

from verity_vllm.advice import Boundary
from verity_vllm.compiler import circuit as C
from verity_vllm.compiler import epoch
from verity_vllm.compiler.plan import (Advised, CallId, Carried, Output, Planned, Slice, StepPlan, Tokens, Weights)
from verity_vllm.configuration import load
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT
from verity_vllm.kernels.kernel import Call, Entry, Launch, Signature
from verity_vllm.model.weights import Region

FIND = importlib.util.find_spec
GEMM16 = (G.Gemm, {"K": 16, "N": 256, **G.GEMM_AMPERE})
NORM = (AR.AllReduceRmsNormMnnvl, {"WORLD": 2, "N": 256, "SHOT": 1, "CLUSTER": 1, "EPS": 1e-5, "FMA": True})
GEMM8 = (G.Gemm, {"K": 256, "N": 8, **G.GEMM_AMPERE})
SIG = Signature("k", Entry.DISPATCHER, writes=())


def planned(op: str, defn: tuple, *sources: dict) -> Planned:
    call = Call(definition=defn[0], statics=defn[1], inputs={}, outputs={}, rows=None)
    return Planned(launch=Launch(signature=SIG, calls=(call,) * len(sources)), operation=op, layer=0, sources=sources)


def rank_plan(step: int, rank: int, **edit: dict) -> tuple[Planned, ...]:
    def out(launch: int, call: int = 0, port: str = "o0") -> Output:
        return Output(call=CallId(step=step, rank=rank, launch=launch, call=call), port=port, rows=None, columns=None)

    gemm = {"x": (Tokens(request=0, rows=Slice(start=0, stop=1)),), "w": (Weights(region=f"r{rank}/up", rows=None),)}
    norm = {"parts": (out(0, 0), out(0, 1)), "res": (out(0, 1),), "w": (Weights(region=f"r{rank}/norm", rows=None),)}
    down = {"x": (out(1),), "w": (Weights(region=f"r{rank}/down", rows=None),)}
    return (planned("linear", GEMM16, gemm, gemm), planned("all_reduce_rmsnorm", NORM, {**norm, **edit}),
            planned("linear", GEMM8, down))


def plans(steps: int, **edit: dict) -> list[StepPlan]:
    return [StepPlan(step=s, replay_block=s, launches=tuple(rank_plan(s, r, **edit) for r in range(2)),
                     emits={0: (Output(call=CallId(step=s, rank=0, launch=2, call=0), port="o0", rows=None, columns=None),)})
            for s in range(steps)]


REGIONS = tuple(Region(name=f"r{r}/{p}", rank=r, parameter=p, leaf_bits=16, leaves=n)
                for r in range(2) for p, n in (("up", 4096), ("norm", 256), ("down", 2048)))


def emit(steps: int, **edit: dict) -> C.Emitted:
    return C.circuit("epoch", plans(steps, **edit), [Boundary(boundary=b, before_step=b) for b in range(steps)], REGIONS)


def test_cores_checks_accept_the_circuit_and_its_two_levels_cover_every_call() -> None:
    """Core's checks accept the circuit (wires, order, inputs, ranks, proof blocks), and its partition, a replay block
    a coarse block and a call a fine one, verifies and covers every call of the plans once."""
    e = emit(2)
    c = e.circuit
    I.check_wires(c.layouts, c.wires, c.cuts, c.order)
    I.check_inputs(c.layouts, c.cuts, c.wires, c.registered, c.ingress, (), c.free, c.ranks)
    for tid in c.ids:
        I.check_proof_block(c.template(tid), c.cuts.get(tid))
    calls = {(i.step, i.rank, i.launch, i.call) for i in e.instances}
    assert len(e.instances) == len(calls) == 2 * 2 * 4 == sum(c.units.values())
    assert [r.units for r in c.ranks.of] == [{tid: n // 2 for tid, n in c.units.items()}] * 2
    assert {r.param for r in c.reads} == {g.name for g in REGIONS}
    assert [(b.boundary, b.steps) for b in e.replay_blocks] == [(0, range(0, 1)), (1, range(1, 2))]
    root = {(t, u): k for k, (t, u) in enumerate((t, u) for t, at, n in c.ranges for u in range(at, at + n))}
    at = [sorted(root[i.template, i.unit] for i in e.instances if i.replay_block == b) for b in range(2)]
    assert all(ks == list(range(ks[0], ks[-1] + 1)) for ks in at)
    program, query = c.program()
    part = PO.build(program, query, [[(ks[0], ks[-1] + 1) for ks in at], [(k, k + 1) for k in range(len(root))]])
    assert PO.verify(part, program).ok


def test_the_description_does_not_grow_with_its_members() -> None:
    """Wires and registered reads are stated per template and pattern: four steps state as many as two. (Core's
    ingress names one step, so it is stated once a step.)"""
    two, four = emit(2).circuit, emit(4).circuit
    assert sum(four.units.values()) == 2 * sum(two.units.values())
    for k in ("wires", "reads"):
        assert len(getattr(four, k)) == len(getattr(two, k)), k


@pytest.mark.parametrize(("edit", "kind"), [
    ({"res": (Carried(cache="kv", rank=0, layer=0, request=0, rows=Slice(start=0, stop=1)),)}, "carried"),
    ({"w": (Weights(region="r1/norm", rows=None),)}, "peer"),
    ({"w": (Weights(region="r0/norm", rows=Slice(start=1, stop=2)),)}, "registered-rows"),
    ({"res": (Output(call=CallId(step=0, rank=0, launch=0, call=0), port="o0", rows=Slice(start=0, stop=1), columns=None),)}, "partial"),
    ({"res": (Advised(rows=1),)}, "width"),
    ({"res": (Advised(rows=256), Tokens(request=0, rows=Slice(start=0, stop=1)))}, "mixed"),
    ({"w": (Weights(region="r0/down", rows=None),)}, "registered-width"),
    ({"parts": (Output(call=CallId(step=0, rank=0, launch=0, call=0), port="o0", rows=None, columns=None),)}, "partial"),
])
def test_each_inexpressible_form_is_refused_by_name_with_its_count(edit: dict, kind: str) -> None:
    """A form Core cannot state is refused before any circuit is built, naming the kind and how many port reads."""
    with pytest.raises(Refused) as e:
        C.circuit("epoch", plans(1, **edit),
                  [Boundary(boundary=0, before_step=0)], REGIONS)
    assert e.value.reason == "wiring-inexpressible" and f"{kind}: " in e.value.detail
    assert kind in C.INEXPRESSIBLE


def test_a_row_read_of_a_region_declares_those_rows_and_another_ranks_output_is_a_join() -> None:
    """The norm's weights read as row 2 of a four-row table are declared at that row's first word, not the whole table;
    the residual read from the other rank's GEMM is a wire of the join, after both ranks' own."""
    tables = tuple(Region(name=f"r{r}/table", rank=r, parameter="table", leaf_bits=16, leaves=4 * 256) for r in range(2))
    other = {r: Output(call=CallId(step=0, rank=1 - r, launch=0, call=1), port="o0", rows=None, columns=None)
             for r in range(2)}
    plan = StepPlan(step=0, replay_block=0, launches=tuple(
        rank_plan(0, r, w=(Weights(region=f"r{r}/table", rows=Slice(start=2, stop=3)),), res=(other[r],))
        for r in range(2)), emits=plans(1)[0].emits)
    c = C.circuit("epoch", [plan], [Boundary(boundary=0, before_step=0)], REGIONS + tables).circuit
    assert {(r.param, r.base) for r in c.reads if r.port == "w" and "table" in r.param} == \
        {("r0/table", 2 * 256), ("r1/table", 2 * 256)}
    joins = c.wires[sum(r.wires for r in c.ranks.of):]
    assert joins and {w.port for w in joins} == {"res"}


def test_advice_rows_are_named_free_and_a_step_outside_its_replay_block_is_refused() -> None:
    """A value the hardware decides is a free row of kind advice; a plan in a replay block that does not hold its
    step is refused ``advice-malformed``."""
    c = emit(1, res=(Advised(rows=256),)).circuit
    assert {(f.port, f.kind) for f in c.free} == {("res", "advice")}
    with pytest.raises(Refused) as e:
        C.circuit("epoch", plans(2), [Boundary(boundary=0, before_step=0)], REGIONS)
    assert e.value.reason == "advice-malformed"


@pytest.mark.parametrize(("steps", "boundaries", "regions", "match"), [
    pytest.param(plans(1), [Boundary(boundary=1, before_step=0)], REGIONS, "advice-malformed: boundaries .* are not "
                 "numbered from 0", id="boundaries-misnumbered"),
    pytest.param(plans(1) * 2, [Boundary(boundary=0, before_step=0)], REGIONS, "advice-malformed: a step is planned "
                 "twice", id="step-twice"),
    pytest.param(plans(1), [Boundary(boundary=0, before_step=0)], REGIONS[1:], "parameter-unmapped: r0/up is no "
                 "region", id="region-missing"),
])
def test_an_epoch_its_advice_or_weights_cannot_hold_is_refused(steps: list[StepPlan], boundaries: list[Boundary],
                                                               regions: tuple[Region, ...], match: str) -> None:
    with pytest.raises(Refused, match=match):
        C.circuit("epoch", steps, boundaries, regions)


def test_the_compilers_digest_moves_with_cores_circuit_form_and_refuses_a_library_it_cannot_read(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The digest covers the source of Core's circuit form, which emits the circuit; a library module the compiler
    imports with no source to read is refused rather than left out."""
    d = DEFAULT.resolve(load("glm53-fp8-b300-tp8-mtp5"), (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes())
    form = Path(I.__file__).resolve()
    before, read = epoch.digest(d), Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"\n" if p == form else b""))
    assert epoch.digest(d) != before
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda m, *a: None if m == I.__name__ else find(m, *a))
    with pytest.raises(Refused) as e:
        epoch.digest(d)
    assert e.value.reason == "build-mismatch" and I.__name__ in e.value.detail


def _raises(module: str, *a: object) -> None:
    raise ImportError(module)


@pytest.mark.parametrize(("patch", "match"), [
    pytest.param(lambda m, *a: _raises(m) if m == I.__name__ else FIND(m, *a), "which is not installed",
                 id="not-installed"),
    pytest.param(lambda m, *a: importlib.machinery.ModuleSpec(m, None, origin="/lib/interface.so") if m == I.__name__
                 else FIND(m, *a), "interface.so, which has no source", id="no-source"),
])
def test_a_library_the_compiler_imports_without_a_source_is_refused(monkeypatch: pytest.MonkeyPatch, patch,
                                                                     match: str) -> None:
    d = DEFAULT.resolve(load("glm53-fp8-b300-tp8-mtp5"), (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes())
    monkeypatch.setattr(importlib.util, "find_spec", patch)
    with pytest.raises(Refused, match=f"build-mismatch: the compiler imports {I.__name__}.*{match}"):
        epoch.digest(d)


def test_a_relative_import_with_no_source_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    d = DEFAULT.resolve(load("glm53-fp8-b300-tp8-mtp5"), (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes())
    source, read = Path(epoch.__file__).resolve(), Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"\nfrom .nowhere import x\n" if p == source else b""))
    with pytest.raises(Refused, match=r"build-mismatch: .*epoch.py imports \.nowhere, which has no source"):
        epoch.digest(d)
