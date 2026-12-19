"""`compiler.circuit` on hand-built plans: two ranks, each step two GEMMs of a prompt's tokens, their outputs
normed together, and a GEMM of half the norm's output that emits the step's token."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from verity.circuits.ops import gemm as G
from verity.commitments.periods import interface as I
from op_circuits.registry import tp_allreduce as AR

from verity_vllm.advice import Boundary
from verity_vllm.compiler import circuit as C
from verity_vllm.compiler import description as D
from verity_vllm.compiler import epoch
from verity_vllm.compiler.plan import (Advised, CallId, Carried, Constant, Output, Planned, Slice, Source, StepPlan,
                                       Tokens, Weights)
from verity_vllm.configuration import load
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT
from verity_vllm.kernels.kernel import (Argument, Call, Entry, Launch, Operand, Rows, Signature, ViewRule,
                                        column_runs)
from verity_vllm.model.weights import Region

FIND = importlib.util.find_spec
CODEC = "verity.circuits.codec"
GEMM16 = (G.Gemm, {"K": 16, "N": 256, **G.GEMM_AMPERE})
NORM = (AR.AllReduceRmsNormMnnvl, {"WORLD": 2, "N": 256, "SHOT": 1, "CLUSTER": 1, "EPS": 1e-5, "FMA": True})
GEMM8 = (G.Gemm, {"K": 256, "N": 8, **G.GEMM_AMPERE})
SIG = Signature("k", Entry.DISPATCHER, writes=())


def arg(rows: Rows = Rows.WHOLE) -> Argument:
    return Argument(argument="a", rows=rows, view=ViewRule.CONTIGUOUS, holds=Operand(name="v"))


def planned(op: str, defn: tuple, *sources: dict, rows: range | None = None) -> Planned:
    ports = {p: arg(Rows.PER_TOKEN if rows is not None and p == "x" else Rows.WHOLE) for p in sources[0]}
    call = Call(definition=defn[0], statics=defn[1], inputs=ports, outputs={"o0": arg()}, rows=rows)
    return Planned(launch=Launch(signature=SIG, calls=(call,) * len(sources)), operation=op, layer=0, sources=sources)


def out(step: int, rank: int, launch: int, call: int = 0, **cut: object) -> Output:
    return Output(call=CallId(step=step, rank=rank, launch=launch, call=call), port="o0", rows=cut.get("rows"),
                  columns=cut.get("columns"))


def rank_plan(step: int, rank: int, down: Output | None = None, **edit: tuple[Source, ...]) -> tuple[Planned, ...]:
    gemm = {"x": (Tokens(request=0, rows=Slice(start=step, stop=step + 1)),), "w": (Weights(region=f"r{rank}/up", rows=None),)}
    norm = {"parts": (out(step, rank, 0, 0), out(step, rank, 0, 1)), "res": (out(step, rank, 0, 1),),
            "w": (Weights(region=f"r{rank}/norm", rows=None),)}
    half = down or out(step, rank, 1, columns=column_runs(0, 256))
    return (planned("linear", GEMM16, gemm, gemm), planned("all_reduce_rmsnorm", NORM, {**norm, **edit}),
            planned("linear", GEMM8, {"x": (half,), "w": (Weights(region=f"r{rank}/down", rows=None),)}))


def plans(steps: int, ranks: dict[int, dict] | None = None, **edit: tuple[Source, ...]) -> list[StepPlan]:
    return [StepPlan(step=s, replay_block=s, launches=tuple(rank_plan(s, r, **(ranks or {}).get(r, {}), **edit)
                                                            for r in range(2)),
                     emits={0: (out(s, 0, 2),)}) for s in range(steps)]


REGIONS = tuple(Region(name=f"r{r}/{p}", rank=r, parameter=p, leaf_bits=16, leaves=n)
                for r in range(2) for p, n in (("up", 4096), ("norm", 256), ("down", 2048), ("table", 4 * 256)))
HELD = C.Held(prompts={0: 4}, before=frozenset({0}), written={})


def emit(steps: list[StepPlan], held: C.Held = HELD, regions: tuple[Region, ...] = REGIONS) -> C.Emitted:
    return C.circuit(steps, [Boundary(boundary=b, before_step=b) for b in range(len(steps))], regions, held)


def port(e: C.Emitted, path: tuple[int, ...], k: int) -> D.Port:
    return next(x.inputs[k] for x in e.description.instances if x.path == path)


def test_each_plan_source_is_a_slice_of_its_slot_or_its_producer_and_every_slot_has_its_origin() -> None:
    """Tokens read a prompt's ingress slot, Weights a region whole, an Output its producer's output (a column run of
    it, a bit range), and the step's emitted tokens are the description's outputs; instances run in replay blocks."""
    e = emit(plans(2))
    d = e.description
    assert len(d.instances) == 2 * 2 * 4 and [x.replay_block for x in d.instances] == [0] * 8 + [1] * 8
    assert port(e, (1, 0, 0, 1, 0), 0) == (D.Slice(source="prompt/0", start=256, bits=256),)
    assert port(e, (1, 0, 0, 1, 0), 1) == (D.Slice(source="r0/up", start=0, bits=65536),)
    assert port(e, (0, 1, 1, 0, 0), 0) == (D.Slice(source=D.Output(instance=(0, 1, 0, 0, 0), port=0), start=0, bits=4096),
                                           D.Slice(source=D.Output(instance=(0, 1, 0, 1, 0), port=0), start=0, bits=4096))
    assert port(e, (0, 1, 2, 0, 0), 0) == (D.Slice(source=D.Output(instance=(0, 1, 1, 0, 0), port=0), start=0, bits=4096),)
    assert d.outputs == tuple((D.Slice(source=D.Output(instance=(s, 0, 2, 0, 0), port=0), start=0, bits=128),)
                              for s in range(2))
    assert dict(d.inputs) == {"prompt/0": 4 * 256} | {g.name: g.leaves * 16 for g in REGIONS if "table" not in g.name}
    assert d.origins == {"prompt/0": D.Origin.INGRESS} | {g.name: D.Origin.REGISTERED for g in REGIONS
                                                          if "table" not in g.name}
    assert [(b.boundary, b.steps) for b in e.replay_blocks] == [(0, range(0, 1)), (1, range(1, 2))]


def test_a_strided_column_cut_is_one_slice_with_an_axis() -> None:
    e = emit(plans(1, ranks={0: {"down": out(0, 0, 1, columns=column_runs(0, 128, 256, 2))}}))
    assert port(e, (0, 0, 2, 0, 0), 0) == (D.Slice(source=D.Output(instance=(0, 0, 1, 0, 0), port=0), start=0,
                                                    bits=2048, axes=((2, 4096),)),)


def test_a_row_read_of_a_region_and_another_ranks_output_are_slices() -> None:
    """The norm's weights read as row 2 of a four-row table are that row's bits; the residual read from the other
    rank's GEMM is its instance's output."""
    e = emit(plans(1, ranks={r: {"w": (Weights(region=f"r{r}/table", rows=Slice(start=2, stop=3)),),
                                 "res": (out(0, 1 - r, 0, 1),)} for r in range(2)}))
    for r in range(2):
        assert port(e, (0, r, 1, 0, 0), 2) == (D.Slice(source=f"r{r}/table", start=2 * 4096, bits=4096),)
        assert port(e, (0, r, 1, 0, 0), 1) == (D.Slice(source=D.Output(instance=(0, 1 - r, 0, 1, 0), port=0), start=0,
                                                        bits=4096),)
    assert dict(e.description.inputs)["r0/table"] == 4 * 4096


def test_a_constant_is_a_literal_and_each_advised_piece_is_its_own_advice_slot() -> None:
    e = emit(plans(1, res=(Constant(words=tuple(range(256)), bits=16),)))
    assert port(e, (0, 0, 1, 0, 0), 1) == (D.Slice(source=D.Literal(bits=4096, value=sum(w << 16 * w for w in range(256))),
                                                    start=0, bits=4096),)
    e = emit(plans(1, res=(Advised(rows=1),)))
    assert port(e, (0, 1, 1, 0, 0), 1) == (D.Slice(source="advice/0.1.1.0.0/res/0", start=0, bits=4096),)
    advice = {n: b for n, b in e.description.inputs if e.description.origins[n] is D.Origin.ADVICE}
    assert advice == {f"advice/0.{r}.1.0.0/res/0": 4096 for r in range(2)}


def test_a_carried_row_is_its_last_writer_in_an_earlier_replay_block_else_the_state_before_the_epoch() -> None:
    """Rank r's step-0 GEMM wrote KV row 0 in replay block 0: step 1 reads that instance's output, and step 0, which
    has no earlier writer, the prior-state slot of a request open before the epoch."""
    written = {(r, 0, "kv", 0): {0: ((0, out(0, r, 0, 1)),)} for r in range(2)}
    e = emit([StepPlan(step=s, replay_block=s, emits={}, launches=tuple(
        rank_plan(s, r, res=(Carried(cache="kv", rank=r, layer=0, request=0, rows=Slice(start=0, stop=1)),))
        for r in range(2))) for s in range(2)], replace(HELD, written=written))
    assert port(e, (1, 1, 1, 0, 0), 1) == (D.Slice(source=D.Output(instance=(0, 1, 0, 1, 0), port=0), start=0, bits=4096),)
    assert port(e, (0, 1, 1, 0, 0), 1) == (D.Slice(source="prior/r1/kv/0/0", start=0, bits=4096),)
    assert e.description.origins["prior/r1/kv/0/0"] is D.Origin.PRIOR
    with pytest.raises(Refused, match="prefix-unattributed: .* request 0's kv rows 0 to 1 at layer 0"):
        emit(plans(1, res=(Carried(cache="kv", rank=0, layer=0, request=0, rows=Slice(start=0, stop=1)),)),
             replace(HELD, before=frozenset()))


def test_a_per_row_call_is_an_instance_a_row_each_reading_its_own_row() -> None:
    """A per-row GEMM over two tokens is two instances, each port of a token's row its own; a reader of its second
    row reads the second instance; rows that do not match the applications are refused."""
    rows = {"x": (Tokens(request=0, rows=Slice(start=0, stop=2)),), "w": (Weights(region="r0/up", rows=None),)}
    step = StepPlan(step=0, replay_block=0, launches=((planned("linear", GEMM16, rows, rows=range(2)),
                                                       planned("linear", GEMM16, rows, rows=range(2))),), emits={
        0: (out(0, 0, 0, rows=Slice(start=1, stop=2)),)})
    e = emit([step])
    assert [x.path for x in e.description.instances] == [(0, 0, 0, 0, 0), (0, 0, 0, 0, 1), (0, 0, 1, 0, 0), (0, 0, 1, 0, 1)]
    assert port(e, (0, 0, 0, 0, 1), 0) == (D.Slice(source="prompt/0", start=256, bits=256),)
    assert e.description.outputs == ((D.Slice(source=D.Output(instance=(0, 0, 0, 0, 1), port=0), start=0, bits=4096),),)
    three = {**rows, "x": (Tokens(request=0, rows=Slice(start=0, stop=3)),)}
    with pytest.raises(Refused, match=r"circuit-malformed: .* x: pieces of \[3\] rows for 2 applications"):
        emit([replace(step, launches=((planned("linear", GEMM16, three, rows=range(2)),),), emits={})])


@pytest.mark.parametrize(("edit", "match"), [
    pytest.param({"res": (Tokens(request=0, rows=Slice(start=0, stop=2)),)}, "prompt/0 read in rows of 2048 bits and of 256",
                 id="two-widths"),
    pytest.param({"parts": (out(0, 0, 0),)}, "port 0: 4096 bits, the template's 8192", id="port-bits"),
    pytest.param({"res": (out(0, 0, 7),)}, "launch=7.* no planned call", id="no-call"),
    pytest.param({"res": (Tokens(request=5, rows=Slice(start=0, stop=1)),)}, "request 5, which never arrived",
                 id="no-prompt"),
    pytest.param({"res": (Advised(rows=3),)}, "3 rows of no stated width beside 0 bits", id="width"),
])
def test_a_plan_the_description_cannot_state_is_refused_circuit_malformed(edit: dict, match: str) -> None:
    with pytest.raises(Refused, match=f"circuit-malformed: .*{match}"):
        emit(plans(1, ranks={0: edit}))


def test_a_region_read_as_leaves_of_another_width_is_a_conversion_refused_by_name() -> None:
    narrow = tuple(replace(g, leaf_bits=8) if g.name == "r0/norm" else g for g in REGIONS)
    with pytest.raises(Refused, match="wiring-inexpressible: .* r0/norm's 8-bit leaves read as 16-bit ones"):
        emit(plans(1), regions=narrow)


T = D.CircuitTemplate(inputs=(8,), outputs=(8,))
SLOT = D.Slice(source="s", start=0, bits=8)


def described(*instances: D.Instance, inputs: tuple = (("s", 8),), outputs: tuple = ()) -> D.CircuitDescription:
    return D.CircuitDescription(inputs=inputs, origins={n: D.Origin.INGRESS for n, _ in inputs}, instances=instances,
                                outputs=outputs)


def at(call: int, *port: D.Slice, block: int = 0, template: str = "t") -> D.Instance:
    return D.Instance(template=template, replay_block=block, step=0, rank=0, launch=0, call=call, row=0, inputs=(port,))


@pytest.mark.parametrize(("d", "match"), [
    pytest.param(described(at(0, SLOT), inputs=(("s", 8), ("s", 8))), "a name twice", id="slot-twice"),
    pytest.param(D.CircuitDescription(inputs=(("s", 8),), origins={}, instances=(), outputs=()), "without its origin",
                 id="no-origin"),
    pytest.param(described(at(0)), "port 0: no slice", id="empty-port"),
    pytest.param(described(at(0, D.Slice(source=D.Literal(bits=2, value=4), start=0, bits=2), SLOT)),
                 "literal 4 of 2 bits", id="literal"),
    pytest.param(described(at(0, D.Slice(source=D.Output(instance=(0, 0, 0, 1, 0), port=0), start=0, bits=8)),
                           at(1, SLOT)), "no earlier instance's", id="forward"),
    pytest.param(described(at(0, D.Slice(source="t", start=0, bits=8))), "'t' is no input slot", id="undeclared"),
    pytest.param(described(at(0, D.Slice(source="s", start=4, bits=8))), "bits to 12 of a source of 8", id="range"),
    pytest.param(described(at(0, SLOT), at(0, SLOT)), "an address twice", id="path-twice"),
    pytest.param(described(at(0, SLOT), at(1, SLOT, block=2)), "replay block 2 after 0", id="block-skipped"),
    pytest.param(described(at(0, SLOT, template="u")), "no such template", id="template"),
    pytest.param(described(at(0, D.Slice(source="s", start=0, bits=4))), "4 bits, the template's 8", id="bits"),
    pytest.param(described(outputs=((D.Slice(source="s", start=0, bits=4, axes=((3, 4),)),),)), "bits to 12",
                 id="output-axis"),
])
def test_the_structural_check_refuses_each_malformed_description(d: D.CircuitDescription, match: str) -> None:
    with pytest.raises(Refused, match=f"circuit-malformed: .*{match}"):
        D.check(d, {"t": T})


def test_the_precheck_reports_each_call_and_refuses_nothing() -> None:
    p = C.prechecked(plans(2))
    assert p.calls == 16 == p.accepted + sum(p.refused.values()) and set(p.refused) <= set(C.REFUSED)
    assert set(p.messages) <= {x.template for x in emit(plans(2)).description.instances}


def test_a_step_outside_its_replay_block_is_refused() -> None:
    with pytest.raises(Refused) as e:
        C.circuit(plans(2), [Boundary(boundary=0, before_step=0)], REGIONS, HELD)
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
        C.circuit(steps, boundaries, regions, HELD)


def test_the_compilers_digest_moves_with_the_libraries_it_imports_and_refuses_a_library_it_cannot_read(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The digest covers the source of each library module the compiler imports, Core's proof-block precheck among
    them; one with no source to read is refused rather than left out."""
    d = DEFAULT.resolve(load("glm53-fp8-b300-tp8-mtp5"), (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes())
    form = Path(I.__file__).resolve()
    before, read = epoch.digest(d), Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"\n" if p == form else b""))
    assert epoch.digest(d) != before
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda m, *a: None if m == CODEC else find(m, *a))
    with pytest.raises(Refused) as e:
        epoch.digest(d)
    assert e.value.reason == "build-mismatch" and CODEC in e.value.detail


def _raises(module: str, *a: object) -> None:
    raise ImportError(module)


@pytest.mark.parametrize(("patch", "match"), [
    pytest.param(lambda m, *a: _raises(m) if m == CODEC else FIND(m, *a), "which is not installed",
                 id="not-installed"),
    pytest.param(lambda m, *a: importlib.machinery.ModuleSpec(m, None, origin="/lib/codec.so") if m == CODEC
                 else FIND(m, *a), "codec.so, which has no source", id="no-source"),
])
def test_a_library_the_compiler_imports_without_a_source_is_refused(monkeypatch: pytest.MonkeyPatch, patch,
                                                                     match: str) -> None:
    d = DEFAULT.resolve(load("glm53-fp8-b300-tp8-mtp5"), (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes())
    monkeypatch.setattr(importlib.util, "find_spec", patch)
    with pytest.raises(Refused, match=f"build-mismatch: the compiler imports {CODEC}.*{match}"):
        epoch.digest(d)


def test_a_relative_import_with_no_source_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    d = DEFAULT.resolve(load("glm53-fp8-b300-tp8-mtp5"), (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes())
    source, read = Path(epoch.__file__).resolve(), Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"\nfrom .nowhere import x\n" if p == source else b""))
    with pytest.raises(Refused, match=r"build-mismatch: .*epoch.py imports \.nowhere, which has no source"):
        epoch.digest(d)
