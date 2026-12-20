"""`compiler.circuit` on hand-built plans: two ranks, each step two GEMMs of a prompt's tokens, their outputs
normed together, and a GEMM of half the norm's output that emits the step's token. Each application's ports are read
back through the Program's own gate layout."""

from __future__ import annotations

import importlib.machinery
import json
import importlib.util
from collections.abc import Hashable
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from verity.circuits import codec
from verity.circuits.defs import REGISTRY, PrimitiveDefinition
from verity.circuits.layout import Scope, _arg_ref
from verity.circuits.program import _lower_root, is_input

from verity.circuits.ops import gemm as G
from verity.commitments.periods import interface as I
from op_circuits.registry import tp_allreduce as AR

from verity_vllm.advice import Boundary
from verity_vllm.compiler import circuit as C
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


Run = tuple[Hashable, int, int]
"""Leaves ``first`` to ``first + count`` of a source: an application's output by its path, an input node's parameter by
name, or a constant by its primitive's name."""


class Wiring:
    """An emitted Program's root, lowered as the Program lowers it but without the Program's Boolean map, which no wire
    reads: each application's ports as the runs of leaves they read, each leaf followed up through parameters and down
    through scans to the application, input node or constant that holds it."""

    def __init__(self, e: C.Emitted) -> None:
        self.root = _lower_root(e.fn)
        names = [name for name, _ in e.fn.signature()[0]]
        self.inputs = {k: names[k] for k, node in enumerate(self.root.body.nodes) if is_input(node.fn)}
        self.applied = {a.path for a in e.applications}
        self.scopes: dict[tuple, Scope] = {(): Scope(self.root, 0, None, -1, 0)}

    def scope(self, path: tuple) -> Scope:
        if path not in self.scopes:
            parent = self.scope(path[:-1])
            node, member = path[-1]
            self.scopes[path] = Scope(parent.spec.body.nodes[node].fn, 0, parent, node, member)
        return self.scopes[path]

    def source(self, path: tuple, ref: tuple[str, int, int]) -> tuple[Hashable, int]:
        space, idx, leaf = ref
        while True:
            scope = self.scope(path)
            if space == "p":
                up = _arg_ref(scope, idx, leaf)
                if up is None:  # a scan's carry: the previous iteration's returned carry
                    path = (*path[:-1], (path[-1][0], path[-1][1] - 1))
                    space, idx, leaf = self.scope(path).spec.body.ret[leaf]
                else:
                    path, (space, idx, leaf) = path[:-1], up
                continue
            node = scope.spec.body.nodes[idx]
            if not path and idx in self.inputs:
                return self.inputs[idx], leaf
            if isinstance(node.fn, PrimitiveDefinition):
                return node.fn.name, -1
            if node.form == "scan":
                c = node.out.fields[0].leaves
                q, r = divmod(leaf - c, node.out.fields[1].elem.leaves)
                m, j = (node.n - 1, leaf) if leaf < c else (q, c + r)
                path, (space, idx, leaf) = (*path, (idx, m)), node.fn.body.ret[j]
                continue
            m, j = divmod(leaf, node.fn.out_leaves) if node.form == "batch" else (0, leaf)
            assert (*path, (idx, m)) in self.applied, (path, idx, m)
            return (*path, (idx, m)), j

    def port(self, path: tuple, k: int) -> tuple[Run, ...]:
        n = self.scope(path).spec.body.params[k][1].leaves
        out: list[list[Any]] = []
        for j in range(n):
            src, i = self.source(path, ("p", k, j))
            if out and out[-1][0] == src and (i < 0 or out[-1][1] + out[-1][2] == i):
                out[-1][2] += 1
            else:
                out.append([src, i, 1])
        return tuple((src, max(i, 0), n) for src, i, n in out)


@cache
def wiring(e: C.Emitted) -> Wiring:
    return Wiring(e)


@cache
def _walked(closure: Any = epoch._closure) -> dict[str, Path]:
    return closure(Path(epoch.__file__).resolve())


def walk_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """`epoch.digest` reads the compiler's import closure as walked once for the session: for a test of the digest's
    other inputs."""
    monkeypatch.setattr(epoch, "_closure", lambda start: dict(_walked()))


def at(e: C.Emitted, step: int, rank: int, launch: int, call: int = 0, row: int = 0) -> C.Application:
    return next(a for a in e.applications if a.call == CallId(step=step, rank=rank, launch=launch, call=call)
                and a.row == row)


def port(e: C.Emitted, application: C.Application, k: int) -> tuple[Run, ...]:
    return wiring(e).port(application.path, k)


def test_each_plan_source_is_a_run_of_its_input_node_or_its_producer() -> None:
    """Tokens read a prompt's input node, Weights a region's leaves of its registered input node, an Output its
    producer's output (a column run of it), and the step's emitted tokens are the program function's outputs."""
    e = emit(plans(2))
    assert len(e.applications) == 2 * 2 * 4 and [a.replay_block for a in e.applications].count(1) == 8
    assert {p for p, _ in e.fn.signature()[0]} == {"prompt/0", *(g.name for g in REGIONS if "table" not in g.name)}
    assert set(e.registered) == {g.name for g in REGIONS if "table" not in g.name}
    assert port(e, at(e, 1, 0, 0, 1), 0) == (("prompt/0", 16, 16),)
    assert port(e, at(e, 1, 0, 0, 1), 1) == (("r0/up", 0, 4096),)
    assert port(e, at(e, 0, 1, 1), 0) == ((at(e, 0, 1, 0, 0).path, 0, 256), (at(e, 0, 1, 0, 1).path, 0, 256))
    assert port(e, at(e, 0, 1, 2), 0) == ((at(e, 0, 1, 1).path, 0, 256),)
    assert [(b.boundary, b.steps) for b in e.replay_blocks] == [(0, range(0, 1)), (1, range(1, 2))]


SQUARE = (G.Gemm, {"K": 16, "N": 16, **G.GEMM_AMPERE})
LAYERS = tuple(Region(name=f"layers.{n}.w", rank=0, parameter="w", leaf_bits=16, leaves=256) for n in range(5))


def layered(layers: int, rows: int) -> list[StepPlan]:
    """One step of ``layers`` layers, each a GEMM over ``rows`` tokens of the layer before's output and its weights."""
    launches = tuple(replace(planned("linear", SQUARE, {
        "x": (Tokens(request=0, rows=Slice(start=0, stop=rows)),) if n == 0 else (out(0, 0, n - 1),),
        "w": (Weights(region=f"layers.{n}.w", rows=None),)}, rows=range(rows)), layer=n) for n in range(layers))
    return [StepPlan(step=0, replay_block=0, launches=(launches,), emits={0: (out(0, 0, layers - 1),)})]


def test_layers_of_one_shape_are_one_scan_and_rows_one_batch() -> None:
    """The layers after the first are one scan over a step Definition, their weights one registered input node a
    layer's leaves apart, and a call's rows one batch: the Program's nodes do not grow with either, and layer 3 reads
    layer 2's output and its own weights."""
    sizes = {(n, r): C.size(emit(layered(n, r), regions=LAYERS)) for n in (3, 5) for r in (1, 4)}
    assert len({nodes for nodes, _ in sizes.values()}) == 1
    e = emit(layered(5, 4), regions=LAYERS)
    assert [(x.form, x.n) for x in e.fn.body.nodes] == [("batch", 4), ("scan", 4)] and len(e.applications) == 20
    assert e.registered == ("layers.*.w",)
    assert port(e, at(e, 0, 0, 3, row=1), 0) == ((at(e, 0, 0, 2, row=1).path, 0, 16),)
    assert port(e, at(e, 0, 0, 3, row=1), 1) == (("layers.*.w", 3 * 256, 256),)


def test_the_language_decodes_the_program_to_the_same_program() -> None:
    """The Program the adapter states is a descriptor the verifier's decoder takes back, from its canonical bytes alone."""
    program = emit(layered(3, 2), regions=LAYERS).program
    desc = json.loads(codec.canonical_json(codec.encode_program(program)))
    assert codec.program_digest(codec.decode_program(desc, REGISTRY)) == codec.program_digest(program)


def test_a_strided_column_cut_reads_every_other_run() -> None:
    e = emit(plans(1, ranks={0: {"down": out(0, 0, 1, columns=column_runs(0, 128, 256, 2))}}))
    norm = at(e, 0, 0, 1).path
    assert port(e, at(e, 0, 0, 2), 0) == ((norm, 0, 128), (norm, 256, 128))


def test_a_row_read_of_a_region_and_another_ranks_output_are_runs() -> None:
    """The norm's weights read as row 2 of a four-row table are that row's leaves; the residual read from the other
    rank's GEMM is its application's output."""
    e = emit(plans(1, ranks={r: {"w": (Weights(region=f"r{r}/table", rows=Slice(start=2, stop=3)),),
                                 "res": (out(0, 1 - r, 0, 1),)} for r in range(2)}))
    for r in range(2):
        assert port(e, at(e, 0, r, 1), 2) == ((f"r{r}/table", 2 * 256, 256),)
        assert port(e, at(e, 0, r, 1), 1) == ((at(e, 0, 1 - r, 0, 1).path, 0, 256),)


def test_a_constant_is_a_constant_node_and_advice_is_an_input_node_of_its_width() -> None:
    e = emit(plans(1, res=(Constant(words=tuple(range(256)), bits=16),)))
    assert [r[0] for r in port(e, at(e, 0, 0, 1), 1)] == [f"Const16[0x{w:04x}]" for w in range(256)]
    e = emit(plans(1, res=(Advised(rows=1),)))
    assert {port(e, at(e, 0, r, 1), 1)[0][0] for r in range(2)} == {"advice/16"}
    assert "advice/16" not in e.registered


def test_a_carried_row_is_its_last_writer_in_an_earlier_replay_block_else_the_state_before_the_epoch() -> None:
    """Rank r's step-0 GEMM wrote KV row 0 in replay block 0: step 1 reads that application's output, and step 0, which
    has no earlier writer, the prior-state input node of a request open before the epoch."""
    written = {(r, 0, "kv", 0): {0: ((0, out(0, r, 0, 1)),)} for r in range(2)}
    e = emit([StepPlan(step=s, replay_block=s, emits={}, launches=tuple(
        rank_plan(s, r, res=(Carried(cache="kv", rank=r, layer=0, request=0, rows=Slice(start=0, stop=1)),))
        for r in range(2))) for s in range(2)], replace(HELD, written=written))
    assert port(e, at(e, 1, 1, 1), 1) == ((at(e, 0, 1, 0, 1).path, 0, 256),)
    assert port(e, at(e, 0, 1, 1), 1) == (("prior/r1/kv/0", 0, 256),)
    with pytest.raises(Refused, match="prefix-unattributed: .* request 0's kv rows 0 to 1 at layer 0"):
        emit(plans(1, res=(Carried(cache="kv", rank=0, layer=0, request=0, rows=Slice(start=0, stop=1)),)),
             replace(HELD, before=frozenset()))


def test_a_per_row_call_is_an_application_a_row_each_reading_its_own_row() -> None:
    """A per-row GEMM over two tokens is two applications, each port of a token's row its own; a reader of its second
    row reads the second application; rows that do not match the applications are refused."""
    rows = {"x": (Tokens(request=0, rows=Slice(start=0, stop=2)),), "w": (Weights(region="r0/up", rows=None),)}
    step = StepPlan(step=0, replay_block=0, launches=((planned("linear", GEMM16, rows, rows=range(2)),
                                                       planned("linear", GEMM16, rows, rows=range(2))),), emits={
        0: (out(0, 0, 0, rows=Slice(start=1, stop=2)),)})
    e = emit([step])
    assert [(a.call.launch, a.row) for a in e.applications] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert port(e, at(e, 0, 0, 0, row=1), 0) == (("prompt/0", 16, 16),)
    three = {**rows, "x": (Tokens(request=0, rows=Slice(start=0, stop=3)),)}
    with pytest.raises(Refused, match=r"circuit-malformed: .* x: pieces of \[3\] rows for 2 applications"):
        emit([replace(step, launches=((planned("linear", GEMM16, three, rows=range(2)),),), emits={})])


@pytest.mark.parametrize(("edit", "match"), [
    pytest.param({"res": (Tokens(request=0, rows=Slice(start=0, stop=2)),)},
                 "circuit-malformed: .*prompt/0 read in rows of 2048 bits and of 256", id="two-widths"),
    pytest.param({"parts": (out(0, 0, 0),)}, "circuit-malformed: .*4096 bits, the port's 8192", id="port-bits"),
    pytest.param({"res": (out(0, 0, 7),)}, "circuit-malformed: .*launch=7.* no planned call", id="no-call"),
    pytest.param({"res": (Tokens(request=5, rows=Slice(start=0, stop=1)),)},
                 "circuit-malformed: .*request 5, which never arrived", id="no-prompt"),
    pytest.param({"res": (Advised(rows=3),)}, "circuit-malformed: .*3 rows of no stated width beside 0 bits",
                 id="width"),
])
def test_a_plan_the_language_cannot_state_is_refused(edit: dict, match: str) -> None:
    with pytest.raises(Refused, match=match):
        emit(plans(1, ranks={0: edit}))


def test_a_region_read_as_leaves_of_another_width_is_a_conversion_refused_by_name() -> None:
    narrow = tuple(replace(g, leaf_bits=8) if g.name == "r0/norm" else g for g in REGIONS)
    with pytest.raises(Refused, match="wiring-inexpressible: .* r0/norm's 8-bit leaves read as 16-bit ones"):
        emit(plans(1), regions=narrow)


def test_the_precheck_reports_each_call_and_refuses_nothing() -> None:
    p = C.prechecked(plans(2))
    assert p.calls == 16 == p.accepted + sum(p.refused.values()) and set(p.refused) <= set(C.REFUSED)
    assert set(p.messages) <= {a.definition for a in emit(plans(2)).applications}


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
    read, closure = Path.read_bytes, epoch._closure
    walk_once(monkeypatch)
    before = epoch.digest(d)
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"\n" if p == form else b""))
    assert epoch.digest(d) != before
    monkeypatch.setattr(epoch, "_closure", closure)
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


def test_whole_port_reads_the_selected_members_of_a_batch_in_order() -> None:
    rows = {"x": (Tokens(request=0, rows=Slice(start=0, stop=4)),), "w": (Weights(region="r0/up", rows=None),)}
    up = planned("linear", GEMM16, rows, rows=range(4))
    norm = planned("norm", NORM, {"parts": (out(0, 0, 0, rows=Slice(start=1, stop=3)),),
                                   "res": (out(0, 0, 0, rows=Slice(start=3, stop=4)),),
                                   "w": (Weights(region="r0/norm", rows=None),)})
    step = StepPlan(step=0, replay_block=0, launches=((up, norm),), emits={0: (out(0, 0, 1),)})
    e = emit([step])
    assert port(e, at(e, 0, 0, 1), 0) == tuple((at(e, 0, 0, 0, row=i).path, 0, 256) for i in (1, 2))
    assert port(e, at(e, 0, 0, 1), 1) == ((at(e, 0, 0, 0, row=3).path, 0, 256),)


@pytest.mark.parametrize("n", [4, 512])
def test_whole_port_keeps_row_boundaries_of_a_single_application(n: int) -> None:
    # One 256-leaf result. At 512 rows the boundaries cut leaves, even though
    # the full read would be aligned if treated as one contiguous slice.
    up = rank_plan(0, 0)[0]
    call = replace(up.launch.calls[0], rows=range(n), per_row=False, outputs={"o0": arg(Rows.PER_TOKEN)})
    up = replace(up, launch=replace(up.launch, calls=(call,)), sources=up.sources[:1])
    span = out(0, 0, 0, rows=Slice(start=1, stop=3))
    down = planned("linear", GEMM8, {"x": (span, span) if n == 4 else (out(0, 0, 0),),
                                    "w": (Weights(region="r0/down", rows=None),)})
    step = StepPlan(step=0, replay_block=0, launches=((up, down),), emits={0: (out(0, 0, 1),)})
    if n == 512:
        with pytest.raises(Refused, match="wiring-inexpressible"):
            emit([step])
    else:
        e = emit([step])
        assert port(e, at(e, 0, 0, 1), 0) == ((at(e, 0, 0, 0).path, 64, 128),) * 2
