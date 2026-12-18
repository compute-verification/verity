"""Alignment on the four recorded single-layer MoE recordings, against the plan's own MoE program and the real kernels,
built from what each recording's header states of its serving and the model's config.json alone. The claim:
alignment is total on each recording, every call's Definition and statics are the old fold's, and its port views hold
the same elements, in the same order, as the old fold's operand views. The recordings hold no tensor values, so no call
is evaluated here. The fixture is made by ``fixtures/make_recordings.py``."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

from verity.circuits.defs import bind
from verity_vllm.advice import Span
from verity_vllm.compiler.circuit import Instance
from verity_vllm.compiler.plan import Advised, CallId, Constant, Dispatch, Op, Pass, Planned, Rank, StepPlan
from verity_vllm.compiler.programs import BLOCKS, PROGRAMS
from verity_vllm.configuration import CARDS, Build, Configuration, Mode, card, load
from verity_vllm.errors import Refused
from verity_vllm.kernels.dispatch import CHOICES
from verity_vllm.kernels.kernel import Entry, Signature, Wired
from verity_vllm.model.describe import Model, describe
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.replay.align import ITEMSIZE, Alignment, Observed, Storage, align
from verity_vllm.replay.values import instance_values

FIXTURES = Path(__file__).with_name("fixtures")
RECORDINGS = json.loads((FIXTURES / "recordings.json").read_text())
GLM, Q235_0, Q235_7, Q30 = RECORDINGS
CONFIGS = {"zai-org/GLM-5.3": "GLM53", "Qwen/Qwen3-235B-A22B": "QWEN3_235B_A22B", "Qwen/Qwen3-30B-A3B": "QWEN3_30B_A3B"}
PINNED = load("glm53-fp8-b300-tp8-mtp5")
UNSTATED = {GLM: ({"VLLM_USE_DEEP_GEMM": "1", "VLLM_USE_DEEP_GEMM_E8M0": "1", "VLLM_USE_FUSED_MOE_GROUPED_TOPK": "1"},
                  {"deep_gemm": "recorded"})}
"""What GLM-5.3's header leaves unstated and its launches show: DeepGEMM's UE8M0 scales in use (the shared experts'
`use_deep_gemm_e8m0`, the routed experts' `scale_ue8m0`) and the fused grouped top-k."""
BEFORE = Constant(words=(), bits=0)
"""The layer's input, written before the recording began."""
LL_BF16 = "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm"


class _NoSlots:
    """The recordings' launches have no paged port, so alignment reads no slots."""

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        raise AssertionError(f"alignment read {argument} of launch {launch}")


NO_SLOTS = _NoSlots()


def storage(v: Sequence) -> Storage:
    return Storage(allocation=v[0], offset=v[1], shape=tuple(v[2]), strides=tuple(v[3]), dtype=v[4])


def observed(op: Mapping) -> Observed:
    return Observed(symbol=op["symbol"], entry=Entry(op["entry"]), constants=op["constants"], warps=op["warps"],
                    grid=tuple(op["grid"]), arguments={k: storage(v) for k, v in op["arguments"].items()})


def configuration(name: str) -> Configuration:
    """The serving ``name``'s header states, as a configuration: its card, mode, ranks, environment and engine."""
    h = RECORDINGS[name]["header"]
    assert PINNED.build.vllm.startswith(h["vllm"]) and h["quantization"] is None and h["enforce_eager"]
    sku = next(p.stem for p in sorted(CARDS.glob("*.toml")) if f'"{h["gpu"]}"' in p.read_text())
    environment, libraries = UNSTATED.get(name, ({}, {}))
    data = (FIXTURES / "configs" / f"{CONFIGS[h['model']]}.config.json").read_bytes()
    mode = Mode.BATCH_INVARIANT if h["environment"]["VLLM_BATCH_INVARIANT"] == "1" else Mode.DEFAULT
    return dataclasses.replace(
        PINNED, name=name, card=card(sku, CARDS), mode=mode, world=h["world"], kv_cache_dtype="bf16", drafting=None,
        capture_sizes=(), engine=h["engine"], environment={**h["environment"], **environment}, evidence=(),
        build=Build(vllm=PINNED.build.vllm, libraries={**PINNED.build.libraries, **libraries},
                    extensions=PINNED.build.extensions),
        checkpoint=dataclasses.replace(PINNED.checkpoint, repo=h["model"],
                                       config_sha512=hashlib.sha512(data).hexdigest()))


def at(c: Configuration, layer: int | None, tokens: int) -> Pass:
    return Pass(programs=PROGRAMS, blocks=BLOCKS, configuration=c, layer=layer, draft_pass=0, launch_tokens=tokens, verifies=False,
                sampling="greedy")


def rows_of(c: Configuration, data: bytes) -> Dispatch:
    """The card's rows, unresolved against a whole model: the recordings serve one layer's MoE block."""
    models = tuple(describe(data, c.checkpoint, c.world, r, ARCHITECTURES, {k: b.describe for k, b in BLOCKS.items()}) for r in range(c.world))
    return Dispatch(configuration=c, models=models, programs=PROGRAMS, drafter=None, blocks=BLOCKS,
                    kernels={x.ops: x.kernel for x in CHOICES if (x.architecture, x.mode) == (c.card.arch, c.mode)})


def ffn(model: Model, c: Configuration, index: int, tokens: int) -> list[Op]:
    return BLOCKS[model.layers[index].ffn.kind].program(model, at(c, index, tokens))


def plan(name: str, step: int) -> tuple[StepPlan, int]:
    """Rank ``name``'s plan of the recorded layer's MoE block at the step's rows, and for the 235B recordings the
    logits at the last row with their gather."""
    c = configuration(name)
    rank = int(re.search(r"rank(\d+)$", name)[1]) if "rank" in name else 0
    index = int(re.search(r"_l(\d+)", name)[1])
    data = (FIXTURES / "configs" / f"{CONFIGS[RECORDINGS[name]['header']['model']]}.config.json").read_bytes()
    dispatch = rows_of(c, data)
    model = dispatch.models[rank]
    rows = next(o["arguments"]["output"][2][0] for o in RECORDINGS[name]["steps"][str(step)]["observed"]
                if o["symbol"] == "_moe_C.moe_sum.default")
    p = Rank(dispatch, step, rank, {})
    p.run(ffn(model, c, index, rows), {"x": [BEFORE] * rows}, [(0, i) for i in range(rows)],
          (Span(request=0, start=0, length=rows),))
    if "235b" in name:
        p.run(PROGRAMS["head"](model, at(c, None, 1))[:2], {"x": [BEFORE]}, [(0, rows - 1)],
              (Span(request=0, start=rows - 1, length=1),))
    return StepPlan(step=step, replay_block=0, emits={},
                    launches=tuple(tuple(p.planned) if r == rank else () for r in range(c.world))), rank


def gate_entry(name: str, step: int) -> Observed:
    """The Python entry the observer must record where GLM-5.3's gate takes the CUTLASS DSL tier, which the recorder
    did not hook: its output is the allocation the gate's module makes, its input the layer's hidden states."""
    ops = RECORDINGS[name]["steps"][str(step)]["observed"]
    made = next(o for o in ops if o["module"].endswith(".mlp.gate") and o["symbol"] == "aten.empty.memory_format")
    hidden = next(o for o in ops if o["symbol"] == "vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default")
    weight = [r for r in RECORDINGS[name]["fold"][str(step)] if r["id"].startswith("LlBf16")][0]["inputs"][1]["view"]
    return Observed(symbol=LL_BF16, entry=Entry.PYTHON, constants={}, warps=None, grid=(),
                    arguments={"hidden_states": storage(hidden["arguments"]["input"]), "router_weight": storage(weight),
                               "return": storage(made["arguments"]["return"])})


def seen(name: str, step: int, entry: bool = True) -> list[Observed]:
    out = []
    for o in RECORDINGS[name]["steps"][str(step)]["observed"]:
        unhooked = o["module"].endswith(".mlp.gate") and o["symbol"] == "aten.empty.memory_format"
        out.append(gate_entry(name, step) if entry and unhooked and o["arguments"]["return"][2][0] <= 16 and
                   name == GLM else observed(o))
    return out


def segments(storages: Iterable[Storage]) -> tuple[tuple[int, ...], str, np.ndarray]:
    """The allocations, dtype and byte ranges of ``storages`` concatenated, in the order their elements are read,
    consecutive ranges merged."""
    allocs, dtypes, parts = set(), set(), []
    for s in storages:
        size = ITEMSIZE[s.dtype]
        dims = [(n, t * size) for n, t in zip(s.shape, s.strides, strict=True) if n != 1] + [(size, 1)]
        while len(dims) > 1 and dims[-2][1] == dims[-1][0] * dims[-1][1]:
            (n, _), (m, u) = dims[-2], dims[-1]
            dims[-2:] = [(n * m, u)]
        starts = np.array([s.offset * size], dtype=np.int64)
        for n, t in dims[:-1]:
            starts = (starts[:, None] + np.arange(n, dtype=np.int64)[None, :] * t).ravel()
        parts.append(np.stack([starts, starts + dims[-1][0]], axis=1))
        allocs.add(s.allocation)
        dtypes.add(s.dtype)
    runs = np.concatenate(parts)
    keep = np.concatenate([[True], runs[1:, 0] != runs[:-1, 1]])
    ends = np.concatenate([keep[1:], [True]])
    return tuple(sorted(allocs)), "/".join(sorted(dtypes)), np.stack([runs[keep, 0], runs[ends, 1]], axis=1)


def recorded(operand: Mapping, once: bool = False) -> tuple[tuple[int, ...], str, np.ndarray]:
    """The old fold's operand: a view, or the rows of a view it gathers, each once where ``once`` (a wired port names
    its writer's value, not the rows its launch repeats)."""
    v = storage(operand["view"])
    if "rows" not in operand:
        return segments([v])
    rows = [i for r in operand["rows"] for i in (r if isinstance(r, list) else [r])]
    rows = list(dict.fromkeys(rows)) if once else rows
    return segments(Storage(allocation=v.allocation, offset=v.offset + i * v.strides[0], shape=v.shape[1:],
                            strides=v.strides[1:], dtype=v.dtype) for i in rows)


def same(a, b) -> bool:
    return a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])


CASES = [(n, s) for n in RECORDINGS for s in (0, 1)]


@pytest.mark.parametrize(("name", "step"), CASES)
def test_alignment_is_total_and_its_calls_are_the_folds(name: str, step: int) -> None:
    p, rank = plan(name, step)
    alignment = align(p, rank, seen(name, step), NO_SLOTS)
    launches = p.launches[rank]
    assert len(alignment.observed) == len(launches)
    fold = RECORDINGS[name]["fold"][str(step)]
    calls = [(k, c, call) for k, x in enumerate(launches) for c, call in enumerate(x.launch.calls)]
    assert len(calls) == len(fold)
    for (k, c, call), theirs in zip(calls, fold, strict=True):
        assert bind(call.definition, **call.statics).id == theirs["id"]
        ports = alignment.ports[CallId(step=step, rank=rank, launch=k, call=c)]
        assert len(call.inputs) == len(theirs["inputs"])
        for port, r in zip(call.inputs, theirs["inputs"], strict=True):
            if "view" in r:
                want = recorded(r, once=isinstance(call.inputs[port], Wired))
                assert same(segments(ports[port]), want), (theirs["id"], port)
        outputs = [r for r in theirs["outputs"] if r is not None]
        assert [same(segments(ports[q]), recorded(r)) for q, r in zip(call.outputs, outputs, strict=True)] == \
            [True] * len(outputs) == [True] * len(call.outputs)


def test_the_gate_the_recorder_did_not_hook_diverges() -> None:
    """GLM-5.3's one-token gate leaves no dispatcher op: without the Python entry the observer must record, the plan's
    first launch is not made where it names it."""
    p, rank = plan(GLM, 1)
    with pytest.raises(Refused) as e:
        align(p, rank, seen(GLM, 1, entry=False), NO_SLOTS)
    assert e.value.reason == "launch-diverged" and e.value.detail.startswith("step 1 rank 0 launch 0:")


def changed(p: StepPlan, rank: int, k: int, planned: Planned) -> StepPlan:
    launches = list(p.launches[rank])
    launches[k] = planned
    return dataclasses.replace(p, launches=tuple(tuple(launches) if r == rank else x for r, x in enumerate(p.launches)))


def test_a_changed_constant_diverges() -> None:
    p, rank = plan(Q30, 0)
    first = p.launches[rank][0]
    sig: Signature = first.launch.signature
    wrong = dataclasses.replace(first, launch=dataclasses.replace(
        first.launch, signature=dataclasses.replace(sig, constants={**sig.constants, "BLOCK_SIZE_K": 32})))
    with pytest.raises(Refused, match="step 0 rank 0 launch 0: constants"):
        align(changed(p, rank, 0, wrong), rank, seen(Q30, 0), NO_SLOTS)


def test_a_source_another_call_wrote_diverges() -> None:
    """The all-reduce, planned to read the router's weights instead of the experts' sum, is refused: the storage it
    reads holds the sum."""
    p, rank = plan(Q30, 0)
    launches = p.launches[rank]
    k = next(i for i, x in enumerate(launches) if x.operation == "all_reduce")
    wrong = dataclasses.replace(launches[k], sources=({"parts": tuple(
        dataclasses.replace(x, call=dataclasses.replace(x.call, launch=1), port="weights")
        for x in launches[k].sources[0]["parts"])},))
    with pytest.raises(Refused, match=f"launch {k}: call 0 port parts"):
        align(changed(p, rank, k, wrong), rank, seen(Q30, 0), NO_SLOTS)


def test_a_stale_read_is_held_to_nothing() -> None:
    """A port the plan reads as advice (`Arg.stale`) aligns wherever its argument lies, unlike the read above."""
    p, rank = plan(Q30, 0)
    launches = p.launches[rank]
    k = next(i for i, x in enumerate(launches) if x.operation == "all_reduce")
    stale = dataclasses.replace(launches[k], sources=({"parts": (Advised(rows=1),)},))
    align(changed(p, rank, k, stale), rank, seen(Q30, 0), NO_SLOTS)


def test_a_launch_left_over_diverges() -> None:
    p, rank = plan(Q30, 1)
    short = dataclasses.replace(p, launches=tuple(x[:-1] if r == rank else x for r, x in enumerate(p.launches)))
    with pytest.raises(Refused, match="vllm.all_reduce.default is a launch the plan does not name"):
        align(short, rank, seen(Q30, 1), NO_SLOTS)


def test_a_shared_stream_left_on_is_refused() -> None:
    c = configuration(GLM)
    c = dataclasses.replace(c, environment={k: v for k, v in c.environment.items()
                                            if k != "VLLM_DISABLE_SHARED_EXPERTS_STREAM"})
    with pytest.raises(Refused, match="VLLM_DISABLE_SHARED_EXPERTS_STREAM unset"):
        plan_with(GLM, c)


@pytest.mark.parametrize(("engine", "environment", "match"), [
    ({}, {}, "moe_backend is None"),
    ({"moe_backend": "triton"}, {"VLLM_USE_DEEP_GEMM_E8M0": None}, "each must be stated 0 or 1"),
    ({"moe_backend": "triton"}, {"VLLM_USE_FUSED_MOE_GROUPED_TOPK": None}, "VLLM_USE_FUSED_MOE_GROUPED_TOPK is None"),
    ({"moe_backend": "triton"}, {"VLLM_TUNED_CONFIG_FOLDER": "/tables"}, "VLLM_TUNED_CONFIG_FOLDER is set"),
    ({"moe_backend": "triton"}, {"VLLM_USE_DEEP_GEMM": "0"}, "fused activation quantization is not lifted"),
])
def test_what_the_triton_experts_cannot_decide_is_refused(engine: dict, environment: dict, match: str) -> None:
    c = configuration(GLM)
    env = {k: v for k, v in {**c.environment, **environment}.items() if v is not None}
    with pytest.raises(Refused, match=match):
        plan_with(GLM, dataclasses.replace(c, engine=engine, environment=env))


def plan_with(name: str, c: Configuration) -> None:
    data = (FIXTURES / "configs" / f"{CONFIGS[RECORDINGS[name]['header']['model']]}.config.json").read_bytes()
    dispatch = rows_of(c, data)
    model = dispatch.models[0]
    Rank(dispatch, 0, 0, {}).run(ffn(model, c, 3, 4), {"x": [BEFORE] * 4},
                                                      [(0, i) for i in range(4)], (Span(request=0, start=0, length=4),))


class Memory:
    """A reader that hands back each moment's argument as zero words in its observed shape, and keeps what it was
    asked."""

    def __init__(self, seen: Sequence[Observed], alignment: Alignment) -> None:
        self.seen, self.alignment, self.asked = seen, alignment, []

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        self.asked.append((launch, argument, end))
        s = self.seen[self.alignment.observed[launch]].arguments[argument]
        return np.zeros(s.shape, dtype={1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[ITEMSIZE[s.dtype]])


def test_values_follow_the_definition_and_leave_out_registered_inputs() -> None:
    """The experts' down GEMM: its inputs in port order without the registered weights, each wired input at its
    writer's end; its output at its launch's end."""
    p, rank = plan(Q30, 0)
    observed_ = seen(Q30, 0)
    alignment = align(p, rank, observed_, NO_SLOTS)
    launches = p.launches[rank]
    k = max(i for i, x in enumerate(launches) if x.launch.signature.symbol.endswith("fused_moe_kernel"))
    memory = Memory(observed_, alignment)
    inputs, outputs = instance_values(Instance(template="t", unit=0, replay_block=0, step=0, rank=0, launch=k, call=0),
                                      p, alignment, memory)
    assert list(inputs) == ["x", "e", "g"] and list(outputs) == ["out"]
    assert inputs["x"].dtype == np.uint16 and inputs["e"].dtype == np.uint32 and len(inputs["e"]) == 2048
    assert memory.asked == [(k - 1, "result", True), (1, "topk_indices", True), (1, "topk_weights", True),
                            (k, "c_ptr", True)]
    with pytest.raises(Refused, match="unsupplied"):
        instance_values(Instance(template="t", unit=0, replay_block=0, step=1, rank=0, launch=k, call=0), p,
                        alignment, memory)
