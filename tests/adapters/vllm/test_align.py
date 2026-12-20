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
from verity_vllm.compiler.circuit import Application
from verity_vllm.compiler.plan import (Advised, CallId, Constant, Dispatch, Op, Output, Pass, Planned, RankPlanner, Slice,
                                        StepPlan)
from verity_vllm.compiler.programs import BLOCKS, PROGRAMS
from verity_vllm.configuration import CARDS, Build, Checkpoint, Configuration, Hub, Mode, card, load
from verity_vllm.errors import Refused
from verity_vllm.kernels.dispatch import CHOICES
from verity_vllm.kernels.kernel import Argument, Call, Entry, Operand, Paged, Rows, Signature, ViewRule, Window, Wired
from verity_vllm.model.describe import Model, describe
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.replay.align import ITEMSIZE, Alignment, Observed, Storage, align, pages
from verity_vllm.replay.values import application_values, emitted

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
        capture_sizes=(), engine=h["engine"], environment={**h["environment"], **environment},
        build=Build(vllm=PINNED.build.vllm, libraries={**PINNED.build.libraries, **libraries},
                    extensions=PINNED.build.extensions),
        checkpoint=Checkpoint(config_sha512=hashlib.sha512(data).hexdigest(), source=Hub(repo=h["model"], revision="0" * 40)))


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
    logits at the last row with their gather (the recording begins after the row's index)."""
    c = configuration(name)
    rank = int(re.search(r"rank(\d+)$", name)[1]) if "rank" in name else 0
    index = int(re.search(r"_l(\d+)", name)[1])
    data = (FIXTURES / "configs" / f"{CONFIGS[RECORDINGS[name]['header']['model']]}.config.json").read_bytes()
    dispatch = rows_of(c, data)
    model = dispatch.models[rank]
    rows = next(o["arguments"]["output"][2][0] for o in RECORDINGS[name]["steps"][str(step)]["observed"]
                if o["symbol"] == "_moe_C.moe_sum.default")
    p = RankPlanner(dispatch, step, rank, {})
    p.run(ffn(model, c, index, rows), {"x": [BEFORE] * rows}, [(0, i) for i in range(rows)],
          (Span(request=0, start=0, length=rows),))
    if "235b" in name:
        head = [op for op in PROGRAMS["head"](model, at(c, None, 1)) if op.operation in ("logits", "all_gather")]
        p.run(head, {"x": [BEFORE]}, [(0, rows - 1)],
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
    return Observed(symbol=LL_BF16, entry=Entry.PYTHON, constants={"output_dtype": "float32"}, warps=None, grid=(),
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


def joined(a, b) -> tuple[tuple[int, ...], str, np.ndarray]:
    """Two ports' segments as one, their runs in address order."""
    runs = np.concatenate([a[2], b[2]])
    runs = runs[np.argsort(runs[:, 0], kind="stable")]
    keep = np.concatenate([[True], runs[1:, 0] != runs[:-1, 1]])
    ends = np.concatenate([keep[1:], [True]])
    return a[0], a[1], np.stack([runs[keep, 0], runs[ends, 1]], axis=1)


CASES = [(n, s) for n in RECORDINGS for s in (0, 1)]
FOLDED = {"CublasSplitKGemmF32Out_v1": "Matmul_v1", "LlBf16DotprodGemm_v1": "Matmul_v1", "Gemm_v2": "Matmul_v1",
          "DeepGemmFp8Linear_v1": "ScaledLinear_v1", "FlashInferFp8Linear_v1": "ScaledLinear_v1",
          "Fp8GroupQuantUe8m0_v1": "Quantize_v1", "SiluMul_v2": "GatedActivation_v1",
          "MoeRouterSigmoidBias_v1": "ExpertRouter_v1", "MoeRouterTopKOrderedNorm_v1": "ExpertRouter_v1",
          "MoeExpertFp8Gemm_v1": "ExpertMatmul_v1", "MoeExpertFp8GemmW_v1": "ExpertMatmul_v1",
          "MoeExpertGemm_v2": "ExpertMatmul_v1", "MoeExpertGemmW_v2": "ExpertMatmul_v1", "MoeSum_v1": "ExpertCombine_v1",
          "ResidualAdd_v1": "Pointwise_v1", "AllReduce_v2": "AllReduce_v1", "AllReduce2_v1": "AllReduce_v1",
          "AllGather_v1": "AllGather_v1"}
"""The old fold's Definition families and the library's that this plan calls in their place."""


@pytest.mark.parametrize(("name", "step"), CASES)
def test_alignment_is_total_and_its_calls_are_the_folds(name: str, step: int) -> None:
    """Each call is the old fold's at its place, one binding for each of its bindings, and reads its operands; the gated
    activation reads the old fold's one operand as its two halves."""
    p, rank = plan(name, step)
    alignment = align(p, rank, seen(name, step), NO_SLOTS)
    launches = p.launches[rank]
    assert len(alignment.observed) == len(launches)
    fold = RECORDINGS[name]["fold"][str(step)]
    calls = [(k, c, call) for k, x in enumerate(launches) for c, call in enumerate(x.launch.calls)]
    assert len(calls) == len(fold)
    ours = [bind(call.definition, **call.statics).id for _, _, call in calls]
    pairs = set(zip((t["id"] for t in fold), ours, strict=True))
    assert len(pairs) == len({o for o, _ in pairs}) == len({n for _, n in pairs})
    for (k, c, call), theirs in zip(calls, fold, strict=True):
        assert call.definition.id == FOLDED[theirs["id"].split("{")[0]]
        ports = alignment.ports[CallId(step=step, rank=rank, launch=k, call=c)]
        if list(call.inputs) == ["gate", "up"]:
            (r,) = theirs["inputs"]
            assert same(joined(segments(ports["gate"]), segments(ports["up"])), recorded(r)), theirs["id"]
            continue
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
    wrong = dataclasses.replace(launches[k], sources=({"x": tuple(
        dataclasses.replace(x, call=dataclasses.replace(x.call, launch=1), port="weights")
        for x in launches[k].sources[0]["x"])},))
    with pytest.raises(Refused, match=f"launch {k}: call 0 port x"):
        align(changed(p, rank, k, wrong), rank, seen(Q30, 0), NO_SLOTS)


def test_a_stale_read_is_held_to_nothing() -> None:
    """A port the plan reads as advice (`Argument.stale`) aligns wherever its argument lies, unlike the read above."""
    p, rank = plan(Q30, 0)
    launches = p.launches[rank]
    k = next(i for i, x in enumerate(launches) if x.operation == "all_reduce")
    stale = dataclasses.replace(launches[k], sources=({"x": (Advised(rows=1),)},))
    align(changed(p, rank, k, stale), rank, seen(Q30, 0), NO_SLOTS)


def outside(symbol: str, written: Storage, marked: bool = True) -> Observed:
    return Observed(symbol=symbol, entry=Entry.DISPATCHER, constants={}, warps=None, grid=(),
                    arguments={"self": written, "return": written}, outside=marked)


def test_a_launch_outside_the_passes_is_excluded_and_what_it_writes_is_no_calls() -> None:
    """A launch the observer marks outside every pass aligns to no planned launch; a planned read of what it wrote is
    refused, and an unnamed launch inside a pass diverges."""
    p, rank = plan(Q30, 0)
    ops = seen(Q30, 0)
    weight = ops[0].arguments["self"]
    align(p, rank, [outside("aten.mul.Tensor", dataclasses.replace(weight, allocation=-1)), *ops], NO_SLOTS)
    with pytest.raises(Refused, match="launch 0: call 0 port weight: reads registered weights a launch of this step wrote"):
        align(p, rank, [outside("aten.mul.Tensor", weight), *ops], NO_SLOTS)
    with pytest.raises(Refused, match="launch 0: symbol 'aten.mul.Tensor' where the plan names"):
        align(p, rank, [outside("aten.mul.Tensor", weight, marked=False), *ops], NO_SLOTS)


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
    ({"moe_backend": "triton"}, {"VLLM_USE_DEEP_GEMM": "0"}, "fused activation quantization has no circuit"),
    ({"moe_backend": "triton"}, {"VLLM_MOE_ROUTING_SIMULATION_STRATEGY": "uniform_random"}, "replaces the routing"),
])
def test_what_the_triton_experts_cannot_decide_is_refused(engine: dict, environment: dict, match: str) -> None:
    c = configuration(GLM)
    env = {k: v for k, v in {**c.environment, **environment}.items() if v is not None}
    with pytest.raises(Refused, match=match):
        plan_with(GLM, dataclasses.replace(c, engine=engine, environment=env))


def test_a_card_with_no_tuned_experts_table_is_refused() -> None:
    c = configuration(GLM)
    with pytest.raises(Refused, match="no tuned fused_moe table of block-FP8 .* at E=256, N=256 on h200-sxm-141gb"):
        plan_with(GLM, dataclasses.replace(c, engine={"moe_backend": "triton"},
                                           card=dataclasses.replace(c.card, drivers=("another device",))))


def test_what_topk_softmax_does_not_compute_is_refused() -> None:
    c = configuration(Q30)
    data = json.loads((FIXTURES / "configs" / "QWEN3_30B_A3B.config.json").read_bytes())
    with pytest.raises(Refused, match="topk_softmax over 96 experts takes another kernel"):
        plan_with(Q30, c, json.dumps(data | {"num_experts": 96}).encode())
    with pytest.raises(Refused, match="topk_softmax routes the 4 padding rows by its is_padding mask"):
        plan_with(Q30, c, launch=8)


def test_trtllms_moe_refuses_a_router_other_than_deepseeks() -> None:
    """OLMoE's softmax router, as a block-FP8 checkpoint on B300, where the routed experts are TRT-LLM's."""
    data = json.loads((FIXTURES / "configs" / "OLMOE.config.json").read_bytes())
    data["quantization_config"] = {
        "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": [f"model.layers.{i}.mlp.gate" for i in range(data["num_hidden_layers"])]}
    with pytest.raises(Refused, match="TRT-LLM's MoE routes as DeepSeek-V3 does, not by softmax"):
        plan_with(GLM, dataclasses.replace(PINNED, world=1, capture_sizes=(), drafting=None), json.dumps(data).encode())


def plan_with(name: str, c: Configuration, data: bytes | None = None, launch: int = 4) -> None:
    """Rank 0's plan of layer 3's FFN at four tokens launched as ``launch`` rows, of ``data`` or ``name``'s
    config.json."""
    if data is None:
        data = (FIXTURES / "configs" / f"{CONFIGS[RECORDINGS[name]['header']['model']]}.config.json").read_bytes()
    c = dataclasses.replace(c, checkpoint=dataclasses.replace(c.checkpoint,
                                                              config_sha512=hashlib.sha512(data).hexdigest()))
    dispatch = rows_of(c, data)
    model = dispatch.models[0]
    RankPlanner(dispatch, 0, 0, {}).run(ffn(model, c, 3, launch), {"x": [BEFORE] * launch},
                                 [(0, i) for i in range(launch)], (Span(request=0, start=0, length=4),))


class Memory:
    """A reader that hands back each moment's argument as zero words in its observed shape, and keeps what it was
    asked."""

    def __init__(self, seen: Sequence[Observed], alignment: Alignment) -> None:
        self.seen, self.alignment, self.asked = seen, alignment, []

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        self.asked.append((launch, argument, end))
        s = self.seen[self.alignment.observed[launch]].arguments[argument]
        return np.zeros(s.shape, dtype={1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[ITEMSIZE[s.dtype]])



def applied(step: int, launch: int) -> Application:
    return Application((), call=CallId(step=step, rank=0, launch=launch, call=0), row=0, replay_block=0, definition="t")

def test_values_follow_the_definition_and_leave_out_registered_inputs() -> None:
    """The experts' down GEMM: its inputs in port order without the registered weights, each wired input at its
    writer's end; its output at its launch's end."""
    p, rank = plan(Q30, 0)
    observed_ = seen(Q30, 0)
    alignment = align(p, rank, observed_, NO_SLOTS)
    launches = p.launches[rank]
    k = max(i for i, x in enumerate(launches) if x.launch.signature.symbol.endswith("fused_moe_kernel"))
    memory = Memory(observed_, alignment)
    inputs, outputs = application_values(applied(0, k), p, alignment, memory, {})
    assert list(inputs) == ["x", "expert", "routed_weight"] and list(outputs) == ["out"]
    assert inputs["x"].dtype == np.uint16 and inputs["expert"].dtype == np.uint32 and len(inputs["expert"]) == 2048
    assert memory.asked == [(k - 1, "result", True), (1, "topk_indices", True), (1, "topk_weights", True),
                            (k, "c_ptr", True)]
    with pytest.raises(Refused, match="values-unavailable"):
        application_values(applied(1, k), p, alignment, memory, {})
    whole = R(p, emits={0: (Output(call=CallId(step=0, rank=0, launch=k, call=0), port="out", rows=None,
                                   columns=None),)})
    with pytest.raises(Refused, match="values-unavailable: step 0: request 0's token is [0-9]+ words"):
        emitted(whole, 0, memory)



def fill(s: Storage) -> Observed:
    return Observed(symbol="aten.zero_.default", entry=Entry.DISPATCHER, constants={}, warps=None, grid=(),
                    arguments={"self": s})


def copy(src: Storage, dst: Storage) -> Observed:
    return Observed(symbol="aten.copy_.default", entry=Entry.DISPATCHER, constants={}, warps=None, grid=(),
                    arguments={"src": src, "self": dst})


Q30_SEEN = seen(Q30, 0)
MATMUL, TOPK, W13, ALL_REDUCE = 2, 7, 34, 39
"""Q30's step 0 by index in what was observed: the gate's GEMM (launch 0), the router reading its output (launch 1),
the experts' first GEMM reading registered weights (launch 3) and the all-reduce (launch 7)."""
A_PTR, B_PTR = Q30_SEEN[MATMUL].arguments["a_ptr"], Q30_SEEN[MATMUL].arguments["b_ptr"]
LOGITS, WEIGHTS = Q30_SEEN[TOPK].arguments["gating_output"], Q30_SEEN[W13].arguments["b_ptr"]


def argument(i: int, name: str, s: Storage | None, ops: Sequence[Observed] = Q30_SEEN) -> list[Observed]:
    out = list(ops)
    args = {k: v for k, v in out[i].arguments.items() if k != name}
    out[i] = dataclasses.replace(out[i], arguments=args if s is None else {**args, name: s})
    return out


def before(i: int, op: Observed) -> list[Observed]:
    return [*Q30_SEEN[:i], op, *Q30_SEEN[i:]]


R = dataclasses.replace


@pytest.mark.parametrize(("ops", "match"), [
    pytest.param(argument(MATMUL, "c_ptr", None), "launch 0: call 0 port out: .* has no tensor argument 'c_ptr'",
                 id="argument-missing"),
    pytest.param(argument(MATMUL, "a_ptr", R(A_PTR, shape=(128, 2048))), r"rows range\(0, 256\) outside a_ptr",
                 id="rows-outside"),
    pytest.param(argument(MATMUL, "a_ptr", R(A_PTR, strides=(4096, 2))), "a_ptr is not row_major", id="layout"),
    pytest.param(argument(MATMUL, "b_ptr", R(B_PTR, shape=(2048, 64))), "window .* outside", id="window-outside"),
    pytest.param(argument(TOPK, "gating_output", R(LOGITS, dtype="complex32")), "dtype complex32", id="dtype"),
    pytest.param(argument(TOPK, "gating_output", R(LOGITS, allocation=-1)), "holds nothing a planned call or a copy",
                 id="unwritten"),
    pytest.param(before(TOPK, fill(LOGITS)), "reads what aten.zero_.default wrote, where the plan names out of",
                 id="overwritten"),
    pytest.param(before(TOPK, fill(R(LOGITS, shape=(1, 64)))), "partly overwritten by aten.zero_.default",
                 id="partly-overwritten"),
    pytest.param(before(TOPK, copy(R(LOGITS, allocation=-1, shape=(256, 256), strides=(256, 1)),
                                   R(LOGITS, shape=(256, 256), strides=(256, 1)))),
                 r"reads part of a copy \(aten.copy_.default\) other than a box of it", id="part-of-a-copy"),
    pytest.param(before(TOPK, copy(R(LOGITS, allocation=-1, shape=(512, 128)), R(LOGITS, shape=(512, 128)))),
                 "holds nothing a planned call or a copy wrote", id="rows-of-a-copy-of-nothing"),
    pytest.param(before(TOPK, copy(R(LOGITS, strides=(1, 256)), LOGITS)), "reads .*, where out of .* is",
                 id="copied-out-of-order"),
    pytest.param(before(W13, fill(WEIGHTS)), "launch 3: call 0 port weight: reads registered weights a launch of this step "
                 "wrote", id="weights-written"),
])
def test_a_read_not_where_its_source_was_written_diverges(ops: list[Observed], match: str) -> None:
    p, rank = plan(Q30, 0)
    with pytest.raises(Refused, match=match) as e:
        align(p, rank, ops, NO_SLOTS)
    assert e.value.reason == "launch-diverged"


def call_changed(p: StepPlan, rank: int, k: int, port: str, place=None, sources=None) -> StepPlan:
    planned = p.launches[rank][k]
    call = planned.launch.calls[0]
    if place is not None:
        call = R(call, inputs={**call.inputs, port: place})
    if sources is not None:
        planned = R(planned, sources=({**planned.sources[0], port: sources},))
    return changed(p, rank, k, R(planned, launch=R(planned.launch, calls=(call,))))


def piece(p: StepPlan, rank: int, k: int, port: str, i: int = 0) -> Output:
    return p.launches[rank][k].sources[0][port][i]


def changed_plans() -> list:
    p, rank = plan(Q30, 0)
    x = p.launches[rank][0].launch.calls[0].inputs["x"]
    logits, parts = piece(p, rank, 1, "logits"), p.launches[rank][7].sources[0]["x"]
    gate = p.launches[rank][1].launch.calls[0].inputs["logits"]
    across = tuple(Window(start=a, size=n, order=(0, 1), repeat=1) for a, n in (((0, 0), (1, 64)), ((1, 0), (255, 128)),
                                                                                ((0, 64), (1, 64))))
    w2 = Output(call=R(logits.call, launch=5), port="out", rows=None, columns=None)
    return [
        pytest.param(call_changed(p, rank, 0, "x", place=R(x, view=ViewRule.UNLOCATED)), Q30_SEEN,
                     "a KV cache whose slots the launch does not locate", id="unlocated"),
        pytest.param(call_changed(p, rank, 4, "gate", sources=(Advised(rows=1),)), Q30_SEEN,
                     "a wired port reads no output of this step and rank", id="wired-to-advice"),
        pytest.param(call_changed(p, rank, 1, "logits", sources=(R(logits, rows=Slice(start=0, stop=512)),)), Q30_SEEN,
                     "rows 0:512 of a value of 256 rows", id="rows-past-the-writer"),
        pytest.param(call_changed(p, rank, 1, "logits", sources=(R(logits, rows=Slice(start=0, stop=128)),)), Q30_SEEN,
                     "reads 32768 elements where its sources hold 16384", id="element-count"),
        pytest.param(call_changed(p, rank, 1, "logits", place=R(gate, rows=across)), Q30_SEEN,
                     "a source's elements are no strided view", id="cut-across-rows"),
        pytest.param(call_changed(p, rank, 7, "x", sources=(w2, *parts[1:])), Q30_SEEN,
                     "a value of no rows, beside others", id="rows-of-no-rows"),
        pytest.param(call_changed(p, rank, 7, "x", sources=(parts[0], Advised(rows=256))),
                     argument(ALL_REDUCE, "tensor", R(Q30_SEEN[ALL_REDUCE].arguments["tensor"], allocation=-1)),
                     "out of .* is not among the storage read", id="local-piece-not-read"),
    ]


@pytest.mark.parametrize(("p", "ops", "match"), changed_plans())
def test_a_plan_alignment_cannot_hold_is_refused(p: StepPlan, ops: list[Observed], match: str) -> None:
    with pytest.raises(Refused, match=match):
        align(p, 0, ops, NO_SLOTS)


class Slots:
    def __init__(self, slots: np.ndarray) -> None:
        self.slots = slots

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        assert argument == "slot_mapping"
        return self.slots


def paged(rows, width: int = 4, stride: int = 4, tables: tuple[int, ...] = ()) -> Argument:
    return Argument(argument="kv", rows=rows, holds=Operand(name="kv"),
               view=Paged(slots="slot_mapping", dim=1, start=0, stride=stride, width=width, tables=tables))


def test_a_paged_row_no_strided_view_holds_diverges() -> None:
    """Slot 1's six elements cross a row of the router's input, seen as blocks of sixteen slots of eight elements each
    padded to nine."""
    p, rank = plan(Q30, 0)
    logits = p.launches[rank][1].launch.calls[0].inputs["logits"]
    ops = argument(TOPK, "gating_output", R(LOGITS, shape=(256, 16, 8), strides=(144, 9, 1)))
    with pytest.raises(Refused, match="a row of gating_output is no strided view"):
        align(call_changed(p, rank, 1, "logits", place=R(logits, view=R(paged(Rows.PER_TOKEN, 6, 6).view))), rank,
              ops, Slots(np.ones(256, dtype=np.int64)))


@pytest.mark.parametrize(("place", "rows", "shape", "slots", "match"), [
    pytest.param(paged(Rows.PER_TOKEN), range(1), (2,), np.zeros(1), "no slot dimension 1", id="no-slot-dimension"),
    pytest.param(paged((Window(start=(0, 0), size=(1, 4), order=(0, 1), repeat=1),)), None, (2, 8, 4),
                 np.zeros((1, 2)), "1 windows over 0 table rows", id="windows-not-tables"),
    pytest.param(paged((Window(start=(0, 2), size=(1, 4), order=(0, 1), repeat=1),), tables=(0,)), None, (2, 8, 4),
                 np.zeros((1, 2)), "outside kv's rows of 4", id="window-past-the-row"),
    pytest.param(paged(Rows.PER_TOKEN), range(5), (2, 8, 4), np.zeros(3), r"rows range\(0, 5\) past the 3 slots",
                 id="rows-past-the-slots"),
    pytest.param(paged(Rows.WHOLE), None, (2, 8, 4), np.zeros(1), "a paged port's rows are", id="rows-whole"),
    pytest.param(paged(Rows.PER_TOKEN), range(1), (2, 8, 4), np.array([16]), "slot 16 outside kv",
                 id="slot-outside"),
])
def test_a_paged_port_outside_its_cache_diverges(place: Argument, rows, shape, slots: np.ndarray, match: str) -> None:
    with pytest.raises(Refused, match=match) as e:
        pages(place, rows, shape, slots)
    assert e.value.reason == "launch-diverged"


def test_the_block_fp8_gemm_reads_its_weights_packed_scales_column_by_column() -> None:
    """DeepGEMM's packed UE8M0 weight scales (`transform_sf_into_required_layout` at load) lie MN-major: a row's words
    at the stride of the aligned row count."""
    from verity_vllm.kernels.single_launch import MXF8_GEMM
    from verity_vllm.replay.align import _place

    place = MXF8_GEMM.inputs["weight_scale"]
    s = Storage(allocation=1, offset=0, shape=(8, 3), strides=(1, 8), dtype="int32")
    op = Observed(symbol="", entry=Entry.DISPATCHER, constants={}, warps=0, grid=(), arguments={place.argument: s})
    assert _place(place, range(8), op, NO_SLOTS, repeat=False)[0].strides == (1, 8)


def test_a_paged_row_across_a_contiguous_blocks_rows_is_one_run() -> None:
    """The indexer cache seen as blocks of 64 slots of 132 bytes, where a slot's 128 key bytes follow each other from
    the block's first and its scales follow all of them (`_fp8_quant_and_cache_write`)."""
    from verity_vllm.kernels.attention import _slot_rows, _slot_scales
    from verity_vllm.replay.align import _place

    cache = Storage(allocation=1, offset=0, shape=(4, 64, 132), strides=(8448, 132, 1), dtype="float8_e4m3fn")
    scales = Storage(allocation=1, offset=0, shape=(4, 64, 33), strides=(2112, 33, 1), dtype="float32")
    op = Observed(symbol="", entry=Entry.TRITON, constants={}, warps=4, grid=(), arguments={"k": cache, "s": scales})
    slots = Slots(np.array([64 + 3]))
    keys = Argument(argument="k", rows=Rows.PER_TOKEN, view=_slot_rows(128), holds=Operand(name="k"))
    got = _place(keys, range(1), op, lambda _: slots.slots, repeat=False)
    assert [(s.offset, s.shape, s.strides) for s in got] == [(8448 + 3 * 128, (1, 128), (0, 1))]
    ks = Argument(argument="s", rows=Rows.PER_TOKEN, view=_slot_scales(64, 128), holds=Operand(name="ks"))
    got = _place(ks, range(1), op, lambda _: slots.slots, repeat=False)
    assert [(s.offset, s.shape) for s in got] == [(2112 + 2048 + 3, (1, 1))]


def test_a_joined_port_reads_each_row_from_its_arguments_in_turn() -> None:
    """The fused norm-rope kernel's latent row is its `kv_ptr` row then its `kpe_ptr` row, two column slices of one
    projection, which a source's column cut of that projection holds."""
    from verity_vllm.replay.align import _canonical, _place, _zip

    qkv = Storage(allocation=1, offset=0, shape=(2, 10), strides=(10, 1), dtype="bfloat16")
    kv, kpe = R(qkv, offset=4, shape=(2, 4)), R(qkv, offset=8, shape=(2, 2))
    op = Observed(symbol="", entry=Entry.TRITON, constants={}, warps=4, grid=(), arguments={"kv": kv, "kpe": kpe})
    place = Argument(argument="kv", rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=Operand(name="kv"),
                     joined=("kpe",))
    got = _place(place, range(2), op, NO_SLOTS, repeat=False)
    assert [s.offset for s in got] == [4, 8, 14, 18]
    want = R(qkv, offset=4, shape=(2, 6))
    assert all(_canonical(a) == _canonical(b) for a, b, _ in _zip(got, [(want, None)]))
    with pytest.raises(Refused, match="no rows of one row a token"):
        _place(place, range(3), op, NO_SLOTS, repeat=False)


def test_columns_of_a_joined_row_are_read_from_the_arguments_that_hold_them() -> None:
    """The dense prefill's kv_b projection reads the latent's first 512 columns and its attention the last 64, of the
    norm-rope kernel's joined `kv_out_ptr` and `kpe_out_ptr` row; a cut across the two is read from both."""
    from verity_vllm.kernels.kernel import column_runs
    from verity_vllm.replay.align import _joined_columns

    kv = Storage(allocation=1, offset=0, shape=(1, 4), strides=(4, 1), dtype="bfloat16")
    kpe = R(kv, allocation=2, shape=(1, 2), strides=(2, 1))
    parts = [kv, kpe, R(kv, offset=4), R(kpe, offset=2)]
    assert _joined_columns(parts, 2, column_runs(0, 4)) == [kv, R(kv, offset=4)]
    assert _joined_columns(parts, 2, column_runs(4, 2)) == [kpe, R(kpe, offset=2)]
    assert _joined_columns(parts[:2], 2, column_runs(3, 2)) == [R(kv, offset=3, shape=(1, 1)), R(kpe, shape=(1, 1))]
    with pytest.raises(Refused, match="columns 5..7 of a joined row of 6"):
        _joined_columns(parts[:2], 2, column_runs(5, 2))


def test_a_port_whose_rows_are_not_its_arguments_first_dimension_is_read_with_them_first() -> None:
    """`torch.bmm` of each head's tokens: its input and output are heads first, a token's row its heads' columns."""
    from verity_vllm.replay.align import _place

    x = Storage(allocation=1, offset=0, shape=(3, 2, 4), strides=(8, 24, 1), dtype="bfloat16")
    op = Observed(symbol="", entry=Entry.DISPATCHER, constants={}, warps=None, grid=(), arguments={"self": x})
    place = Argument(argument="self", rows=Rows.PER_TOKEN, view=ViewRule.STRIDED, holds=Operand(name="x"), rows_dim=1)
    (got,) = _place(place, range(1, 2), op, NO_SLOTS, repeat=False)
    assert (got.offset, got.shape, got.strides) == (24, (1, 3, 4), (24, 8, 1))


def test_the_replay_reads_a_joined_or_heads_first_port_as_alignment_places_it() -> None:
    from verity_vllm.replay.values import _moments, _port

    class Reader:
        def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
            return {"kv": np.arange(8).reshape(2, 4), "kpe": 10 + np.arange(4).reshape(2, 2),
                    "self": np.arange(24).reshape(3, 2, 4)}[argument]

    joined = Argument(argument="kv", rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=Operand(name="kv"),
                      joined=("kpe",))
    assert _port(Reader(), 0, (5, "kv", False), joined, range(2)).tolist() == [[0, 1, 2, 3, 10, 11], [4, 5, 6, 7, 12, 13]]
    assert _moments(joined, (5, "kv", False)) == {(5, "kv", False), (5, "kpe", False)}
    heads = Argument(argument="self", rows=Rows.PER_TOKEN, view=ViewRule.STRIDED, holds=Operand(name="x"), rows_dim=1)
    assert _port(Reader(), 0, (5, "self", False), heads, range(1, 2)).tolist() == [[[4, 5, 6, 7], [12, 13, 14, 15],
                                                                                  [20, 21, 22, 23]]]


def op_of(**arguments: Storage) -> Observed:
    return Observed(symbol="k", entry=Entry.TRITON, constants={}, warps=4, grid=(), arguments=arguments)


def copied_rows(writes: list) -> list[tuple[int, int]]:
    return [(w.storage.offset, w.source.offset) for w in writes]


def test_a_launch_of_no_call_copies_rows_alignment_follows() -> None:
    """`_update_draft_inputs_kernel`'s hidden states, `aten.index`'s rows, and the indexer's gather of a request's keys
    from its blocks (`cp_gather_indexer_k_quant_cache`): each a row copied from where its index or slot says."""
    from verity_vllm.kernels.kernel import Copied, Gather, Indexed
    from verity_vllm.replay.align import _copied, _gathered, _indexed

    a = Storage(allocation=1, offset=0, shape=(4, 3), strides=(3, 1), dtype="bfloat16")
    b = Storage(allocation=2, offset=0, shape=(4, 3), strides=(3, 1), dtype="bfloat16")
    assert copied_rows(_copied(Copied(source="a", into="b", rows=2), op_of(a=a, b=b))) == [(0, 0), (3, 3)]
    index = {"i": np.array([3, 0])}
    two = R(b, shape=(2, 3))
    assert copied_rows(_indexed(Indexed(source="a", into="b", index="i"), op_of(a=a, b=two), index.__getitem__)) == \
        [(0, 9), (3, 0)]
    with pytest.raises(Refused, match="is no rows of a"):
        _indexed(Indexed(source="a", into="b", index="i"), op_of(a=a, b=b), index.__getitem__)
    cache = Storage(allocation=3, offset=0, shape=(4, 2, 8), strides=(16, 8, 1), dtype="uint8")
    keys = Storage(allocation=4, offset=0, shape=(3, 2), strides=(2, 1), dtype="uint16")
    tables = {"t": np.array([[2, 1], [0, 0]]), "s": np.array([0, 3, 3])}
    got = _gathered(Gather(cache="c", into="k", table="t", starts="s", start=4, stride=4), op_of(c=cache, k=keys),
                    tables.__getitem__)
    assert copied_rows(got) == [(0, (32 + 4) // 2), (2, (32 + 8) // 2), (4, (16 + 4) // 2)]


def test_a_constant_that_is_an_arguments_stride_is_held_to_it() -> None:
    """The prefill top-k's `stride0` and `stride1`, its logits' strides, which the planner cannot know."""
    from verity_vllm.compiler.plan import Planned
    from verity_vllm.kernels.kernel import Launch
    from verity_vllm.replay.align import _signature

    logits = Storage(allocation=1, offset=0, shape=(4, 8), strides=(16, 1), dtype="float32")
    sig = Signature("k", Entry.TRITON, writes=(), constants={"topK": 2}, warps=4, strides={"stride0": ("l", 0)})
    planned = Planned(operation="", layer=None, launch=Launch(signature=sig, calls=()), sources=())
    seen = dataclasses.replace(op_of(l=logits), constants={"topK": 2, "stride0": 16})
    _signature(planned, seen)
    with pytest.raises(Refused, match="constant stride0 8 where the plan names l's stride 0"):
        _signature(planned, dataclasses.replace(seen, constants={"topK": 2, "stride0": 8}))


def test_a_cache_passed_as_bytes_is_read_as_its_elements_at_the_slots_its_table_names() -> None:
    """The decode logits read the indexer cache's fp8 keys and float32 scales, passed as one byte tensor; the sparse
    attention's keys are a table of slots, one a selected position, its padding -1 (`full_like(..., -1)`)."""
    from verity_vllm.replay.align import _retyped

    cache = Storage(allocation=1, offset=8, shape=(4, 64, 132), strides=(8448, 132, 1), dtype="uint8")
    assert _retyped(cache, "float32") == Storage(allocation=1, offset=2, shape=(4, 64, 33), strides=(2112, 33, 1),
                                                 dtype="float32")
    with pytest.raises(Refused, match="seen as float32"):
        _retyped(R(cache, offset=1), "float32")
    w = (Window(start=(0, 0), size=(2, 4), order=(0, 1), repeat=1),)
    direct = Argument(argument="kv", rows=w, view=Paged(slots="t", dim=1, start=0, stride=4, width=4, tables=(0,),
                                                        direct=True), holds=Operand(name="kv"))
    assert pages(direct, None, (4, 64, 4), np.array([[130, 5]])) == [(2, 8, 12), (0, 20, 24)]
    assert pages(direct, None, (4, 64, 4), np.array([[130, 5, 2**32 - 1]], np.uint32)) == [(2, 8, 12), (0, 20, 24)]
    with pytest.raises(Refused, match="holds slot 6 past the window's 2 positions"):
        pages(direct, None, (4, 64, 4), np.array([[130, 5, 6]], np.uint32))
    assert pages(R(direct, view=R(direct.view, direct=False)), None, (4, 64, 4), np.array([[3]])) == \
        [(3, 0, 4), (3, 4, 8)]


def test_rows_each_copied_apart_are_held_row_by_row() -> None:
    """`aten.index` copies a row of a gathered tensor at a time; a read of two rows holds each to its own copy."""
    from verity_vllm.replay.align import _live, _Write, _Writes

    out = Storage(allocation=1, offset=0, shape=(4, 3), strides=(3, 1), dtype="bfloat16")
    into = Storage(allocation=2, offset=0, shape=(2, 3), strides=(3, 1), dtype="bfloat16")
    cid = CallId(step=0, rank=0, launch=0, call=0)
    log = _Writes()
    log.append(_Write(out, cid, "y", None, ""))
    log.extend(_Write(R(into, offset=3 * i, shape=(1, 3)), None, "", R(out, offset=3 * (i + 1), shape=(1, 3)), "")
               for i in range(2))
    piece = Output(call=cid, port="y", rows=None, columns=None)
    _live(into, R(out, offset=3, shape=(2, 3)), piece, log, log.mark)
    with pytest.raises(Refused, match="reads"):
        _live(into, R(out, shape=(2, 3)), piece, log, log.mark)


def test_a_column_cut_of_each_row_is_the_port() -> None:
    """The trtllm decode's query: of each row, the latent columns, or the rope columns, of one tensor."""
    from verity_vllm.kernels.kernel import Columns
    from verity_vllm.replay.align import _place

    q = Storage(allocation=1, offset=0, shape=(2, 576), strides=(576, 1), dtype="bfloat16")
    place = Argument(argument="q", rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=Operand(name="q"),
                     cut=Columns(offset=512, width=64, stride=64, count=1))
    (got,) = _place(place, range(2), op_of(q=q), NO_SLOTS, repeat=False)
    assert (got.offset, got.shape, got.strides) == (512, (2, 64), (576, 1))


def test_an_input_kept_in_no_argument_is_its_constants() -> None:
    """The prefill selector's `lengths`, which the top-k kernel reads from its constants alone."""
    from verity_vllm.replay.values import _stated

    assert _stated((Constant(words=(3, 5), bits=32),)).tolist() == [3, 5]
    with pytest.raises(Refused, match="not the plan's constants"):
        _stated((Advised(rows=1),))


def test_a_carried_port_holds_each_output_row_by_value() -> None:
    """A draft pass's token ids reach its embedding through launches outside the passes; its rows hold the prompt's
    tokens, then the token the step sampled, whatever each argument's width."""
    from types import SimpleNamespace

    from verity_vllm.compiler.plan import Tokens
    from verity_vllm.replay.align import Divergence, _by_value

    out = Argument(argument="sampled", rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=Operand(name="t"), bits=32)
    writer = SimpleNamespace(rows=range(0, 2), outputs={"token": out})
    plan = SimpleNamespace(step=0, launches=[[SimpleNamespace(launch=SimpleNamespace(calls=(writer,)))]])
    ids = Argument(argument="ids", rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=Operand(name="t"), carried=True)
    pieces = (Tokens(request=0, rows=Slice(start=0, stop=2)),
              Output(call=CallId(step=0, rank=0, launch=0, call=0), port="token", rows=Slice(start=1, stop=2),
                     columns=None))

    class Reader:
        def __init__(self, sampled: int) -> None:
            self.sampled = sampled

        def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
            return np.array([7, 8, 9], np.int32) if argument == "ids" else np.array([5, self.sampled], np.int64)

    _by_value(plan, 0, 1, ids, range(3), pieces, Reader(9))
    for other in (5, 9 + (1 << 32)):
        with pytest.raises(Divergence, match="rows 2:3 of carried ids hold") as error:
            _by_value(plan, 0, 1, ids, range(3), pieces, Reader(other))
        assert error.value.reason == "launch-diverged" and error.value.kind == "carried-value"
    with pytest.raises(Divergence) as error:
        _by_value(plan, 0, 1, ids, range(2), pieces, Reader(9))
    assert error.value.kind == "carried-shape"


def test_a_cache_write_leaves_the_caches_other_slots_as_they_were() -> None:
    """Two launches write one cache row each, at slots 3 and 5; a third reads slot 3, held to the first launch, which
    the second's write at slot 5 leaves as it was."""
    from types import SimpleNamespace

    from verity_vllm.kernels.kernel import Launch

    cache = Storage(allocation=1, offset=0, shape=(2, 8, 4), strides=(32, 4, 1), dtype="bfloat16")
    slots = {0: 3, 1: 5, 2: 3}
    reads = []

    class Reader:
        def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
            reads.append(launch)
            return np.array([slots[launch]])

    def launch(k: int, write: bool) -> Planned:
        port = paged(Rows.PER_TOKEN)
        call = Call(definition=SimpleNamespace(name="D"), statics={}, rows=range(1),
                    inputs={} if write else {"kv": port}, outputs={"kv": port} if write else {})
        sources = {} if write else {"kv": (Output(call=CallId(step=0, rank=0, launch=0, call=0), port="kv",
                                                  rows=Slice(start=0, stop=1), columns=None),)}
        sig = Signature(f"k{k}", Entry.TRITON, writes=("kv",) if write else (), warps=4)
        return Planned(operation="", layer=None, launch=Launch(signature=sig, calls=(call,)), sources=(sources,))

    p = StepPlan(step=0, replay_block=0, launches=((launch(0, True), launch(1, True), launch(2, False)),), emits={})
    ops = [Observed(symbol=f"k{k}", entry=Entry.TRITON, constants={}, warps=4, grid=(), arguments={"kv": cache})
           for k in range(3)]
    assert align(p, 0, ops, Reader()).observed == (0, 1, 2)
    # The input is located both for provenance and for the value view. A single read suffices.
    assert reads == [0, 1, 2]
    slots[1] = 3
    with pytest.raises(Refused, match="launch 2: call 0 port kv: reads .* where the plan names kv"):
        align(p, 0, ops, Reader())


def test_a_box_of_a_copy_is_the_same_box_of_its_source() -> None:
    """The speculator's `hidden_states[:num_reqs] = sample_hidden_states`, one copy of every request's row, which the
    next draft pass's embedding reads a row a call; and the dense prefill's key, whose rope part is the latent's rope
    row copied to every head, which the attention reads at head 0."""
    from verity_vllm.replay.align import _copied_box, _Write

    source = Storage(allocation=1, offset=0, shape=(4, 6), strides=(6, 1), dtype="bfloat16")
    dest = Storage(allocation=2, offset=12, shape=(4, 6), strides=(6, 1), dtype="bfloat16")
    entry = _Write(dest, None, "", source, "aten.copy_.default")
    assert _copied_box(R(dest, offset=24, shape=(1, 6)), entry) == R(source, offset=12, shape=(1, 6))
    assert _copied_box(R(dest, shape=(24,), strides=(1,)), entry) == source
    assert _copied_box(R(dest, offset=27, shape=(1, 3)), entry) == R(source, offset=15, shape=(1, 3))
    for part in (R(dest, offset=30, shape=(2, 6)), R(dest, shape=(2, 6), strides=(12, 1)),
                 R(dest, offset=24, shape=(1, 6), dtype="uint8")):
        with pytest.raises(Refused, match="other than a box of it"):
            _copied_box(part, entry)
    rope = Storage(allocation=3, offset=0, shape=(5, 8, 4), strides=(4, 0, 1), dtype="bfloat16")
    key = Storage(allocation=4, offset=12, shape=(5, 8, 4), strides=(128, 16, 1), dtype="bfloat16")
    head0 = R(key, offset=12 + 2 * 128, shape=(3, 4), strides=(128, 1))
    assert _copied_box(head0, _Write(key, None, "", rope, "aten.copy_.default")) == R(rope, offset=8, shape=(3, 4),
                                                                                       strides=(4, 1))


def test_merged_ranges_match_byte_sets() -> None:
    """Exhaust small layouts, including adjacent rows, interior gaps, and empty views."""
    from verity_vllm.replay.align import _contains, _merge, _overlaps

    layouts = []
    for mask in range(1 << 6):
        cells = {i for i in range(6) if mask & (1 << i)}
        runs = _merge(np.array([(i, i + 1) for i in cells], dtype=np.int64).reshape(-1, 2))
        layouts.append((cells, runs))
    for a, outer in layouts:
        for b, inner in layouts:
            assert _overlaps(outer, inner) == bool(a & b)
            assert _contains(outer, inner) == (a >= b)


def test_writer_history_matches_byte_oracle_at_every_prefix() -> None:
    """A cached query at a copy's mark must survive later overlapping writes to its source."""
    from verity_vllm.replay.align import _Write, _Writes

    log = _Writes()
    oracle = {}
    history = [oracle.copy()]
    views = []
    for allocation in (1, 2):
        for offset in range(4):
            for stride in (0, 1, 2):
                storage = Storage(allocation=allocation, offset=offset, shape=(3,), strides=(stride,), dtype="uint8")
                cells = {(allocation, offset + i * stride) for i in range(3)}
                views.append((storage, cells))
    for view, cells in views[::2] + views[1::2]:
        entry = _Write(view, None, "", None, str(log.mark))
        oracle.update(dict.fromkeys(cells, (log.mark, entry)))
        log.append(entry)
        history.append(oracle.copy())
        assert log.latest(view, log.mark) == (log.mark - 1, entry)
    for mark, written in enumerate(history):
        for view, cells in views:
            expected = max((written[c] for c in cells if c in written), default=None)
            assert log.latest(view, mark) == expected
