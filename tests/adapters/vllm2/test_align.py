"""Alignment on the five recorded single-layer recordings, against plans written by hand from what a kernel states
(argument names, windows, writes, the wiring between calls). The claim: alignment is total on each recording, and
every call's port views hold the same elements, in the same order, as the old fold's operand views. A signature is
taken from the observed launch it is planned for, so the constants, warps and grids are not what these plans test.
The fixture is made by ``fixtures/make_recordings.py``."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from verity.circuits.defs import PrimitiveDefinition
from verity.circuits.types import Value
from verity_vllm2.compiler.circuit import Instance
from verity_vllm2.compiler.plan import CallId, Carried, Constant, Output, Planned, Slice, Source, StepPlan, Weights
from verity_vllm2.errors import Refused
from verity_vllm2.kernels.kernel import (
    Arg,
    Call,
    Entry,
    Launch,
    Operand,
    Operation,
    Rows,
    Signature,
    ViewRule,
    Window,
    Wired,
)
from verity_vllm2.replay.align import ITEMSIZE, Alignment, Observed, Storage, align
from verity_vllm2.replay.values import instance_values

RECORDINGS = json.loads((Path(__file__).with_name("fixtures") / "recordings.json").read_text())
GLM, LLAMA, Q235_0, Q235_7, Q30 = RECORDINGS
BEFORE = Constant(words=(), bits=0)
"""The layer's input, written before the recording began: no call of the recording wrote it."""
ROW, PAGED = ViewRule.ROW_MAJOR, ViewRule.PAGED


def storage(v: Sequence) -> Storage:
    return Storage(allocation=v[0], offset=v[1], shape=tuple(v[2]), strides=tuple(v[3]), dtype=v[4])


def observed(op: Mapping) -> Observed:
    return Observed(symbol=op["symbol"], entry=Entry(op["entry"]), constants=op["constants"], warps=op["warps"],
                    grid=tuple(op["grid"]), arguments={k: storage(v) for k, v in op["arguments"].items()})


def stand_in(ports: Iterable[str]) -> PrimitiveDefinition:
    """A Definition with the recorded one's input ports: alignment reads no more of it."""
    return PrimitiveDefinition(name="StandIn", version=1, params=tuple((p, Value(16)) for p in ports), ret=Value(16),
                               evaluate=lambda *_: 0, register=False)


def arg(name: str, view: ViewRule = ROW) -> Arg:
    return Arg(argument=name, rows=Rows.PER_TOKEN, view=view, holds=Operand(name=name))


def win(name: str, start: tuple[int, ...], size: tuple[int, ...], order: tuple[int, ...] | None = None,
        repeat: int = 1, view: ViewRule = ROW) -> Arg:
    order = tuple(range(len(start))) if order is None else order
    return Arg(argument=name, rows=(Window(start=start, size=size, order=order, repeat=repeat),), view=view,
               holds=Operand(name=name))


@dataclass
class Plan:
    """One rank's plan of one step of a recording, built launch by launch."""

    name: str
    step: int
    rank: int
    ranks: int
    launches: list[Planned] = field(default_factory=list)
    taken: dict[str, int] = field(default_factory=dict)

    def ops(self) -> list[Mapping]:
        return RECORDINGS[self.name]["steps"][str(self.step)]["observed"]

    def launch(self, symbol: str, calls: Sequence[tuple[Mapping[str, tuple[Arg | Wired, tuple[Source, ...]]],
                                                        Mapping[str, Arg]]] = (),
               writes: tuple[str, ...] = (), op: Observed | None = None) -> int:
        if op is None:
            n = self.taken.get(symbol, 0)
            self.taken[symbol] = n + 1
            op = observed([o for o in self.ops() if o["symbol"] == symbol][n])
        sig = Signature(symbol=op.symbol, entry=op.entry, constants=op.constants, warps=op.warps, grid=op.grid,
                        writes=writes, scratch=(), hardware_order=None)
        made = tuple(Call(definition=stand_in(i), statics={}, inputs={p: v[0] for p, v in i.items()}, outputs=o,
                          rows=None) for i, o in calls)
        self.launches.append(Planned(launch=Launch(signature=sig, calls=made), operation=Operation.LINEAR, layer=0,
                                     sources=tuple({p: v[1] for p, v in i.items()} for i, _ in calls)))
        return len(self.launches) - 1

    def out(self, launch: int, port: str, call: int = 0, rows: Slice | None = None, rank: int | None = None) -> Output:
        return Output(call=CallId(step=self.step, rank=self.rank if rank is None else rank, launch=launch, call=call),
                      port=port, rows=rows, columns=None)

    def peers(self, launch: int, port: str) -> tuple[Output, ...]:
        return tuple(self.out(launch, port, rank=r) for r in range(self.ranks))

    def plan(self) -> StepPlan:
        mine = tuple(self.launches)
        return StepPlan(step=self.step, replay_block=0, emits={},
                        launches=tuple(mine if r == self.rank else () for r in range(self.ranks)))


def glm(p: Plan, tokens: int) -> None:
    """GLM-5.3's MoE layer: the bf16 gate, the fp8 shared expert, the sigmoid router and the fp8 routed experts."""
    if tokens > 16:
        gate = p.launch("aten.mm.dtype", [({"x": (arg("self"), (BEFORE,)),
                                             "w": (win("mat2", (0, 0), (6144, 256), (1, 0)), (Weights(region="gate", rows=None),))},
                                            {"out": arg("return")})], ("return",))
    else:
        gate = p.launch(LL_BF16, [({"x": (arg("hidden_states"), (BEFORE,)),
                                     "w": (arg("router_weight"), (Weights(region="gate", rows=None),))}, {"out": arg("return")})],
                        ("return",), op=gate_entry(p))
    deepgemm = "vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default"
    w = (Weights(region="w", rows=None),)
    gu = p.launch(deepgemm, [({"x": (arg("input"), (BEFORE,)), "w": (arg("weight"), w), "ws": (arg("weight_scale"), w)},
                              {"y": arg("return")})], ("return",))
    act = p.launch("_C.silu_and_mul.default", [({"gu": (arg("input"), (p.out(gu, "y"),))}, {"out": arg("result")})],
                   ("result",))
    down = p.launch(deepgemm, [({"x": (arg("input"), (p.out(act, "out"),)), "w": (arg("weight"), w),
                                 "ws": (arg("weight_scale"), w)}, {"y": arg("return")})], ("return",))
    router = p.launch("_moe_C.grouped_topk.default",
                      [({"logits": (arg("scores"), (p.out(gate, "out"),)), "bias": (arg("bias"), w)},
                        {"weights": arg("return.0"), "ids": arg("return.1")})], ("return.0", "return.1"))
    quant = p.launch("_C.per_token_group_fp8_quant.default", [({"x": (arg("input"), (BEFORE,))},
                                                               {"q": arg("output_q"), "s": arg("output_s")})],
                     ("output_q", "output_s"))
    experts(p, router, tokens, 8, (p.out(quant, "q"), p.out(quant, "s")), (6144, 48))
    up = len(p.launches) - 1
    act = p.launch("_C.silu_and_mul.default", [({"gu": (arg("input"), (p.out(up, "out"),))}, {"out": arg("result")})],
                   ("result",))
    quant = p.launch("_C.per_token_group_fp8_quant.default", [({"x": (arg("input"), (p.out(act, "out"),))},
                                                               {"q": arg("output_q"), "s": arg("output_s")})],
                     ("output_q", "output_s"))
    downs = p.launch(FUSED_MOE, [({"xq": (arg("a_ptr"), (p.out(quant, "q"),)), "sx": (arg("a_scale_ptr"), (p.out(quant, "s"),)),
                                   "e": (Wired(launch=router, call=0, port="ids"), (p.out(router, "ids"),)),
                                   "g": (arg("topk_weights_ptr"), (p.out(router, "weights"),)),
                                   "w": (arg("b_ptr"), w), "ws": (arg("b_scale_ptr"), w)}, {"out": arg("c_ptr")})],
                     ("c_ptr",))
    total = p.launch("_moe_C.moe_sum.default", [({"y": (arg("input"), (p.out(downs, "out"),))}, {"out": arg("output")})],
                     ("output",))
    p.launch("aten.add.Tensor", [({"x": (arg("self"), (p.out(down, "y"),)), "r": (arg("other"), (p.out(total, "out"),))},
                                  {"out": arg("return")})], ("return",))


FUSED_MOE = "vllm.model_executor.layers.fused_moe.fused_moe.fused_moe_kernel"
LL_BF16 = "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.ll_bf16_gemm"


def gate_entry(p: Plan) -> Observed:
    """The Python entry the observer must record where GLM-5.3's gate takes the CUTLASS DSL tier, which the recorder
    did not hook: its output is the allocation the gate's module makes, its input the layer's hidden states."""
    ops = p.ops()
    made = next(o for o in ops if o["module"].endswith(".mlp.gate") and o["symbol"] == "aten.empty.memory_format")
    hidden = next(o for o in ops if o["symbol"] == "vllm.dynamic_flashinfer_deepgemm_blockscale_gemm.default")
    weight = [r for r in RECORDINGS[p.name]["fold"][str(p.step)] if r["id"].startswith("LlBf16")][0]["inputs"][1]["view"]
    return Observed(symbol=LL_BF16, entry=Entry.PYTHON, constants={}, warps=None, grid=(),
                    arguments={"hidden_states": storage(hidden["arguments"]["input"]), "router_weight": storage(weight),
                               "return": storage(made["arguments"]["return"])})


def with_gate_entry(p: Plan) -> list[Observed]:
    entry = gate_entry(p)
    out = []
    for o in p.ops():
        if o["module"].endswith(".mlp.gate") and o["symbol"] == "aten.empty.memory_format":
            out.append(entry)
            continue
        out.append(observed(o))
    return out


def experts(p: Plan, router: int, tokens: int, k: int, activation: tuple[Source, ...], widths: tuple[int, ...]) -> None:
    """The routed experts' first launch: ``moe_align_block_size`` past one token (the schedule, no call), then the
    gate-up GEMM reading each token's row once for each of its ``k`` routed pairs."""
    if tokens > 1:
        p.launch("_moe_C.moe_align_block_size.default", (), ("sorted_token_ids", "experts_ids", "num_tokens_post_pad"))
    w = (Weights(region="experts", rows=None),)
    rows = {"xq": ("a_ptr", widths[0], activation[0])} if len(activation) == 2 else {"x": ("a_ptr", widths[0], activation[0])}
    if len(activation) == 2:
        rows["sx"] = ("a_scale_ptr", widths[1], activation[1])
    inputs: dict[str, tuple[Arg | Wired, tuple[Source, ...]]] = {
        port: (win(a, (0, 0), (tokens, n), repeat=k), (src,)) for port, (a, n, src) in rows.items()}
    inputs["e"] = (Wired(launch=router, call=0, port="ids"), (p.out(router, "ids"),))
    inputs["w"] = (arg("b_ptr"), w)
    if len(activation) == 2:
        inputs["ws"] = (arg("b_scale_ptr"), w)
    p.launch(FUSED_MOE, [(inputs, {"out": arg("c_ptr")})], ("c_ptr",))


def qwen(p: Plan, tokens: int, hidden: int, logits: int | None) -> None:
    """Qwen3's MoE layer (bf16 gate, softmax router, bf16 routed experts, the all-reduce), and for the 235B recordings
    the logits GEMM with its all-gather."""
    matmul = "vllm.model_executor.determinism.batch_invariant.matmul_kernel_persistent"
    gate = p.launch(matmul, [({"x": (arg("a_ptr"), (BEFORE,)),
                               "w": (win("b_ptr", (0, 0), (hidden, 128), (1, 0)), (Weights(region="gate", rows=None),))},
                              {"out": arg("c_ptr")})], ("c_ptr",))
    router = p.launch("_moe_C.topk_softmax.default", [({"logits": (arg("gating_output"), (p.out(gate, "out"),))},
                                                       {"weights": arg("topk_weights"), "ids": arg("topk_indices")})],
                      ("topk_weights", "topk_indices", "token_expert_indices"))
    experts(p, router, tokens, 8, (BEFORE,), (hidden,))
    up = len(p.launches) - 1
    act = p.launch("_C.silu_and_mul.default", [({"gu": (arg("input"), (p.out(up, "out"),))}, {"out": arg("result")})],
                   ("result",))
    w = (Weights(region="experts", rows=None),)
    down = p.launch(FUSED_MOE, [({"x": (arg("a_ptr"), (p.out(act, "out"),)),
                                  "e": (Wired(launch=router, call=0, port="ids"), (p.out(router, "ids"),)),
                                  "g": (arg("topk_weights_ptr"), (p.out(router, "weights"),)), "w": (arg("b_ptr"), w)},
                                 {"out": arg("c_ptr")})], ("c_ptr",))
    total = p.launch("_moe_C.moe_sum.default", [({"y": (arg("input"), (p.out(down, "out"),))}, {"out": arg("output")})],
                     ("output",))
    p.launch("vllm.all_reduce.default", [({"parts": (arg("tensor"), p.peers(total, "out"))}, {"out": arg("return")})],
             ("return",))
    if logits is not None:
        head = p.launch(matmul, [({"x": (arg("a_ptr"), (BEFORE,)),
                                   "w": (win("b_ptr", (0, 0), (hidden, logits), (1, 0)), (Weights(region="head", rows=None),))},
                                  {"out": arg("c_ptr")})], ("c_ptr",))
        p.launch("vllm.all_gather.default", [({"parts": (arg("tensor"), p.peers(head, "out"))}, {"out": arg("return")})],
                 ("return",))


def llama(p: Plan) -> None:
    """Llama 3.1 8B's int8 window attention: one KV quantisation call per (request, KV head) over the request's paged
    slots, then one attention call per (token, head) over its request's causal prefix. Every window is what the
    step's advice states: the requests in order, their lengths, block tables and positions."""
    start = RECORDINGS[p.name]["steps"][str(p.step)]["start"]
    order = list(dict.fromkeys(r for r, _ in start["rows"]))
    lengths = {r: start["seq_lens"][r] for r in order}
    kv = []
    for i, r in enumerate(order):
        block, n = start["block_tables"][r][0], lengths[r]
        for h in range(8):
            cache = (Carried(cache="kv", rank=p.rank, layer=0, request=i, rows=Slice(start=0, stop=n)),)
            kv.append(({"k": (win("k_ptr", (block, 0, h, 0), (1, n, 1, 128), view=PAGED), cache),
                        "v": (win("v_ptr", (block, 0, h, 0), (1, n, 1, 128), view=PAGED), cache),
                        "sk": (win("ks_ptr", (h,), (1,)), (Weights(region="k_scale", rows=None),))},
                       {o: win(f"{o}_ptr", (i, h, 0, 0), (1, 1, n, 128)) for o in ("kq", "vq")}
                       | {o: win(f"{o}_ptr", (i, h, 0), (1, 1, 128)) for o in ("sv", "v0")}))
    quant = p.launch("verity_vllm.engine.int8_attention_triton.kv_rows", kv, ("kq_ptr", "vq_ptr", "sv_ptr", "v0_ptr"))
    rows = []
    for t, (r, pos) in enumerate(start["rows"]):
        i = order.index(r)
        for h in range(32):
            c, prefix = i * 8 + h // 4, Slice(start=0, stop=pos + 1)
            rows.append(({"q": (win("q_ptr", (t, h, 0), (1, 1, 128)), (BEFORE,)),
                          "kq": (win("k_ptr", (i, h // 4, 0, 0), (1, 1, pos + 1, 128)), (p.out(quant, "kq", c, prefix),)),
                          "sk": (win("ks_ptr", (h // 4,), (1,)), (Weights(region="k_scale", rows=None),)),
                          "vq": (win("v_ptr", (i, h // 4, 0, 0), (1, 1, pos + 1, 128)), (p.out(quant, "vq", c, prefix),)),
                          "sv": (win("sv_ptr", (i, h // 4, 0), (1, 1, 128)), (p.out(quant, "sv", c),)),
                          "v0": (win("v0_ptr", (i, h // 4, 0), (1, 1, 128)), (p.out(quant, "v0", c),))},
                         {"out": win("o_ptr", (t, h, 0), (1, 1, 128))}))
    p.launch("verity_vllm.engine.int8_attention_triton.lut_rows", rows, ("o_ptr",))


CASES: dict[str, tuple[int, int, Callable[[Plan], None]]] = {
    GLM: (0, 8, lambda p: glm(p, 256 if p.step == 0 else 1)),
    LLAMA: (0, 1, llama),
    Q235_0: (0, 8, lambda p: qwen(p, 256 if p.step == 0 else 1, 4096, 18992)),
    Q235_7: (7, 8, lambda p: qwen(p, 256 if p.step == 0 else 1, 4096, 18992)),
    Q30: (0, 2, lambda p: qwen(p, 256 if p.step == 0 else 1, 2048, None)),
}


def planned(name: str, step: int) -> tuple[Plan, list[Observed]]:
    rank, ranks, build = CASES[name]
    p = Plan(name=name, step=step, rank=rank, ranks=ranks)
    build(p)
    seen = with_gate_entry(p) if name == GLM and step == 1 else [observed(o) for o in p.ops()]
    return p, seen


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


def recorded(operand: Mapping) -> tuple[tuple[int, ...], str, np.ndarray]:
    """The old fold's operand: a view, or the rows of a view it gathers."""
    v = storage(operand["view"])
    if "rows" not in operand:
        return segments([v])
    rows = [i for r in operand["rows"] for i in (r if isinstance(r, list) else [r])]
    return segments(Storage(allocation=v.allocation, offset=v.offset + i * v.strides[0], shape=v.shape[1:],
                            strides=v.strides[1:], dtype=v.dtype) for i in rows)


def copies(seen: Sequence[Observed]) -> list[tuple[Storage, Storage]]:
    return [(o.arguments["self"], o.arguments["src"]) for o in seen if o.symbol == "aten.copy_.default"]


def through_copies(view: tuple[tuple[int, ...], str, np.ndarray], seen: Sequence[Observed]):
    """``view`` read back through the copy whose destination holds it: the old fold names where an output was copied
    to, alignment where its launch wrote it."""
    (alloc,), dtype, at = view
    for dst, src in copies(seen):
        if dst.allocation == alloc and dst.shape == src.shape:
            return (src.allocation,), dtype, at + (src.offset - dst.offset) * ITEMSIZE[dtype]
    return view


def views(p: Plan, alignment: Alignment) -> list[tuple[list, list]]:
    out = []
    for k, launch in enumerate(p.launches):
        for c, call in enumerate(launch.launch.calls):
            ports = alignment.ports[CallId(step=p.step, rank=p.rank, launch=k, call=c)]
            out.append(([segments(ports[q]) for q in call.inputs], [segments(ports[q]) for q in call.outputs]))
    return out


def same(a, b) -> bool:
    return a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])


@pytest.mark.parametrize(("name", "step"), [(n, s) for n in CASES for s in (0, 1)])
def test_alignment_is_total_and_its_views_are_the_folds(name: str, step: int) -> None:
    p, seen = planned(name, step)
    alignment = align(p.plan(), p.rank, seen)
    assert len(alignment.observed) == len(p.launches)
    ours = views(p, alignment)
    fold = RECORDINGS[name]["fold"][str(step)]
    assert len(ours) == len(fold) > 0
    unmatched = list(range(len(fold)))
    for inputs, outputs in ours:
        def matches(j: int) -> bool:
            theirs = fold[j]
            if len(inputs) != len(theirs["inputs"]):
                return False
            want = [(x, recorded(r)) for x, r in zip(inputs, theirs["inputs"], strict=True) if "view" in r]
            got = [recorded(r) for r in theirs["outputs"] if r is not None]
            return all(same(x, r) for x, r in want) and len(got) == len(outputs) and all(
                same(x, r) or same(x, through_copies(r, seen)) for x, r in zip(outputs, got, strict=True))
        j = next((j for j in unmatched if matches(j)), None)
        assert j is not None, f"{name} step {step}: a call whose views no call of the old fold has"
        if name != LLAMA:
            assert j == unmatched[0], f"{name} step {step}: calls in another order than the old fold's"
        unmatched.remove(j)


def test_the_gate_the_recorder_did_not_hook_diverges() -> None:
    """GLM-5.3's one-token gate leaves no dispatcher op: without the Python entry the observer must record, the plan's
    first launch is not made where it names it."""
    p, _ = planned(GLM, 1)
    with pytest.raises(Refused) as e:
        align(p.plan(), p.rank, [observed(o) for o in p.ops()])
    assert e.value.reason == "launch-diverged" and e.value.detail.startswith("step 1 rank 0 launch 0:")


def test_a_changed_constant_diverges() -> None:
    p, seen = planned(Q30, 0)
    first = p.launches[0]
    sig = first.launch.signature
    changed = Signature(symbol=sig.symbol, entry=sig.entry, constants={**sig.constants, "BLOCK_SIZE_K": 32},
                        warps=sig.warps, grid=sig.grid, writes=sig.writes, scratch=sig.scratch, hardware_order=None)
    p.launches[0] = Planned(launch=Launch(signature=changed, calls=first.launch.calls), operation=first.operation,
                            layer=first.layer, sources=first.sources)
    with pytest.raises(Refused, match="step 0 rank 0 launch 0: constants"):
        align(p.plan(), p.rank, seen)


def test_a_source_another_call_wrote_diverges() -> None:
    """The silu after the experts' gate-up GEMM, planned to read the router's weights instead, is refused: the
    storage it reads holds what the GEMM wrote."""
    p, seen = planned(Q30, 0)
    k = next(i for i, x in enumerate(p.launches) if x.launch.signature.symbol == "_C.silu_and_mul.default")
    wrong = Planned(launch=p.launches[k].launch, operation=p.launches[k].operation, layer=0,
                    sources=({"gu": (p.out(1, "weights"),)},))
    p.launches[k] = wrong
    with pytest.raises(Refused, match=f"launch {k} call 0 port gu"):
        align(p.plan(), p.rank, seen)


def test_a_launch_left_over_diverges() -> None:
    p, seen = planned(Q30, 1)
    p.launches.pop()
    with pytest.raises(Refused, match="vllm.all_reduce.default is a launch the plan does not name"):
        align(p.plan(), p.rank, seen)


class Memory:
    """A reader that hands back each moment's argument as zero words in its observed shape, and keeps what it was
    asked."""

    def __init__(self, seen: Sequence[Observed], alignment: Alignment) -> None:
        self.seen, self.alignment, self.asked = seen, alignment, []

    def read(self, launch: int, argument: str, end: bool) -> np.ndarray:
        self.asked.append((launch, argument, end))
        s = self.seen[self.alignment.observed[launch]].arguments[argument]
        return np.zeros(s.shape, dtype={1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[ITEMSIZE[s.dtype]])


def test_values_follow_the_definition_and_leave_out_registered_inputs() -> None:
    """The experts' down GEMM: its inputs in port order without the registered weights, an argument at its launch's
    start, the wired expert ids at the router's end; its output at its launch's end."""
    p, seen = planned(Q30, 0)
    plan = p.plan()
    alignment = align(plan, p.rank, seen)
    k = max(i for i, x in enumerate(p.launches) if x.launch.signature.symbol == FUSED_MOE)
    memory = Memory(seen, alignment)
    inputs, outputs = instance_values(Instance(template="t", unit=0, replay_block=0, step=0, rank=0, launch=k, call=0),
                                      plan, alignment, memory)
    assert list(inputs) == ["x", "e", "g"] and list(outputs) == ["out"]
    assert inputs["x"].dtype == np.uint16 and inputs["e"].dtype == np.uint32 and len(inputs["e"]) == 2048
    assert memory.asked == [(k, "a_ptr", False), (1, "topk_indices", True), (k, "topk_weights_ptr", False),
                            (k, "c_ptr", True)]
    with pytest.raises(Refused, match="unsupplied"):
        instance_values(Instance(template="t", unit=0, replay_block=0, step=1, rank=0, launch=k, call=0), plan,
                        alignment, memory)
