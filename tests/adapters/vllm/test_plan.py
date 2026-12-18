"""The plan wires every input port of every call to where its value comes from, in each layer kind's order, and the
registered compiler refuses what it cannot plan before any coin. The kernels here are stand-ins of one launch an
operation: they hold the plan's wiring, not the kernels' predictions."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from verity_vllm import advice as A
from verity_vllm.compiler import epoch
from verity_vllm.compiler.plan import (
    EMPTY,
    Advised,
    Carried,
    Carry,
    Constant,
    Output,
    Slice,
    StepPlan,
    Tokens,
    Weights,
    _head,
    plan_step,
    target_program,
)
from verity_vllm.configuration import Checkpoint, Configuration, load
from verity_vllm.errors import Refused
from verity_vllm.kernels.kernel import (
    Arg,
    Call,
    Columns,
    Entry,
    Launch,
    Operand,
    Operation,
    Parameter,
    Rows,
    Shape,
    Signature,
    ViewRule,
    indexes,
    layer,
)
from verity_vllm.model.describe import Model, MoE, describe

GLM = Path(__file__).resolve().parent / "fixtures" / "configs" / "GLM53.config.json"
WORLD = 2
O = Operation

# Each stand-in kernel's operands read, parameters read (relative to the operation's module), operands written, and
# whether it makes one call a span's row (True) or one call over the launch.
STAND_INS: dict[Operation, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]] = {
    O.EMBEDDING: (("tokens",), ("weight",), ("y",), False),
    O.ALL_REDUCE: (("x",), (), ("y",), False),
    O.RMSNORM: (("x",), ("weight",), ("y",), False),
    O.ALL_REDUCE_RMSNORM: (("x", "residual"), ("weight",), ("y", "residual"), False),
    O.LINEAR: (("x",), ("weight",), ("y",), False),
    O.BATCHED_LINEAR: (("x",), ("W_UK_T",), ("y",), False),
    O.NORM_ROPE: (("qkv", "rope"), ("kv_a_layernorm.weight",), ("qa", "latent", "kv"), True),
    O.QUERY: (("ql", "q", "rope"), (), ("mq",), True),
    O.ROPE: (("q", "k", "rope"), (), ("q", "k"), True),
    O.INDEXER: (("iq_fp8", "iw", "positions", "keys"), (), ("selection",), True),
    O.SPARSE_MLA: (("mq", "kv", "selection", "latent"), ("W_UV",), ("o",), True),
    O.ROUTER: (("x",), ("weight",), ("y",), False),
    O.SHARED_EXPERTS: (("x",), ("gate_up_proj.weight",), ("y",), False),
    O.ROUTED_EXPERTS: (("x", "router"), ("gate.e_score_correction_bias",), ("y",), False),
    O.ADD: (("a", "b"), (), ("y",), False),
    O.ACTIVATION: (("x",), (), ("y",), False),
    O.ALL_GATHER: (("x",), (), ("y",), False),
    O.DRAFT_NORM: (("e", "h", "positions"), ("enorm.weight",), ("y",), False),
    O.LOGITS: (("x",), ("weight",), ("y",), False),
    O.SAMPLE: (("logits",), (), ("tokens",), False),
    O.ACCEPT: (("logits", "drafts"), (), ("tokens",), False),
    O.DRAFT_SELECT: (("logits",), (), ("tokens",), False),
    O.ATTENTION: (("q", "k", "v", "kv"), (), ("o", "kv"), True),
    O.ADD_RMSNORM: (("x", "residual"), ("weight",), ("y", "residual"), False),
}
"""The stand-ins whose launches a pin orders."""
INDEXING: dict[Operation, tuple[tuple[str, ...], tuple[str, ...]]] = {
    O.NORM_ROPE: (("wk",), ("keys",)), O.QUERY: (("iq", "wk"), ("iq_fp8", "iw"))}
"""What a fused operation also reads and writes where its layer indexes in the pass."""


@dataclasses.dataclass(frozen=True)
class StandIn:
    operation: Operation

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        reads, params, writes, per_row = STAND_INS[self.operation]
        if self.operation in INDEXING and indexes(layer(model, shape), shape.draft_pass):
            reads, writes = reads + INDEXING[self.operation][0], writes + INDEXING[self.operation][1]

        def arg(name: str, holds: Operand | Parameter) -> Arg:
            return Arg(argument=name, rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=holds)
        inputs = {**{f"in_{n}": arg(n, Operand(name=n)) for n in reads},
                  **{f"w_{n}": arg(n, Parameter(name=n)) for n in params}}
        outputs = {f"out_{n}": arg(n, Operand(name=n)) for n in writes}
        real = range(sum(s.length for s in shape.spans))
        calls = tuple(Call(definition=None, statics={"module": shape.module}, inputs=inputs,  # type: ignore[arg-type]
                           outputs=outputs, rows=range(i, i + 1) if per_row else None)
                      for i in (real if per_row else [0]))
        sig = Signature(symbol=self.operation.value, entry=Entry.DISPATCHER, constants={}, warps=None,
                        grid=(), writes=(), scratch=(), hardware_order=None)
        return (Launch(signature=sig, calls=calls),)


@dataclasses.dataclass(frozen=True)
class StandInDispatch:
    configuration: Configuration

    def kernel(self, operation: Operation, format: str) -> StandIn:
        return StandIn(operation)


def configuration() -> Configuration:
    c = load("glm53-fp8-b300-tp8-mtp5")
    assert c.drafting is not None
    pin = Checkpoint(repo=c.checkpoint.repo, revision=c.checkpoint.revision,
                     config_sha512=hashlib.sha512(GLM.read_bytes()).hexdigest())
    return dataclasses.replace(c, world=WORLD, checkpoint=pin, capture_sizes=(),
                               drafting=dataclasses.replace(c.drafting, tokens=2))


C = configuration()
MODELS = tuple(describe(GLM.read_bytes(), C.checkpoint, C.world, r) for r in range(C.world))
D: Any = StandInDispatch(C)
REQUESTS = {0: A.Arrive(request=0, before_step=0, prompt_tokens=4, sampling=A.Sampling.GREEDY, seed=None),
            1: A.Arrive(request=1, before_step=0, prompt_tokens=3, sampling=A.Sampling.GREEDY, seed=None)}
PREFILL = A.Step(step=0, spans=(A.Span(request=0, start=0, length=4), A.Span(request=1, start=0, length=3)),
                 cached={}, preempted=(), launch_tokens=8, accepted={})
DECODE = A.Step(step=1, spans=(A.Span(request=0, start=4, length=3), A.Span(request=1, start=3, length=3)),
                cached={}, preempted=(), launch_tokens=6, accepted={0: 1, 1: 2})
FIRST, AFTER_FIRST = plan_step(D, MODELS, REQUESTS, PREFILL, 0, EMPTY)
SECOND, AFTER = plan_step(D, MODELS, REQUESTS, DECODE, 0, AFTER_FIRST)


def module(p: Any) -> str:
    return str(p.launch.calls[0].statics["module"])


def target(plan: StepPlan) -> list[tuple[str, str]]:
    """Rank 0's target pass, up to its sampler, as (operation, module)."""
    out = []
    for p in plan.launches[0]:
        out.append((p.operation.value, module(p)))
        if p.operation is O.SAMPLE:
            return out
    raise AssertionError("no sampler")


def by_module(plan: StepPlan, operation: Operation, name: str, rank: int = 0) -> list[Any]:
    return [p for p in plan.launches[rank] if p.operation is operation and module(p) == name]


def test_every_input_port_is_wired() -> None:
    """Every input port of every call has its sources; every output named is an output port of a call planned at or
    before it; every rank makes as many launches; a collective reads every rank's part, in rank order."""
    plans = {p.step: p for p in (FIRST, SECOND)}
    calls = 0
    for plan in plans.values():
        assert len({len(x) for x in plan.launches}) == 1
        for rank, launches in enumerate(plan.launches):
            for planned in launches:
                assert len(planned.sources) == len(planned.launch.calls)
                for call, sources in zip(planned.launch.calls, planned.sources):
                    calls += 1
                    assert set(sources) == set(call.inputs)
                    for port, pieces in sources.items():
                        assert pieces, f"step {plan.step} rank {rank} {planned.operation.value}.{port}"
                        for x in pieces:
                            if isinstance(x, Output):
                                held = plans[x.call.step].launches[x.call.rank][x.call.launch].launch.calls[x.call.call]
                                assert x.call.step <= plan.step and x.port in held.outputs
                if planned.operation in (O.ALL_REDUCE, O.ALL_REDUCE_RMSNORM, O.ALL_GATHER):
                    ranks = [x.call.rank for x in planned.sources[0]["in_x"] if isinstance(x, Output)]
                    assert ranks == list(range(WORLD))
    assert calls > 1000


def test_a_layers_operations_in_vllms_order() -> None:
    """The first layer (dense, its own indexer) and the fourth (MoE, reading an earlier selection) run in the order of
    the old compiler's GLM-5.3 sites; so do the embedding and the head."""
    ops = target(FIRST)
    p = "model.layers.0."
    assert [o for o in ops if o[1].startswith(p)] == [
        ("rmsnorm", p + "input_layernorm"), ("linear", p + "self_attn.fused_qkv_a_proj"),
        ("linear", p + "self_attn.indexer.wk_weights_proj"), ("norm_rope", p + "self_attn"),
        ("linear", p + "self_attn.q_b_proj"), ("batched_linear", p + "self_attn"),
        ("linear", p + "self_attn.indexer.wq_b"), ("query", p + "self_attn"), ("indexer", p + "self_attn.indexer"),
        ("sparse_mla", p + "self_attn"), ("linear", p + "self_attn.o_proj"),
        ("all_reduce_rmsnorm", p + "post_attention_layernorm"), ("linear", p + "mlp.gate_up_proj"),
        ("activation", p + "mlp.act_fn"), ("linear", p + "mlp.down_proj")]
    p = "model.layers.3."
    assert [o for o in ops if o[1].startswith(p)] == [
        ("all_reduce_rmsnorm", p + "input_layernorm"), ("linear", p + "self_attn.fused_qkv_a_proj"),
        ("norm_rope", p + "self_attn"),
        ("linear", p + "self_attn.q_b_proj"), ("batched_linear", p + "self_attn"), ("query", p + "self_attn"),
        ("sparse_mla", p + "self_attn"), ("linear", p + "self_attn.o_proj"),
        ("all_reduce_rmsnorm", p + "post_attention_layernorm"), ("router", p + "mlp.gate"),
        ("shared_experts", p + "mlp.shared_experts"), ("routed_experts", p + "mlp"), ("add", p + "mlp")]
    assert ops[:2] == [("embedding", "model.embed_tokens"), ("all_reduce", "model.embed_tokens")]
    assert ops[-4:] == [("all_reduce_rmsnorm", "model.norm"), ("logits", "lm_head"), ("all_gather", "lm_head"),
                        ("sample", "sampler")]


def test_a_norm_after_a_block_that_sums_itself_sums_nothing_again() -> None:
    """An MoE that all-reduces its own output is followed by a norm that only adds it."""
    def summing(layer: Any) -> Any:
        f = layer.ffn
        return dataclasses.replace(layer, ffn=dataclasses.replace(f, shared=0, reduces=True)) if isinstance(f, MoE) else layer
    model = dataclasses.replace(MODELS[0], layers=tuple(summing(x) for x in MODELS[0].layers))
    ops = [(o.operation, o.module) for o in target_program(model, C.kv_cache_dtype)]
    p, q = "model.layers.3.", "model.layers.4."
    assert ops[ops.index((O.ROUTED_EXPERTS, p + "mlp")) + 1:ops.index((O.ADD_RMSNORM, q + "input_layernorm")) + 1] == [
        (O.ALL_REDUCE, p + "mlp"), (O.ADD_RMSNORM, q + "input_layernorm")]
    assert ops[-1] == (O.ADD_RMSNORM, "model.norm")


def test_a_decode_reads_the_cache_written_before_it() -> None:
    """In one replay block a decoding row's attention reads its request's positions the prefill wrote, then those this
    step wrote; after a boundary the prefix is carried."""
    m = "model.layers.3.self_attn"
    assert len(by_module(FIRST, O.NORM_ROPE, m)[0].launch.calls) == 7
    kv = by_module(SECOND, O.SPARSE_MLA, m)[0].sources[1]["in_kv"]  # request 0's second row, at position 5
    assert [(x.call.step, x.port) for x in kv] == [(0, "out_kv")] * 4 + [(1, "out_kv")] * 2
    third = dataclasses.replace(DECODE, step=2, spans=(A.Span(request=0, start=6, length=3),), accepted={0: 0})
    plan, _ = plan_step(D, MODELS, REQUESTS, third, 1, Carry(tokens=AFTER.tokens, caches=EMPTY.caches))
    kv = by_module(plan, O.SPARSE_MLA, m)[0].sources[0]["in_kv"]
    assert kv[0] == Carried(cache="kv", rank=0, layer=3, request=0, rows=kv[0].rows) and kv[0].rows.stop == 6


def test_tokens_flow_from_the_sampler_and_the_drafts() -> None:
    """A decode's first token is the target's sample at the row the step before continued from, its next ones the
    draft passes' tokens; prompt tokens are certified inputs and padding rows advice."""
    embed = SECOND.launches[0][0].sources[0]["in_tokens"]
    sample = next(i for i, p in enumerate(FIRST.launches[0]) if p.operation is O.SAMPLE)
    drafts = [i for i, p in enumerate(FIRST.launches[0]) if p.operation is O.DRAFT_SELECT]
    assert [x.call.launch for x in embed[:3]] == [sample, *drafts]
    prompt = FIRST.launches[0][0].sources[0]["in_tokens"]
    assert prompt == (Tokens(request=0, rows=prompt[0].rows), Tokens(request=1, rows=prompt[1].rows), Advised(rows=1))
    assert FIRST.emits[0][0].call.launch == sample


def test_rotary_rows_and_weights_are_registered_regions() -> None:
    """Parameters and the rotary table's rows read are regions named from vLLM's parameters at the rank."""
    latent = by_module(FIRST, O.NORM_ROPE, "model.layers.0.self_attn", rank=1)[0]
    rope = latent.sources[2]["in_rope"]
    assert rope == (Weights(region="r1/model.layers.0.self_attn.rotary_emb.cos_sin_cache", rows=rope[0].rows),)
    assert latent.sources[0]["w_kv_a_layernorm.weight"] == (
        Weights(region="r1/model.layers.0.self_attn.kv_a_layernorm.weight", rows=None),)
    norm = [p for p in FIRST.launches[0] if p.operation is O.DRAFT_NORM][0]
    assert norm.sources[0]["in_positions"][0] == Constant(words=(0, 1, 2, 3, 0, 1, 2), bits=64)


@pytest.mark.parametrize("step", [
    dataclasses.replace(PREFILL, spans=(A.Span(request=9, start=0, length=4),)),
    dataclasses.replace(PREFILL, launch_tokens=6),
    dataclasses.replace(DECODE, accepted={0: 1}),
    dataclasses.replace(DECODE, accepted={0: 3, 1: 0}),
])
def test_the_plan_refuses_malformed_steps(step: A.Step) -> None:
    with pytest.raises(Refused) as e:
        plan_step(D, MODELS, REQUESTS, step, 0, AFTER_FIRST if step.step else EMPTY)
    assert e.value.reason == "advice-malformed"


def test_a_token_never_generated_is_refused() -> None:
    with pytest.raises(Refused, match="never generated"):
        plan_step(D, MODELS, REQUESTS, DECODE, 0, EMPTY)


def test_a_kernel_reading_an_operand_its_operation_lacks_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(STAND_INS, O.ADD, (("a", "c"), (), ("y",), False))
    with pytest.raises(Refused) as e:
        plan_step(D, MODELS, REQUESTS, PREFILL, 0, EMPTY)
    assert e.value.reason == "no-kernel" and "'c'" in e.value.detail


def header(c: Configuration, **change: Any) -> A.Header:
    h = A.Header(configuration=c.name, vllm=c.build.vllm, libraries=dict(c.build.libraries),
                 devices=tuple(A.Device(name=c.card.drivers[0], capability=(10, 3), sms=c.card.sms)
                               for _ in range(c.world)),
                 mode=c.mode, kv_cache_dtype=c.kv_cache_dtype, drafting=c.drafting, capture_sizes=c.capture_sizes,
                 engine=dict(c.engine), environment=dict(c.environment), pins=(),
                 selectors=c.build.selectors)
    return dataclasses.replace(h, **change)


def test_the_compiler_plans_each_step_and_charges_every_record_after_the_header() -> None:
    compiler = epoch.Compiler(C, D, MODELS, (), 1 << 20)
    records: list[A.Record] = [header(C), REQUESTS[0], REQUESTS[1], A.Boundary(boundary=0, before_step=0), PREFILL,
                               DECODE, A.Finish(request=1, after_step=1, reason="stop"), A.Close(before_step=2)]
    for r in records:
        compiler.feed(r)
    assert compiler.plan(1).launches == SECOND.launches
    charged = 8 * sum(len(A.write(r)) for r in records[1:])
    capped = epoch.Compiler(C, D, MODELS, (), charged - 1)
    with pytest.raises(Refused, match="advice-over-cap"):
        for r in records:
            capped.feed(r)
    with pytest.raises(Refused, match="unsupplied"):
        compiler.plan(2)


@pytest.mark.parametrize("records, reason", [
    ([header(C, vllm="0" * 40)], "build-mismatch"),
    ([REQUESTS[0]], "advice-malformed"),
    ([header(C), header(C)], "advice-malformed"),
    ([header(C), REQUESTS[0], A.Boundary(boundary=0, before_step=0), DECODE], "advice-malformed"),
    ([header(C), REQUESTS[0], REQUESTS[0]], "advice-malformed"),
    ([header(C), A.Boundary(boundary=1, before_step=0)], "advice-malformed"),
    ([header(C), PREFILL], "advice-malformed"),
    ([header(C), A.Boundary(boundary=0, before_step=0), A.Close(before_step=0), A.Close(before_step=0)],
     "advice-malformed"),
])
def test_the_compiler_refuses_records_out_of_order(records: list[A.Record], reason: str) -> None:
    compiler = epoch.Compiler(C, D, MODELS, (), 1 << 20)
    with pytest.raises(Refused) as e:
        for r in records:
            compiler.feed(r)
    assert e.value.reason == reason


def test_the_compiler_refuses_advice_past_its_cap_and_a_circuit_before_the_close() -> None:
    compiler = epoch.Compiler(C, D, MODELS, (), 8 * len(A.write(REQUESTS[0])))
    compiler.feed(header(C))
    compiler.feed(REQUESTS[0])
    with pytest.raises(Refused, match="epoch-open"):
        compiler.circuit()
    with pytest.raises(Refused, match="advice-over-cap"):
        compiler.feed(REQUESTS[1])


def test_the_digest_covers_the_compilers_source_and_its_configuration() -> None:
    d = epoch.digest(C)
    assert len(d) == 128 and d == epoch.digest(C) and d != epoch.digest(dataclasses.replace(C, world=4))
    sources = set(epoch._closure(Path(epoch.__file__).resolve()))
    assert {"compiler/plan.py", "compiler/circuit.py", "kernels/dispatch.py", "model/describe.py",
            "op_circuits.registry.dsa", "op_circuits.registry.spec", "verity.circuits.defs"} <= sources


def test_stand_ins_cover_every_operation() -> None:
    assert set(STAND_INS) == set(Operation)


def first_draft(plan: StepPlan, port: str, operation: Operation = O.EMBEDDING) -> Any:
    launches = plan.launches[0]
    head = next(i for i, p in enumerate(launches) if p.operation in (O.SAMPLE, O.ACCEPT))
    return next(p for p in launches[head:] if p.operation is operation).sources[0][port]


def test_a_verifying_step_accepts_drafts_and_its_first_draft_pass_leaves_rejected_rows_as_advice() -> None:
    """vLLM writes no token or position for a row past the accepted ones: the buffers' old values are advice."""
    rejected = dataclasses.replace(DECODE, accepted={0: 0, 1: 2})
    plan, _ = plan_step(D, MODELS, REQUESTS, rejected, 0, AFTER_FIRST)
    assert O.ACCEPT in {p.operation for p in plan.launches[0]} and O.SAMPLE not in {p.operation for p in plan.launches[0]}
    assert first_draft(plan, "in_tokens")[1] == Advised(rows=2)
    assert first_draft(plan, "in_positions", O.DRAFT_NORM)[1] == Advised(rows=2)


def test_a_prefill_chunk_before_the_last_drafts_from_its_next_prompt_token() -> None:
    long = {**REQUESTS, 0: dataclasses.replace(REQUESTS[0], prompt_tokens=10)}
    plan, after = plan_step(D, MODELS, long, PREFILL, 0, EMPTY)
    assert first_draft(plan, "in_tokens")[0] == Tokens(request=0, rows=Slice(start=1, stop=5))
    assert 4 not in after.tokens.get((0, 0), {})


def test_logits_past_the_vocabulary_are_cut() -> None:
    data = json.dumps(json.loads(GLM.read_bytes()) | {"vocab_size": 154881}).encode()
    pin = dataclasses.replace(C.checkpoint, config_sha512=hashlib.sha512(data).hexdigest())
    model = describe(data, pin, C.world, 0)
    read = _head(model, O.SAMPLE, "greedy")[-1].reads["logits"]
    assert model.vocab_rows * C.world > model.vocab and read.columns == Columns(offset=0, width=model.vocab, stride=model.vocab, count=1)


def test_a_prefix_cache_hit_on_another_requests_rows_is_refused() -> None:
    late = A.Arrive(request=2, before_step=1, prompt_tokens=4, sampling=A.Sampling.GREEDY, seed=None)
    hit = A.Step(step=1, spans=(A.Span(request=2, start=2, length=2),), cached={2: 2}, preempted=(), launch_tokens=2,
                 accepted={})
    compiler = epoch.Compiler(C, D, MODELS, (), 1 << 20)
    with pytest.raises(Refused) as e:
        for r in [header(C), REQUESTS[0], REQUESTS[1], A.Boundary(boundary=0, before_step=0), PREFILL, late, hit]:
            compiler.feed(r)
    assert e.value.reason == "unstatable-wiring" and "request 2" in e.value.detail


def test_a_layer_of_a_structure_the_plan_has_no_program_for_is_refused() -> None:
    from verity_vllm.compiler import plan

    m = MODELS[0]
    layer = dataclasses.replace(m.layers[0], norms=4)
    with pytest.raises(Refused, match="no-program: model.layers.0: the plan has no program for a layer with 4 norms"):
        plan._layer(m, layer, 0, "model.layers.0", "fp8", True, 0)


LLAMA = GLM.with_name("LLAMA32_1B.config.json")


def dense(world: int) -> tuple[Configuration, tuple[Model, ...]]:
    """Llama 3.2 1B cut to two layers, served batch-invariant on RTX PRO 6000 cards with a bf16 cache."""
    from verity_vllm.configuration import CARDS, Mode, card

    data = json.dumps(json.loads(LLAMA.read_bytes()) | {"num_hidden_layers": 2}).encode()
    pin = Checkpoint(repo="meta-llama/Llama-3.2-1B", revision="0" * 40, config_sha512=hashlib.sha512(data).hexdigest())
    c = dataclasses.replace(load("glm53-fp8-b300-tp8-mtp5"), name="llama", checkpoint=pin,
                            card=card("rtx-pro-6000-server", CARDS), mode=Mode.BATCH_INVARIANT, world=world,
                            kv_cache_dtype="bf16", drafting=None, capture_sizes=(), evidence=())
    return c, tuple(describe(data, pin, world, r) for r in range(world))


@pytest.mark.parametrize("world", [1, 2])
def test_a_dense_decoder_is_refused_for_exactly_the_rows_no_evidence_fixes(world: int) -> None:
    from verity_vllm.kernels.dispatch import Dispatch

    c, models = dense(world)
    with pytest.raises(Refused) as e:
        Dispatch.of(c, models[0])
    assert e.value.reason == "no-kernel"
    assert [x.split(" on ")[0] for x in e.value.detail.split("; ")] == ["rope bfloat16", "attention bf16"]


def test_a_dense_step_plans_through_the_real_kernels_in_vllms_order_and_its_calls_bind() -> None:
    """With the rotation's kernel and a stand-in attention in the two missing rows, every other launch is the real
    kernels', in LlamaDecoderLayer's order with each row-parallel projection summing the ranks itself."""
    from verity.circuits.defs import bind
    from verity_vllm.kernels.attention import Rotary
    from verity_vllm.kernels.dispatch import CHOICES, Dispatch, NoKernel

    c, models = dense(2)
    kernels = {(x.operation, x.format): x.kernel for x in CHOICES
               if (x.architecture, x.mode) == (c.card.arch, c.mode) and not isinstance(x.kernel, NoKernel)}
    d = Dispatch(configuration=c, kernels={**kernels, (O.ROPE, "bfloat16"): Rotary(),
                                           (O.ATTENTION, "bf16"): StandIn(O.ATTENTION)})
    plan, _ = plan_step(d, models, REQUESTS, PREFILL, 0, EMPTY)
    assert len({len(x) for x in plan.launches}) == 1
    ops = [(p.operation.value, p.layer) for p in plan.launches[0]]
    layer = ["rmsnorm", "linear", "rope", "attention", "linear", "all_reduce", "add_rmsnorm", "linear", "activation",
             "linear", "all_reduce"]
    assert [o for o, at in ops if at == 0] == layer
    assert [o for o, at in ops if at == 1] == ["add_rmsnorm", *layer[1:]]
    bound = 0
    for planned in plan.launches[0]:
        for call, sources in zip(planned.launch.calls, planned.sources):
            assert set(sources) == set(call.inputs) and all(sources.values())
            if call.definition is not None:
                specialized = bind(call.definition, **call.statics)
                assert set(call.inputs) == {name for name, _ in specialized.signature()[0]}, specialized.id
                bound += 1
    assert bound == sum(len(p.launch.calls) for p in plan.launches[0] if p.operation is not O.ATTENTION)


@pytest.mark.parametrize("name, what", [("QWEN3_06B", "per-head query and key norm"),
                                        ("B1", "biased attention projections")])
def test_a_dense_layer_whose_facts_its_program_cannot_carry_is_refused(name: str, what: str) -> None:
    data = GLM.with_name(f"{name}.config.json").read_bytes()
    model = describe(data, Checkpoint(repo="r", revision="v", config_sha512=hashlib.sha512(data).hexdigest()), 1, 0)
    with pytest.raises(Refused) as e:
        target_program(model, "bf16")
    assert e.value.reason == "no-program" and what in e.value.detail


def test_glm_plans_its_first_step_as_before() -> None:
    assert [(len(x), sum(len(p.launch.calls) for p in x)) for x in FIRST.launches] == [(1125, 2682)] * WORLD
