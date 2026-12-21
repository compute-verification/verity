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

from test_advice import header
from test_circuit import walk_once
from verity_vllm import advice as A
from verity_vllm.compiler import epoch
from verity_vllm.compiler.plan import (
    EMPTY,
    Advised,
    Carried,
    Carry,
    Constant,
    Op,
    Output,
    Pass,
    Read,
    Slice,
    StepPlan,
    Tokens,
    Weights,
    Dispatch,
    plan_step,
)
from verity_vllm.compiler.programs import BLOCKS, DRAFTERS, PROGRAMS
from verity_vllm.configuration import Checkpoint, Configuration, Hub, load
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT
from verity_vllm.kernels.kernel import (
    Advice,
    Argument,
    Call,
    Columns,
    Entry,
    Launch,
    Operand,
    Parameter,
    Rows,
    Invocation,
    Signature,
    ViewRule,
)
from verity_vllm.model.describe import Model, MoE, describe
from verity_vllm.model.architectures import ARCHITECTURES


def pinned(data: bytes) -> Checkpoint:
    """A hub checkpoint whose config.json is ``data``."""
    return Checkpoint(config_sha512=hashlib.sha512(data).hexdigest(), source=Hub(repo="r", revision="0" * 40))


GLM = Path(__file__).resolve().parent / "fixtures" / "configs" / "GLM53.config.json"
WORLD = 2

# Each stand-in kernel's operands read, parameters read (relative to the operation's module), operands written, and
# whether it makes one call a span's row (True) or one call over the launch.
STAND_INS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]] = {
    "embedding": (("tokens",), ("weight",), ("y",), False),
    "all_reduce": (("x",), (), ("y",), False),
    "rmsnorm": (("x",), ("weight",), ("y",), False),
    "all_reduce_rmsnorm": (("x", "residual"), ("weight",), ("y", "residual"), False),
    "linear": (("x",), ("weight",), ("y",), False),
    "batched_linear": (("x",), ("W_UK_T",), ("y",), False),
    "norm_rope": (("qkv", "rope"), ("kv_a_layernorm.weight",), ("qa", "latent", "kv"), True),
    "query": (("ql", "q", "rope"), (), ("mq",), True),
    "rope": (("q", "k", "rope"), (), ("q", "k"), True),
    "indexer": (("iq_fp8", "iw", "lengths", "keys", "key_scales"), (), ("selection",), True),
    "sparse_mla": (("mq", "kv", "selection", "latent"), ("W_UV",), ("o",), True),
    "router": (("x",), ("weight",), ("y",), False),
    "shared_experts": (("x",), ("gate_up_proj.weight",), ("y",), False),
    "routed_experts": (("x", "router"), ("gate.e_score_correction_bias",), ("y",), False),
    "add": (("a", "b"), (), ("y",), False),
    "activation": (("x",), (), ("y",), False),
    "all_gather": (("x",), (), ("y",), False),
    "draft_norm": (("e", "h", "positions"), ("enorm.weight",), ("y",), False),
    "logits": (("x",), ("weight",), ("y",), False),
    "sample": (("logits",), (), ("tokens",), False),
    "accept": (("logits", "drafts"), (), ("tokens",), False),
    "draft_select": (("logits",), (), ("tokens",), False),
    "rows": ((), (), (), False),
    "draft_positions": ((), (), (), False),
    "draft_inputs": ((), (), (), False),
    "attention": (("q", "k", "v", "kv"), (), ("o", "kv"), True),
    "add_rmsnorm": (("x", "residual"), ("weight",), ("y", "residual"), False),
}
"""The stand-ins whose launches a pin orders."""
INDEXING: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "norm_rope": (("wk",), ("keys",)), "query": (("iq", "wk"), ("iq_fp8", "iw"))}
"""What a fused operation also reads and writes where its operation has the indexer's operands."""


@dataclasses.dataclass(frozen=True)
class StandIn:
    operation: str
    part: int = 0

    def launches(self, shape: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        reads, params, writes, per_row = STAND_INS[self.operation]
        if self.operation in INDEXING and "wk" in shape.operands:
            reads, writes = reads + INDEXING[self.operation][0], writes + INDEXING[self.operation][1]

        def arg(name: str, holds: Operand | Parameter) -> Argument:
            return Argument(argument=name, rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=holds, part=self.part)
        inputs = {**{f"in_{n}": arg(n, Operand(name=n)) for n in reads},
                  **{f"w_{n}": arg(n, Parameter(name=n)) for n in params}}
        outputs = {f"out_{n}": arg(n, Operand(name=n)) for n in writes}
        real = range(sum(s.length for s in shape.spans))
        calls = tuple(Call(definition=None, statics={"module": shape.module}, inputs=inputs,  # type: ignore[arg-type]
                           outputs=outputs, rows=range(i, i + 1) if per_row else None)
                      for i in (real if per_row else [0]))
        return (Launch(signature=Signature(self.operation, Entry.DISPATCHER, writes=()), calls=calls),)


class StandInDispatch(Dispatch):
    def match(self, program: list[Op], i: int) -> tuple[StandIn, int]:
        return StandIn(program[i].operation), 1


def at(c: Configuration, **change: Any) -> Pass:
    return dataclasses.replace(Pass(programs=PROGRAMS, blocks=BLOCKS, configuration=c, layer=None, draft_pass=0, launch_tokens=1,
                                    verifies=False, sampling="greedy"), **change)


def configuration() -> Configuration:
    c = load("glm53-fp8-b300-tp8-mtp5")
    assert c.drafting is not None
    return dataclasses.replace(c, world=WORLD, capture_sizes=(), drafting=dataclasses.replace(c.drafting, tokens=2))


DESCRIBERS = {kind: b.describe for kind, b in BLOCKS.items()}
C = configuration()
MODELS = tuple(describe(GLM.read_bytes(), C.checkpoint, C.world, r, ARCHITECTURES, DESCRIBERS) for r in range(C.world))
D = StandInDispatch(configuration=C, models=MODELS, kernels={}, programs=PROGRAMS, drafter=DRAFTERS["mtp"],
                    blocks=BLOCKS)
REQUESTS = {0: A.Arrive(request=0, before_step=0, prompt_tokens=4, sampling=A.Sampling.GREEDY, seed=None),
            1: A.Arrive(request=1, before_step=0, prompt_tokens=3, sampling=A.Sampling.GREEDY, seed=None)}
PREFILL = A.Step(step=0, spans=(A.Span(request=0, start=0, length=4), A.Span(request=1, start=0, length=3)),
                 cached={}, preempted=(), launch_tokens=8, accepted={})
DECODE = A.Step(step=1, spans=(A.Span(request=0, start=4, length=3), A.Span(request=1, start=3, length=3)),
                cached={}, preempted=(), launch_tokens=6, accepted={0: 1, 1: 2})
FIRST, AFTER_FIRST = plan_step(D, REQUESTS, PREFILL, 0, EMPTY)
SECOND, AFTER = plan_step(D, REQUESTS, DECODE, 0, AFTER_FIRST)


def module(p: Any) -> str:
    return str(p.launch.calls[0].statics["module"])


def target(plan: StepPlan) -> list[tuple[str, str]]:
    """Rank 0's target pass, up to its sampler, as (operation, module)."""
    out = []
    for p in plan.launches[0]:
        out.append((p.operation, module(p)))
        if p.operation == "sample":
            return out
    raise AssertionError("no sampler")


def by_module(plan: StepPlan, operation: str, name: str, rank: int = 0) -> list[Any]:
    return [p for p in plan.launches[rank] if p.operation == operation and module(p) == name]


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
                        assert pieces, f"step {plan.step} rank {rank} {planned.operation}.{port}"
                        for x in pieces:
                            if isinstance(x, Output):
                                held = plans[x.call.step].launches[x.call.rank][x.call.launch].launch.calls[x.call.call]
                                assert x.call.step <= plan.step and x.port in held.outputs
                if planned.operation in ("all_reduce", "all_reduce_rmsnorm", "all_gather"):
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
    assert ops[-5:] == [("all_reduce_rmsnorm", "model.norm"), ("rows", "logits_indices"), ("logits", "lm_head"),
                        ("all_gather", "lm_head"), ("sample", "sampler")]


def test_a_norm_after_a_block_that_sums_itself_sums_nothing_again() -> None:
    """An MoE that all-reduces its own output is followed by a norm that only adds it."""
    def summing(layer: Any) -> Any:
        f = layer.ffn
        return dataclasses.replace(layer, ffn=dataclasses.replace(f, shared=0, reduces=True)) if isinstance(f, MoE) else layer
    model = dataclasses.replace(MODELS[0], layers=tuple(summing(x) for x in MODELS[0].layers))
    ops = [(o.operation, o.module) for o in PROGRAMS["target"](model, at(C))]
    p, q = "model.layers.3.", "model.layers.4."
    assert ops[ops.index(("routed_experts", p + "mlp")) + 1:ops.index(("add_rmsnorm", q + "input_layernorm")) + 1] == [
        ("all_reduce", p + "mlp"), ("add_rmsnorm", q + "input_layernorm")]
    assert ops[-1] == ("add_rmsnorm", "model.norm")


def test_a_decode_reads_the_cache_written_before_it() -> None:
    """In one replay block a decoding row's attention reads its request's positions the prefill wrote, then those this
    step wrote; after a boundary the prefix is carried."""
    m = "model.layers.3.self_attn"
    assert len(by_module(FIRST, "norm_rope", m)[0].launch.calls) == 7
    kv = by_module(SECOND, "sparse_mla", m)[0].sources[1]["in_kv"]  # request 0's second row, at position 5
    assert [(x.call.step, x.port) for x in kv] == [(0, "out_kv")] * 4 + [(1, "out_kv")] * 2
    third = dataclasses.replace(DECODE, step=2, spans=(A.Span(request=0, start=6, length=3),), accepted={0: 0})
    plan, _ = plan_step(D, REQUESTS, third, 1, Carry(tokens=AFTER.tokens, caches=EMPTY.caches))
    kv = by_module(plan, "sparse_mla", m)[0].sources[0]["in_kv"]
    assert kv[0] == Carried(cache="kv", rank=0, layer=3, request=0, rows=kv[0].rows) and kv[0].rows.stop == 6


def test_tokens_flow_from_the_sampler_and_the_drafts() -> None:
    """A decode's first token is the target's sample at the row the step before continued from, its next ones the
    draft passes' tokens; prompt tokens are certified inputs and padding rows advice."""
    embed = SECOND.launches[0][0].sources[0]["in_tokens"]
    sample = next(i for i, p in enumerate(FIRST.launches[0]) if p.operation == "sample")
    drafts = [i for i, p in enumerate(FIRST.launches[0]) if p.operation == "draft_select"]
    assert [x.call.launch for x in embed[:3]] == [sample, *drafts]
    prompt = FIRST.launches[0][0].sources[0]["in_tokens"]
    assert prompt == (Tokens(request=0, rows=prompt[0].rows), Tokens(request=1, rows=prompt[1].rows), Advised(rows=1))
    assert FIRST.emits[0][0].call.launch == sample


def test_rotary_rows_and_weights_are_registered_regions() -> None:
    """Parameters and the rotary table's rows read are regions named from vLLM's parameters at the rank."""
    latent = by_module(FIRST, "norm_rope", "model.layers.0.self_attn", rank=1)[0]
    rope = latent.sources[2]["in_rope"]
    assert rope == (Weights(region="r1/model.layers.0.self_attn.rotary_emb.cos_sin_cache", rows=rope[0].rows),)
    assert latent.sources[0]["w_kv_a_layernorm.weight"] == (
        Weights(region="r1/model.layers.0.self_attn.kv_a_layernorm.weight", rows=None),)
    norm = [p for p in FIRST.launches[0] if p.operation == "draft_norm"][0]
    assert norm.sources[0]["in_positions"][0] == Constant(words=(0, 1, 2, 3, 0, 1, 2), bits=64)


@pytest.mark.parametrize("step", [
    dataclasses.replace(PREFILL, spans=(A.Span(request=9, start=0, length=4),)),
    dataclasses.replace(PREFILL, launch_tokens=6),
    dataclasses.replace(DECODE, accepted={0: 1}),
    dataclasses.replace(DECODE, accepted={0: 3, 1: 0}),
])
def test_the_plan_refuses_malformed_steps(step: A.Step) -> None:
    with pytest.raises(Refused) as e:
        plan_step(D, REQUESTS, step, 0, AFTER_FIRST if step.step else EMPTY)
    assert e.value.reason == "advice-malformed"


def test_a_token_never_generated_is_refused() -> None:
    with pytest.raises(Refused, match="never generated"):
        plan_step(D, REQUESTS, DECODE, 0, EMPTY)


def test_a_kernel_reading_an_operand_its_operation_lacks_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(STAND_INS, "add", (("a", "c"), (), ("y",), False))
    with pytest.raises(Refused) as e:
        plan_step(D, REQUESTS, PREFILL, 0, EMPTY)
    assert e.value.reason == "kernel-missing" and "'c'" in e.value.detail


def test_the_compiler_plans_each_step_and_charges_every_record_after_the_header() -> None:
    compiler = epoch.Compiler(D, (), 1 << 20)
    records: list[A.Record] = [header(C, ()), REQUESTS[0], REQUESTS[1], A.Boundary(boundary=0, before_step=0), PREFILL,
                               DECODE, A.Finish(request=1, after_step=1, reason="stop"), A.Close(before_step=2)]
    for r in records:
        compiler.feed(r)
    assert compiler.plan(1).launches == SECOND.launches
    charged = 8 * sum(len(A.write(r)) for r in records[1:])
    capped = epoch.Compiler(D, (), charged - 1)
    with pytest.raises(Refused, match="advice-too-long"):
        for r in records:
            capped.feed(r)
    with pytest.raises(Refused, match="values-unavailable: step 2 was not fed"):
        compiler.plan(2)
    with pytest.raises(Refused, match="values-unavailable: the advice has no boundary 1"):
        compiler.opening(1)


@pytest.mark.parametrize("records, reason", [
    ([header(C, (), vllm="0" * 40)], "build-mismatch"),
    ([REQUESTS[0]], "advice-malformed"),
    ([header(C, ()), header(C, ())], "advice-malformed"),
    ([header(C, ()), REQUESTS[0], A.Boundary(boundary=0, before_step=0), DECODE], "advice-malformed"),
    ([header(C, ()), REQUESTS[0], REQUESTS[0]], "advice-malformed"),
    ([header(C, ()), A.Boundary(boundary=1, before_step=0)], "advice-malformed"),
    ([header(C, ()), PREFILL], "advice-malformed"),
    ([header(C, ()), REQUESTS[0], A.Boundary(boundary=0, before_step=0), A.Finish(request=1, after_step=0, reason="stop")],
     "advice-malformed"),
    ([header(C, ()), A.Boundary(boundary=0, before_step=0), A.Close(before_step=0), A.Close(before_step=0)],
     "advice-malformed"),
])
def test_the_compiler_refuses_records_out_of_order(records: list[A.Record], reason: str) -> None:
    compiler = epoch.Compiler(D, (), 1 << 20)
    with pytest.raises(Refused) as e:
        for r in records:
            compiler.feed(r)
    assert e.value.reason == reason


def test_the_compiler_refuses_advice_past_its_cap_and_a_circuit_before_the_close() -> None:
    compiler = epoch.Compiler(D, (), 8 * len(A.write(REQUESTS[0])))
    with pytest.raises(Refused, match="epoch-open: no header was fed"):
        assert compiler.header
    compiler.feed(header(C, ()))
    compiler.feed(REQUESTS[0])
    with pytest.raises(Refused, match="epoch-open"):
        compiler.circuit()
    with pytest.raises(Refused, match="advice-too-long"):
        compiler.feed(REQUESTS[1])


def test_the_digest_covers_the_compilers_source_and_its_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    walk_once(monkeypatch)
    d = epoch.digest(DEFAULT.resolve(C, GLM.read_bytes()))
    assert len(d) == 128 and d == epoch.digest(DEFAULT.resolve(C, GLM.read_bytes()))
    assert d != epoch.digest(DEFAULT.resolve(dataclasses.replace(C, world=4), GLM.read_bytes()))
    sources = set(epoch._closure(Path(epoch.__file__).resolve()))
    assert {"compiler/plan.py", "compiler/circuit.py", "kernels/dispatch.py", "model/describe.py",
            "operations.attention.indexer", "operations.sample.speculative", "verity.circuits.defs"} <= sources


def first_draft(plan: StepPlan, port: str, operation: str = "embedding") -> Any:
    launches = plan.launches[0]
    head = next(i for i, p in enumerate(launches) if p.operation in ("sample", "accept"))
    return next(p for p in launches[head:] if p.operation == operation).sources[0][port]


def test_a_verifying_step_accepts_drafts_and_its_first_draft_pass_leaves_rejected_rows_as_advice() -> None:
    """vLLM writes no token or position for a row past the accepted ones: the buffers' old values are advice."""
    rejected = dataclasses.replace(DECODE, accepted={0: 0, 1: 2})
    plan, _ = plan_step(D, REQUESTS, rejected, 0, AFTER_FIRST)
    assert "accept" in {p.operation for p in plan.launches[0]} and "sample" not in {p.operation for p in plan.launches[0]}
    assert first_draft(plan, "in_tokens")[1] == Advised(rows=2)
    assert first_draft(plan, "in_positions", "draft_norm")[1] == Advised(rows=2)


def test_a_prefill_chunk_before_the_last_drafts_from_its_next_prompt_token() -> None:
    long = {**REQUESTS, 0: dataclasses.replace(REQUESTS[0], prompt_tokens=10)}
    plan, after = plan_step(D, long, PREFILL, 0, EMPTY)
    assert first_draft(plan, "in_tokens")[0] == Tokens(request=0, rows=Slice(start=1, stop=5))
    assert 4 not in after.tokens.get((0, 0), {})


def test_logits_past_the_vocabulary_are_cut() -> None:
    data = json.dumps(json.loads(GLM.read_bytes()) | {"vocab_size": 154881}).encode()
    pin = dataclasses.replace(C.checkpoint, config_sha512=hashlib.sha512(data).hexdigest())
    model = describe(data, pin, C.world, 0, ARCHITECTURES, DESCRIBERS)
    read = PROGRAMS["head"](model, at(C))[-1].reads["logits"]
    assert model.vocab_rows * C.world > model.vocab and read.columns == Columns(offset=0, width=model.vocab, stride=model.vocab, count=1)


def test_a_prefix_cache_hit_reads_the_cached_rows_as_carried() -> None:
    """A request that arrived in the epoch with two cached positions reads them as carried rows of its own, which the
    compiler resolves to a writer or refuses (`test_circuit`)."""
    late = A.Arrive(request=2, before_step=1, prompt_tokens=4, sampling=A.Sampling.GREEDY, seed=None)
    hit = A.Step(step=1, spans=(A.Span(request=2, start=2, length=2),), cached={2: 2}, preempted=(), launch_tokens=2,
                 accepted={})
    compiler = epoch.Compiler(D, (), 1 << 20)
    for r in [header(C, ()), REQUESTS[0], REQUESTS[1], A.Boundary(boundary=0, before_step=0), PREFILL, late, hit]:
        compiler.feed(r)
    carried = {(p.request, p.rows.start, p.rows.stop) for x in compiler.plan(1).launches[0] for sources in x.sources
               for pieces in sources.values() for p in pieces if isinstance(p, Carried)}
    assert carried and all(start == 0 and request == 2 for request, start, _ in carried)


def test_a_layer_of_a_structure_the_plan_has_no_program_for_is_refused() -> None:
    m = MODELS[0]
    m = dataclasses.replace(m, layers=(dataclasses.replace(m.layers[0], norms=4), *m.layers[1:]))
    with pytest.raises(Refused, match="program-missing: model.layers.0: the plan has no program for a layer with 4 norms"):
        PROGRAMS["layer"](m, at(C, layer=0))


def test_shared_experts_in_a_block_that_sums_itself_are_refused() -> None:
    m = MODELS[0]
    moe = m.layers[3].ffn
    assert isinstance(moe, MoE) and moe.shared
    m = dataclasses.replace(m, layers=(*m.layers[:3], dataclasses.replace(m.layers[3], ffn=dataclasses.replace(
        moe, reduces=True)), *m.layers[4:]))
    with pytest.raises(Refused, match="kernel-missing: model.layers.3.mlp: shared experts in a block that sums across ranks"):
        BLOCKS["moe"].program(m, at(C, layer=3))


def test_a_drafting_pass_of_a_model_with_no_drafting_layer_is_refused() -> None:
    with pytest.raises(Refused, match="model-undescribed: a drafting configuration on a model with no drafting layer"):
        PROGRAMS["mtp"](dataclasses.replace(MODELS[0], draft=None), at(C))


LLAMA = GLM.with_name("LLAMA32_1B.config.json")


def dense(world: int) -> tuple[Configuration, bytes]:
    """Llama 3.2 1B cut to two layers, served batch-invariant on RTX PRO 6000 cards with a bf16 cache."""
    from verity_vllm.configuration import CARDS, Mode, card

    data = json.dumps(json.loads(LLAMA.read_bytes()) | {"num_hidden_layers": 2}).encode()
    pin = pinned(data)
    c = dataclasses.replace(load("glm53-fp8-b300-tp8-mtp5"), name="llama", checkpoint=pin,
                            card=card("rtx-pro-6000-server", CARDS), mode=Mode.BATCH_INVARIANT, world=world,
                            kv_cache_dtype="bf16", drafting=None, capture_sizes=())
    return c, data


@pytest.mark.parametrize("world", [1, 2])
def test_a_dense_decoder_is_refused_for_exactly_the_rows_no_evidence_fixes(world: int) -> None:
    with pytest.raises(Refused) as e:
        DEFAULT.resolve(*dense(world))
    assert e.value.reason == "kernel-missing"
    assert [x.split(" on ")[0] for x in e.value.detail.split("; ")] == ["rope bfloat16", "attention bf16"]


def test_a_dense_step_plans_through_the_real_kernels_in_vllms_order_and_its_calls_bind() -> None:
    """With the rotation's kernel and a stand-in attention given for the two missing rows, every other launch is the
    real kernels', in LlamaDecoderLayer's order with each row-parallel projection summing the ranks itself."""
    from verity.circuits.defs import bind
    from verity_vllm.kernels.attention import Rotary
    from verity_vllm.kernels.dispatch import Choice

    c, data = dense(2)
    rows = [Choice(architecture=c.card.arch, mode=c.mode, ops=(key,), kernel=kernel, evidence=())
            for key, kernel in ((("rope", "bfloat16"), Rotary()), (("attention", "bf16"), StandIn("attention")))]
    d = DEFAULT.with_(choices=rows).resolve(c, data)
    plan, _ = plan_step(d, REQUESTS, PREFILL, 0, EMPTY)
    assert len({len(x) for x in plan.launches}) == 1
    ops = [(p.operation, p.layer) for p in plan.launches[0]]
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
    assert bound == sum(len(p.launch.calls) for p in plan.launches[0] if p.operation != "attention")


def test_the_digest_covers_the_source_of_entries_given_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry defined in this file puts this file's source in the digest: a changed entry is a changed compiler."""
    walk_once(monkeypatch)
    given, data = DEFAULT.with_(blocks={"mlp": dataclasses.replace(BLOCKS["mlp"], program=lambda model, at: BLOCKS["mlp"].program(model, at))}), GLM.read_bytes()
    assert epoch.digest(given.resolve(C, data)) != epoch.digest(DEFAULT.resolve(C, data))
    assert epoch.digest(given.resolve(C, data)) == epoch.digest(given.with_().resolve(C, data))


def dense_dispatch(*rows: tuple[tuple[tuple[str, str], ...], Any], world: int = 1, **given: Any) -> Dispatch:
    from verity_vllm.kernels.attention import Rotary
    from verity_vllm.kernels.dispatch import Choice

    c, data = dense(world)
    every = ((("rope", "bfloat16"),), Rotary()), ((("attention", "bf16"),), StandIn("attention")), *rows
    rows_ = [Choice(architecture=c.card.arch, mode=c.mode, ops=ops, kernel=kernel, evidence=()) for ops, kernel in every]
    return DEFAULT.with_(choices=rows_, **given).resolve(c, data)


def layer_ops(d: Dispatch) -> list[str]:
    plan, _ = plan_step(d, REQUESTS, PREFILL, 0, EMPTY)
    return [p.operation for p in plan.launches[0] if p.layer == 0]


GATE_UP = ("linear", "bfloat16"), ("activation", "silu_and_mul")


def test_a_fusion_row_plans_its_run_as_one_kernel() -> None:
    from verity_vllm.kernels.kernel import Chain

    fused = Chain(parts=(StandIn("linear"), StandIn("activation", part=1)), wires=({}, {"in_x": (0, "out_y")}))
    ops = layer_ops(dense_dispatch((GATE_UP, fused)))
    assert ops[-3:] == ["linear+activation", "linear+activation", "linear"] and "activation" not in ops


def test_a_fused_kernel_reading_unwired_what_its_run_computes_is_refused() -> None:
    from verity_vllm.kernels.kernel import Chain

    fused = Chain(parts=(StandIn("linear"), StandIn("activation", part=1)), wires=({}, {}))
    with pytest.raises(Refused, match="kernel-missing: .*mlp.act_fn: .*which an earlier operation of its run writes"):
        layer_ops(dense_dispatch((GATE_UP, fused)))


@dataclasses.dataclass(frozen=True)
class Edited:
    """The stand-in activation, its launches edited by ``edit`` given the model."""

    edit: Any

    def launches(self, shape: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return self.edit(StandIn("activation").launches(shape, model, configuration), model)


def first_row(launches: tuple[Launch, ...], model: Model) -> tuple[Launch, ...]:
    return tuple(dataclasses.replace(x, calls=tuple(dataclasses.replace(c, rows=range(1)) for c in x.calls))
                 for x in launches)


def cut_read(columns: Columns) -> Any:
    def mlp(model: Model, at: Pass) -> list[Op]:
        return [dataclasses.replace(o, reads={k: dataclasses.replace(v, columns=columns) for k, v in o.reads.items()})
                if o.operation == "activation" else o for o in BLOCKS["mlp"].program(model, at)]
    return mlp


def unwritten(model: Model, at: Pass) -> list[Op]:
    return [dataclasses.replace(o, reads={k: Read(key="nowhere", columns=None) for k in o.reads})
            if o.operation == "activation" else o for o in BLOCKS["mlp"].program(model, at)]


def columns_of(launches: tuple[Launch, ...], model: Model) -> tuple[Launch, ...]:
    (launch,) = launches
    call = launch.calls[0]
    x = dataclasses.replace(call.inputs["in_x"], holds=Operand(name="x", columns=Columns(offset=0, width=1, stride=1,
                                                                                           count=1)))
    return (dataclasses.replace(launch, calls=(dataclasses.replace(call, inputs={"in_x": x}),)),)


STRIDED = Columns(offset=0, width=8, stride=16, count=2)


@pytest.mark.parametrize(("kernel", "given", "match"), [
    pytest.param(Edited(first_row), {}, "wiring-inexpressible: step 0: model.layers.0.mlp.down_proj reads rows of 'm' no "
                 "call computed", id="rows-no-call-computed"),
    pytest.param(Edited(lambda x, model: x * (1 + model.rank)), {"world": 2},
                 "wiring-inexpressible: step 0: the ranks' kernels predict different launch counts", id="launch-counts"),
    pytest.param(StandIn("activation", part=1), {}, "kernel-missing: model.layers.0.mlp.act_fn: a port of part 1 of a run "
                 "of 1 operations", id="part-outside-its-run"),
    pytest.param(StandIn("activation"), {"blocks": {"mlp": dataclasses.replace(BLOCKS["mlp"], program=unwritten)}},
                 "wiring-inexpressible: step 0: model.layers.0.mlp.act_fn reads 'nowhere', which no operation", id="unwritten"),
    pytest.param(Edited(columns_of), {"blocks": {"mlp": dataclasses.replace(BLOCKS["mlp"], program=cut_read(STRIDED))}},
                 "wiring-inexpressible: model.layers.0.mlp.act_fn: a column cut of a strided cut", id="cut-of-a-strided-cut"),
])
def test_a_step_the_plan_cannot_wire_is_refused(kernel: Any, given: dict[str, Any], match: str) -> None:
    with pytest.raises(Refused, match=match):
        layer_ops(dense_dispatch(((GATE_UP[1],), kernel), **given))


def test_a_parameter_no_region_holds_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(STAND_INS, "activation", (("x",), ("bias",), ("y",), False))
    with pytest.raises(Refused, match="parameter-unmapped: model.layers.0.mlp.act_fn.bias"):
        layer_ops(dense_dispatch(((GATE_UP[1],), StandIn("activation"))))


def test_a_program_given_from_outside_plans_its_operations() -> None:
    def gelu(model: Model, at: Pass) -> list[Op]:
        return [dataclasses.replace(o, operation="gelu") if o.operation == "activation" else o
                for o in BLOCKS["mlp"].program(model, at)]

    d = dense_dispatch(((("gelu", "silu_and_mul"),), StandIn("activation")), blocks={"mlp": dataclasses.replace(BLOCKS["mlp"], program=gelu)})
    assert layer_ops(d)[-2:] == ["gelu", "linear"]


def test_a_program_naming_a_program_there_is_none_of_is_refused() -> None:
    with pytest.raises(Refused, match="program-missing: the plan has no program 'swiglu'"):
        dense_dispatch(blocks={"mlp": dataclasses.replace(BLOCKS["mlp"], program=lambda model, at: at.program("swiglu")(model, at))})


class Repeat:
    """Drafts each request's sampled token again, with no pass of its own."""

    def passes(self, model: Model, at: Pass) -> list[list[Op]]:
        return []

    def draft(self, rank: Any, at: Pass, rows: Any, requests: Any, target: Any, cont: Any, tokens: Any) -> None:
        assert at.configuration.drafting is not None
        for request, (i, position) in cont.items():
            for k in range(at.configuration.drafting.tokens):
                tokens.setdefault((rank.rank, request), {})[position + 2 + k] = tokens[(rank.rank, request)][position + 1]


def repeating(method: str) -> Configuration:
    c, _ = dense(1)
    return dataclasses.replace(c, drafting=dataclasses.replace(C.drafting, method=method, tokens=2))


def test_a_drafter_given_from_outside_drafts() -> None:
    from verity_vllm.kernels.attention import Rotary
    from verity_vllm.kernels.dispatch import Choice

    c, data = repeating("repeat"), dense(1)[1]
    rows = [Choice(architecture=c.card.arch, mode=c.mode, ops=(key,), kernel=k, evidence=())
            for key, k in ((("rope", "bfloat16"), Rotary()), (("attention", "bf16"), StandIn("attention")))]
    d = DEFAULT.with_(choices=rows, drafters={"repeat": Repeat()}).resolve(c, data)
    _, carry = plan_step(d, REQUESTS, PREFILL, 0, EMPTY)
    assert carry.tokens[(0, 0)][6] == carry.tokens[(0, 0)][5] == carry.tokens[(0, 0)][4]


def test_a_drafting_method_no_drafter_is_is_refused() -> None:
    with pytest.raises(Refused, match="program-missing: drafting by 'eagle', which no drafter is"):
        DEFAULT.resolve(repeating("eagle"), dense(1)[1])


def test_block_regions_given_from_outside_state_its_blocks_regions() -> None:
    def tied(w: Any, i: int, f: Any) -> Any:
        yield from BLOCKS["mlp"].regions(w, i, f)
        yield "down_bias", i, 16, model.hidden

    d = dense_dispatch(blocks={"mlp": dataclasses.replace(BLOCKS["mlp"], regions=tied)})
    model = d.models[0]
    biases = [r for r in d.registered if r.parameter.endswith("down_proj.bias")]
    assert [(r.leaf_bits, r.leaves) for r in biases] == [(16, model.hidden)] * len(model.layers)


def test_a_block_whose_regions_no_block_kind_states_is_refused() -> None:
    with pytest.raises(Refused, match="parameter-unmapped: a gqa block, whose regions no block kind states"):
        assert dataclasses.replace(dense_dispatch(), blocks={}).registered


@dataclasses.dataclass(frozen=True)
class Advising:
    """The activation, its input advice."""

    def launches(self, shape: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        (launch,) = StandIn("activation").launches(shape, model, configuration)
        call = launch.calls[0]
        return (dataclasses.replace(launch, calls=(dataclasses.replace(call, inputs={"in_x": Advice(leaf=1)}),)),)


def test_an_advice_port_is_advice_at_its_rows_holding_its_canonical_choice() -> None:
    d = dense_dispatch(((GATE_UP[1],), Advising()))
    plan, _ = plan_step(d, REQUESTS, PREFILL, 0, EMPTY)
    activation = next(p for p in plan.launches[0] if p.operation == "activation")
    assert activation.sources[0]["in_x"] == (Advised(rows=PREFILL.launch_tokens, choice=Advice(leaf=1)),)


@pytest.mark.parametrize("name, what", [("QWEN3_06B", "per-head query and key norm"),
                                        ("B1", "biased attention projections")])
def test_a_dense_layer_whose_facts_its_program_cannot_carry_is_refused(name: str, what: str) -> None:
    data = GLM.with_name(f"{name}.config.json").read_bytes()
    model = describe(data, pinned(data), 1, 0, ARCHITECTURES, DESCRIBERS)
    with pytest.raises(Refused) as e:
        PROGRAMS["target"](model, at(C))
    assert e.value.reason == "program-missing" and what in e.value.detail


def test_glm_plans_its_first_step_as_before() -> None:
    assert [(len(x), sum(len(p.launch.calls) for p in x)) for x in FIRST.launches] == [(1129, 2686)] * WORLD


def test_a_full_write_stays_one_slice_until_a_partial_overwrite() -> None:
    from verity_vllm.compiler.plan import CallId, RankPlanner

    planner = RankPlanner(D, 0, 0, {})
    op = Op(operation="attention", module="fixture", format="bf16", features=(0, 0), layer=1, reads={}, writes={})
    call = dataclasses.replace(FIRST.launches[0][0].launch.calls[0], rows=None)
    arg = dataclasses.replace(next(iter(call.outputs.values())), rows=Rows.PER_TOKEN)
    rows = [(0, 0), (0, 1), (1, 0), None]
    first = CallId(step=0, rank=0, launch=0, call=0)
    second = dataclasses.replace(first, launch=1)
    columns = Columns(offset=0, width=4, stride=8, count=2)
    written = {}

    def read(indices):
        return planner.value(op, "x", columns, written, rows, indices)

    def part(who, start, stop):
        return Output(call=who, port="out", rows=Slice(start=start, stop=stop), columns=columns)

    planner.bind(op, "x", first, "out", call, arg, rows, written)
    assert isinstance(written["x"], Output)
    assert read(range(1, 4)) == (part(first, 1, 4),)
    assert read(range(0)) == ()
    assert read([2, 0, 1, 2]) == (part(first, 2, 3), part(first, 0, 3))
    planner.bind(op, "x", second, "out", dataclasses.replace(call, rows=range(1, 3)), arg, rows, written)
    assert read(range(4)) == (part(first, 0, 1), part(second, 0, 2), part(first, 3, 4))


def test_cache_reads_extend_shrink_and_restart_after_a_write() -> None:
    from verity_vllm.compiler.plan import Cache, CallId, RankPlanner

    planner = RankPlanner(D, 0, 0, {})
    op = Op(operation="attention", module="fixture", format="bf16", features=(0, 0), layer=1, reads={}, writes={})
    target = Cache(name="kv")
    call = dataclasses.replace(FIRST.launches[0][0].launch.calls[0], rows=None)
    arg = next(iter(call.outputs.values()))

    def read(end: int):
        return planner.cache(op, target.name, 0, end)

    def carried(start: int, stop: int):
        return Carried(cache="kv", rank=0, layer=1, request=0, rows=Slice(start=start, stop=stop))

    assert read(1) == (carried(0, 1),)
    assert read(5) == (carried(0, 5),)
    first = CallId(step=0, rank=0, launch=0, call=0)
    planner.bind(op, target, first, "out", call, arg, [(0, 1), (0, 2)], {})
    written = Output(call=first, port="out", rows=Slice(start=0, stop=2), columns=None)
    expected = (carried(0, 1), written, carried(3, 5))
    assert read(5) == expected
    assert read(2) == (carried(0, 1), dataclasses.replace(written, rows=Slice(start=0, stop=1)))
    assert read(3) == expected[:2]
    assert read(5) == expected
    second = dataclasses.replace(first, launch=1)
    planner.bind(op, target, second, "out", call, arg, [(0, 1), (0, 2)], {})
    assert read(5) == (carried(0, 1), dataclasses.replace(written, call=second), carried(3, 5))
    assert read(0) == ()


def test_dispatch_looks_only_as_far_as_the_longest_registered_fusion() -> None:
    from verity_vllm.kernels.dispatch import NoKernel

    one = StandIn("linear")
    d = Dispatch(configuration=C, models=MODELS, programs=PROGRAMS, drafter=None, blocks=BLOCKS,
                 kernels={(GATE_UP[0],): one, GATE_UP: NoKernel(why="missing fused implementation")})

    def op(key: tuple[str, str]) -> Op:
        return Op(operation=key[0], format=key[1], module="m", layer=None, features=(1, 1), reads={}, writes={})

    class Bounded(list[Op]):
        def __getitem__(self, at: Any) -> Any:
            if isinstance(at, slice):
                assert at.stop is not None and at.stop - at.start <= len(GATE_UP)
            return super().__getitem__(at)

    program = Bounded([op(GATE_UP[0]), op(GATE_UP[0]), op(GATE_UP[1]), op(GATE_UP[0])])
    assert d.match(program, 0) == (one, 1)
    with pytest.raises(Refused, match="missing fused implementation"):
        d.match(program, 1)
    assert d.match(program, 3) == (one, 1)


def test_zero_padding_is_a_whole_port_without_rows() -> None:
    from verity_vllm.compiler.plan import _merge
    from verity_vllm.kernels.kernel import ZeroPad

    zero = ZeroPad()
    assert _merge([zero]) == [zero]
    for pieces in ((zero, Advised(rows=1)), (Advised(rows=1), zero), (zero, zero)):
        with pytest.raises(Refused, match="zero padding must occupy a whole port"):
            _merge(pieces)


def test_cached_tail_is_one_logit_even_next_to_a_verifying_request() -> None:
    """The first request emitted three tokens so far. Its cached prompt leaves those three to recompute."""
    tail = A.Span(request=0, start=4, length=3)
    resumed = A.Step(step=2, spans=(tail,), cached={0: 4}, preempted=(), launch_tokens=3, accepted={})
    carry = dataclasses.replace(AFTER, caches=EMPTY.caches)
    plan, next_step = plan_step(D, REQUESTS, resumed, 1, carry)
    assert len(plan.emits[0]) == 1 and next_step.sampled_through[0] == 7
    assert "sample" in {p.operation for p in plan.launches[0]}
    mixed = dataclasses.replace(resumed, spans=(tail, A.Span(request=1, start=6, length=3)),
                                launch_tokens=6, accepted={1: 0})
    batch, _ = plan_step(D, REQUESTS, mixed, 1, carry)
    assert all([len(rank[r]) for r in (0, 1)] == [1, 3] for rank in batch.rank_outputs)
    assert "accept" in {p.operation for p in batch.launches[0]}
    for wrong in (dataclasses.replace(resumed, cached={}),
                  dataclasses.replace(resumed, cached={0: 3}),
                  dataclasses.replace(resumed, spans=(dataclasses.replace(tail, length=4),), launch_tokens=4),
                  dataclasses.replace(resumed, accepted={0: -1})):
        with pytest.raises(Refused, match="accepted drafts"):
            plan_step(D, REQUESTS, wrong, 1, carry)
