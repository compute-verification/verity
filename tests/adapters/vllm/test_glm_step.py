"""One planned step of the seven-layer GLM-5.3 on one card: one request's verified token and five drafts at position
4096, launched at eight tokens, read against the state before the epoch; each port read back through the Program's gate
layout (`test_circuit.Wiring`)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from test_advice import header
from test_circuit import Run, port
from verity_vllm import advice as A
from verity_vllm.compiler import circuit as C
from verity_vllm.compiler import epoch
from operations.attention.mha_prefill import MultiHeadAttentionPrefill
from verity_vllm.compiler.plan import EMPTY, Carry, Constant, Planned, Slice, StepPlan, plan_step
from verity_vllm.configuration import load
from verity_vllm.extensions import DEFAULT
from verity_vllm.kernels.kernel import ViewRule

START, ROWS, LAUNCH, PROMPT, KEYS = 4096, 6, 8, 64, 4097
CONFIG = Path(__file__).parent / "fixtures/configs/GLM53-7l-tp1.config.json"


def emitted(start: int) -> C.Emitted:
    c = dataclasses.replace(load("glm53-7l-fp8-b300-tp1-mtp5"), capture_sizes=())
    requests = {0: A.Arrive(request=0, before_step=0, prompt_tokens=PROMPT, sampling=A.Sampling.GREEDY, seed=None)}
    record = A.Step(step=0, spans=(A.Span(request=0, start=start, length=ROWS),), cached={}, preempted=(),
                    launch_tokens=LAUNCH, accepted={0: 3})
    tokens = {(0, 0): {q: Constant(words=(0,), bits=32) for q in range(start, start + ROWS)}}
    dispatch = DEFAULT.resolve(c, CONFIG.read_bytes())
    plan = plan_step(dispatch, requests, record, 0, Carry(tokens=tokens, caches=EMPTY.caches))[0]
    held = C.Held(prompts={0: PROMPT}, before=frozenset({0}), written={})
    return C.circuit([plan], [A.Boundary(boundary=0, before_step=0)], dispatch.registered, held)


@pytest.fixture(scope="module")
def step() -> C.Emitted:
    return emitted(START)


def first(e: C.Emitted, definition: str, after: int = -1) -> C.Application:
    """The first application of ``definition`` in a launch after ``after``."""
    return next(a for a in e.applications if a.call.launch > after and a.definition.startswith(definition + "_v"))


def at(e: C.Emitted, launch: int, call: int = 0, row: int = 0) -> C.Application:
    return next(a for a in e.applications if (a.call.launch, a.call.call, a.row) == (launch, call, row))


def reads(e: C.Emitted, launch: int, k: int, call: int = 0, row: int = 0) -> tuple[Run, ...]:
    return port(e, at(e, launch, call, row), k)


def constant(value: int, bits: int) -> tuple[Run, ...]:
    """A constant's reads: one run of one-bit leaves per run of equal bits, low bit first."""
    out: list[Run] = []
    for b in ((value >> i) & 1 for i in range(bits)):
        if out and out[-1][0] == f"Const1[0x{b:x}]":
            out[-1] = (out[-1][0], 0, out[-1][2] + 1)
        else:
            out.append((f"Const1[0x{b:x}]", 0, 1))
    return tuple(out)


def test_the_indexer_reads_its_keys_and_their_scales_as_the_fields_of_the_key_row(step: C.Emitted) -> None:
    """The logits of row 0 read the cached keys and, for this step's position, the key row's first field; its scales
    read the cached scales and the row's second field."""
    row = first(step, "IndexerKey").path
    logits = first(step, "IndexerLogits").call.launch
    assert reads(step, logits, 2) == (("prior/r0/indexer/0", 0, START * 128 * 8), (row, 0, 128 * 8))
    assert reads(step, logits, 3) == (("prior/r0/indexer_scales/0", 0, START * 32), (row, 128 * 8, 32))


def test_the_top_k_reads_the_logits_launch_and_counts_its_keys_at_the_size_class(step: C.Emitted) -> None:
    """Row 0's mask at the size class 6144 reads its logits and counts the 4097 keys, the logits buffer's rest being
    advice; its indices and its settings read the mask."""
    logits = first(step, "IndexerLogits").call.launch
    top = first(step, "TopK", logits).call.launch
    assert top == logits + 1
    scores = at(step, logits).path
    (counted, (advice, _, rest)) = reads(step, top, 0)
    assert counted == (scores, 0, KEYS * 32) and (advice, rest) == ("advice/1", (6144 - KEYS) * 32)
    assert step.advice[at(step, top).call, "x", 1] == (C.Chosen(leaf=0, width=1, count=(6144 - KEYS) * 32),)
    assert reads(step, top, 1) == constant(KEYS, 32)
    mask = ((at(step, top).path, 0, 6144),)
    assert reads(step, top, 0, call=1) == reads(step, top, 0, call=2) == mask


def test_the_size_class_pad_is_constant_and_the_value_absorption_reads_every_rows_attention(step: C.Emitted) -> None:
    """The pad of row 0 to the size class is zero past its keys; the value absorption's row r reads row
    r's attention."""
    pad = first(step, "GatherRows").call.launch
    absorb = first(step, "Matmul", pad).call.launch
    assert reads(step, pad, 2) == (("Const1[0x0]", 0, (6144 - KEYS) * 576 * 8),)
    assert (at(step, pad).call, "x_pad", 0) not in step.advice
    for r in range(ROWS):
        assert reads(step, absorb, 0, row=r) == ((at(step, pad, 2 * r + 1).path, 0, 4096 * 16),)


def test_a_row_of_at_most_top_k_keys_is_selected_by_its_length() -> None:
    """At position 100 every row's keys are fewer than top-k: its selection reads its keys, the position plus one."""
    e = emitted(100)
    short = first(e, "TopK").call.launch
    for r in range(ROWS):
        assert reads(e, short, 0, call=r) == constant(101 + r, 32)


def test_the_acceptance_reads_the_target_token_of_each_row(step: C.Emitted) -> None:
    """The acceptance's target reads the six rows' argmax applications, a 32-bit token each, in row order."""
    accept = first(step, "SpeculativeAccept")
    rows = {a.path: a.row for a in step.applications if a.definition.startswith("ArgmaxIndex_v")}
    reads_ = port(step, accept, 1)
    assert [rows[src] for src, _, _ in reads_] == list(range(ROWS)) and {n for _, _, n in reads_} == {32}


def test_every_input_has_one_role_its_bits_the_parameters_and_the_advice_the_epochs_charge(step: C.Emitted) -> None:
    """Each parameter of the program function is one input of one role, in order, as wide as the parameter; the
    registered ones are `Emitted.registered`, each part a region; the epoch charges the advice inputs whole, the
    canonical choices and the launch's two padding rows. The step's tokens are constants, so no prompt is read."""
    params, _ = step.fn.signature()
    assert [(i.index, i.name) for i in step.inputs] == list(enumerate(name for name, _ in params))
    assert [i.bits for i in step.inputs] == [C.bits(ty) for _, ty in params]
    assert all(sum(p.leaves for p in i.parts) * i.width == i.bits for i in step.inputs)
    assert tuple(i.name for i in step.inputs if i.role == "registration") == step.registered
    assert all(p.region is not None for i in step.inputs if i.role == "registration" for p in i.parts)
    assert {i.role for i in step.inputs} == {"registration", "prior", "advice"}
    canonical = sum(c.width * c.count for runs in step.advice.values() for c in runs)
    assert step.advice_bits == sum(i.bits for i in step.inputs if i.role == "advice") == canonical + 1_384_960


def prefill(prompt: int, requests: int, **environment: str) -> StepPlan:
    c = load("glm53-7l-fp8-b300-tp1-mtp5")
    c = dataclasses.replace(c, environment={**c.environment, **environment})
    arrive = {r: A.Arrive(request=r, before_step=0, prompt_tokens=prompt, sampling=A.Sampling.GREEDY, seed=None)
              for r in range(requests)}
    record = A.Step(step=0, spans=tuple(A.Span(request=r, start=0, length=prompt) for r in arrive), cached={},
                    preempted=(), launch_tokens=prompt * requests, accepted={})
    tokens = {(r, 0): {q: Constant(words=(0,), bits=32) for q in range(prompt)} for r in arrive}
    return plan_step(DEFAULT.resolve(c, CONFIG.read_bytes()), arrive, record, 0,
                     Carry(tokens=tokens, caches=EMPTY.caches))[0]


def ragged(plan: StepPlan) -> list[Planned]:
    return [p for p in plan.launches[0] if p.launch.calls and p.launch.calls[0].definition is MultiHeadAttentionPrefill]


@pytest.mark.parametrize(("prompt", "requests"), [(8, 1), (16, 2)])
def test_a_prompt_of_at_most_a_decodes_rows_is_prefilled_by_sparse_mla(prompt: int, requests: int) -> None:
    """With eight local heads a decode has up to 128 rows, so vLLM runs these prefills as decodes: sparse MLA over
    the indexer's top-k, and the step emits."""
    plan = prefill(prompt, requests)
    assert not ragged(plan)
    held = C.Held(prompts=dict.fromkeys(range(requests), prompt), before=frozenset(range(requests)), written={})
    assert C.circuit([plan], [A.Boundary(boundary=0, before_step=0)], DEFAULT.resolve(
        load("glm53-7l-fp8-b300-tp1-mtp5"), CONFIG.read_bytes()).registered, held).applications


def test_a_prompt_longer_than_a_decodes_rows_is_prefilled_by_ragged_mha() -> None:
    """129 rows of at most top-k keys take vLLM's dense path in the seven layers and the draft layer, one ragged MHA a
    token: token t reads its own query row, its head-major nope and v columns of rows 0 to t of the kv_b expansion,
    and the shared rope part of the same rows of the latent cache's input."""
    launches = ragged(prefill(129, 1))
    assert len(launches) == 8 and all(len(p.launch.calls) == 129 for p in launches)
    s = launches[0].sources[5]
    assert [o.rows for o in (*s["query_nope"], *s["query_rope"])] == [Slice(start=5, stop=6)] * 2
    assert [o.rows for o in (*s["key_nope"], *s["key_rope"], *s["value"])] == [Slice(start=0, stop=6)] * 3
    assert s["key_nope"][0].call == s["value"][0].call and s["key_rope"][0].port == "latent"
    assert [(c.offset, c.width) for c in (s["key_nope"][0].columns, s["value"][0].columns,
                                          s["key_rope"][0].columns)] == [
        (0, 192), (192, 256), (512, 64)]


def test_a_dense_prefill_states_vllms_constants_and_runs_the_indexer_on_the_draft_layer_alone() -> None:
    """`_C.rotary_embedding` takes the rope part's head size and GPT-J pairing and reads the query's strided rope
    columns in place; the ragged MHA takes the step's prefills, their longest length and the softmax scale; vLLM skips
    the indexer for a dense prefill on the model's layers, not on the draft layer."""
    plan = prefill(129, 1)
    rotary = [p for p in plan.launches[0] if p.launch.signature.symbol == "_C.rotary_embedding.default"]
    assert {p.launch.signature.constants["head_size"] for p in rotary} == {64}
    assert not any(p.launch.signature.constants["is_neox"] for p in rotary)
    assert {rotary[0].launch.calls[0].inputs["x"].view, rotary[0].launch.calls[0].outputs["out"].view} == {ViewRule.STRIDED}
    constants = ragged(plan)[0].launch.signature.constants
    assert (constants["batch_size"], constants["max_q_len"], constants["max_kv_len"], constants["bmm1_scale"]) == (
        1, 129, 129, "0.0625")
    gathers = {p.layer for p in plan.launches[0] if p.launch.signature.symbol.endswith("cp_gather_indexer_k_quant_cache.default")}
    assert gathers == {7}


def test_a_prefill_past_the_logits_budget_is_planned_in_vllms_launches() -> None:
    """At a budget of 1 MiB the draft layer's indexer scores a 600-token prompt in launches of 436 and 164 rows over
    one gather; the second launch's first row is the step's row 436."""
    plan = prefill(600, 1, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="1")
    indexer = [p for p in plan.launches[0] if p.layer == 7 and p.launch.signature.symbol.rsplit(".", 2)[-2] in (
        "cp_gather_indexer_k_quant_cache", "sparse_attn_indexer", "top_k_per_row_prefill")]
    assert [len(p.launch.calls) for p in indexer] == [0, 436, 436, 164, 164]
    logits, selector = indexer[3:]
    assert [o.rows for o in logits.sources[0]["query"]] == [Slice(start=436, stop=437)]
    assert selector.launch.calls[0].rows == range(436, 437)
    assert selector.launch.signature.constants["numRows"] == 164


def test_a_recorded_epoch_of_an_eight_token_prompt_closes() -> None:
    """A served epoch's advice, but its header: one request's eight prompt tokens prefilled at once, then a verified
    token and five drafts."""
    c = load("glm53-7l-fp8-b300-tp1-mtp5")
    records = [header(c, ()),
               A.Arrive(request=0, before_step=0, prompt_tokens=8, sampling=A.Sampling.GREEDY, seed=0),
               A.Boundary(boundary=0, before_step=0),
               A.Step(step=0, spans=(A.Span(request=0, start=0, length=8),), cached={}, preempted=(), launch_tokens=8,
                      accepted={}),
               A.Step(step=1, spans=(A.Span(request=0, start=8, length=6),), cached={}, preempted=(), launch_tokens=6,
                      accepted={0: 0}),
               A.Finish(request=0, after_step=1, reason="length"),
               A.Arrive(request=1, before_step=2, prompt_tokens=8, sampling=A.Sampling.GREEDY, seed=0),
               A.Close(before_step=2)]
    compiler = epoch.Compiler(DEFAULT.resolve(c, CONFIG.read_bytes()), (), 1 << 20)
    for r in records:
        compiler.feed(r)
    assert compiler.emitted().applications


def test_a_later_draft_pass_attends_to_the_keys_the_first_selected() -> None:
    """Under index_share_for_mtp_iteration a later draft pass reads the first pass's selection for its request's last
    row: an eight-token prompt's later drafts attend to positions 0 to 7, not to their own, as vLLM's page table of
    eight valid slots says."""
    attended = [p for p in prefill(8, 1).launches[0] if p.layer == 7 and p.launch.calls
                and p.launch.calls[0].definition.name == "SparseMlaAttention"]
    keys = [[c.inputs["rows"].rows[0].size[0] for c in p.launch.calls] for p in attended]
    assert keys == [list(range(1, 9)), [8], [8], [8], [8]]
    assert all(sum(o.rows.stop - o.rows.start for o in p.sources[0]["rows"]) == 8 for p in attended[1:])


def test_accepted_draft_reads_its_prefill_writer_before_decode_reuses_storage() -> None:
    """The shifted embedding reads a draft from prefill. Decode has a different call at that launch."""
    from types import SimpleNamespace as NS

    import numpy as np

    from verity_vllm.adapter import _replaying
    from verity_vllm.errors import Refused
    from verity_vllm.kernels.kernel import Argument
    from verity_vllm.replay.align import Divergence, _by_value
    from verity_vllm.replay.values import carried_outputs

    c = dataclasses.replace(load("glm53-7l-fp8-b300-tp1-mtp5"), capture_sizes=())
    dispatch = DEFAULT.resolve(c, CONFIG.read_bytes())
    requests = {0: A.Arrive(request=0, before_step=0, prompt_tokens=16, sampling=A.Sampling.GREEDY, seed=None)}
    plans, schedule = [], []
    carry = EMPTY
    for s, start, length, launched, accepted in [(0, 0, 16, 16, {}), (1, 16, 6, 8, {0: 1})]:
        record = A.Step(step=s, spans=(A.Span(request=0, start=start, length=length),), cached={}, preempted=(),
                        launch_tokens=launched, accepted=accepted)
        plan, carry = plan_step(dispatch, requests, record, 0, carry)
        plans.append(plan)
        schedule.append(NS(step=record, joining=(), finished=()))
    prefill, decode = plans
    (piece,) = carried_outputs(plans)[0]
    cid = piece.call
    out = prefill.launches[0][cid.launch].launch.calls[cid.call].outputs[piece.port]
    assert piece.port not in decode.launches[0][cid.launch].launch.calls[cid.call].outputs
    k, ids = next((k, a) for k, p in enumerate(decode.launches[0])
                  for call, src in zip(p.launch.calls, p.sources, strict=True) for port, a in call.inputs.items()
                  if isinstance(a, Argument) and a.carried and piece in src[port])

    class Engine:
        buffer = np.array([37], np.int64)

        def restore(self, *args):
            pass

        def step(self, step, joining, finished, keep):
            self.kept = keep[0]
            self.buffer[0] = 37 if step.step == 0 else 99
            return ((),)

        def read(self, rank, launch, argument, end):
            assert rank == 0 and (launch, argument, end) in self.kept
            if end:
                assert (launch, argument) == (cid.launch, out.argument)
                return self.buffer
            assert (launch, argument) == (k, ids.argument)
            return np.array([37], np.int32)

    compiler = NS(plan=plans.__getitem__, scheduled=schedule.__getitem__, opening=lambda _: NS(boundary=0, waiting=()))
    epoch_state = NS(_second=Engine(), _configuration=c, _compiler=compiler, layout=None)
    first_step, second_step = _replaying(epoch_state, NS(boundary=0), range(2), {})
    assert not first_step[3]
    _, _, engine, prior = second_step
    assert engine.buffer[0] == 99 and prior[piece].item() == 37
    _by_value(decode, 0, k, ids, range(1), (piece,), engine, prior)
    with pytest.raises(Refused, match="no earlier writer"):
        _by_value(decode, 0, k, ids, range(1), (piece,), engine, {})
    for wrong in (99, 37 + (1 << 32)):
        with pytest.raises(Divergence, match="of carried") as error:
            _by_value(decode, 0, k, ids, range(1), (piece,), engine, {piece: np.array([[wrong]], np.int64)})
        assert error.value.kind == "prior-value"


def test_piecewise_draft_decode_uses_live_requests_after_padded_first_pass() -> None:
    """V2's speculator disables piecewise graphs after draft position zero."""
    c = load("glm53-7l-fp8-b300-tp1-mtp5")
    assert 3 not in c.capture_sizes and 4 in c.capture_sizes
    dispatch = DEFAULT.resolve(c, CONFIG.read_bytes())
    requests = {i: A.Arrive(request=i, before_step=0, prompt_tokens=6, sampling=A.Sampling.GREEDY, seed=None)
                for i in range(3)}
    record = A.Step(step=0, spans=tuple(A.Span(request=i, start=0, length=6) for i in requests),
                    cached={}, preempted=(), launch_tokens=24, accepted={})
    plan, _ = plan_step(dispatch, requests, record, 0, EMPTY)
    embeddings = [p for p in plan.launches[0] if p.operation.split("+")[0] == "embedding"]
    assert [p.launch.calls[0].rows for p in embeddings] == [range(24)] * 2 + [range(3)] * 4
    for p in embeddings[2:]:
        (writer,) = p.sources[0]["token"]
        assert writer.rows == Slice(start=0, stop=3)
        assert plan.launches[0][writer.call.launch].operation == "draft_select"


@pytest.mark.parametrize(("prompt", "configuration", "model"), [
    (16, "glm53-7l-fp8-b300-tp1-mtp5", CONFIG),
    (64, "glm53-7l-fp8-b300-tp1-mtp5", CONFIG),
    (8, "glm53-fp8-b300-tp8-mtp5", CONFIG.with_name("GLM53.config.json")),
])
def test_resumed_mtp_input_is_anchored_to_earlier_emissions(tmp_path, prompt, configuration, model):
    """Replay starts after preemption. A prefix hit leaves only the sampled suffix to recompute."""
    from types import SimpleNamespace as NS

    import numpy as np

    from verity_vllm.adapter import _replaying
    from verity_vllm.errors import Refused
    from verity_vllm.kernels.kernel import Argument
    from verity_vllm.replay.align import Divergence, _by_value
    from verity_vllm.store import Layout, emitted_pairs

    c = load(configuration)
    compiler = epoch.Compiler(DEFAULT.resolve(c, model.read_bytes()), (), 1 << 32)
    compiler.feed(header(c, ()))
    compiler.feed(A.Arrive(request=0, before_step=0, prompt_tokens=prompt, sampling=A.Sampling.GREEDY, seed=None))
    compiler.feed(A.Boundary(boundary=0, before_step=0))
    prefix = 64 if prompt == 64 else 0
    for step, start, length, accepted in [(0, 0, prompt, {}), (1, prompt, 6, {0: 1}), (2, prefix, prompt + 3 - prefix, {})]:
        if step == 2:
            compiler.feed(A.Boundary(boundary=1, before_step=2))
        compiler.feed(A.Step(step=step, spans=(A.Span(request=0, start=start, length=length),),
                             cached={0: prefix} if prefix and step == 2 else {}, preempted=(),
                             launch_tokens=min(n for n in c.capture_sizes if n >= length), accepted=accepted))
    compiler.feed(A.Finish(request=0, after_step=2, reason="length"))
    compiler.feed(A.Close(before_step=3))
    plan = compiler.plan(2)
    assert len(plan.emits[0]) == 1 and "sample" in {p.operation for p in plan.launches[0]}
    layout = Layout(tmp_path)
    layout.emitted(0).parent.mkdir()
    layout.emitted(0).write_bytes(emitted_pairs(0, [11]) + emitted_pairs(1, [22, 33]) + emitted_pairs(2, [44]))
    block = compiler.replay_block(1)
    engine = NS(restore=lambda *_: None, step=lambda *_: ((),) * c.world)
    state = NS(_second=engine, _compiler=compiler, _configuration=c, layout=layout)
    ((_, _, _, prior),) = _replaying(state, block, block.steps, {})
    for rank in range(c.world):
        earlier = compiler.plan(1).rank_outputs[rank][0]
        merged = dataclasses.replace(earlier[0], rows=Slice(start=0, stop=2))
        assert prior[merged].tolist() == [[22], [33]]
        assert all(p not in prior for p in earlier[2:])
        k, arg, rows, pieces = next((k, a, call.rows, src[port]) for k, p in enumerate(plan.launches[rank])
                                   for call, src in zip(p.launch.calls, p.sources, strict=True) for port, a in call.inputs.items()
                                   if isinstance(a, Argument) and a.carried and merged in src[port])
        ids = np.array(([0] * (prompt - 1) + [11] if not prefix else []) + [22, 33, 44] + [0] * 8, dtype=np.int32)
        # The new sample 44 is written in this step. Check only the preceding carried prefix here.
        before = pieces[:pieces.index(merged) + 1]
        engine.read = lambda *_: ids
        _by_value(plan, rank, k, arg, rows, before, engine, prior)
        ids[prompt - prefix] += 1
        with pytest.raises(Divergence, match="of carried") as e:
            _by_value(plan, rank, k, arg, rows, before, engine, prior)
        assert e.value.kind == "prior-value"
    layout.emitted(0).write_bytes(emitted_pairs(0, [11]) + emitted_pairs(1, [22]))
    with pytest.raises(Refused, match="values-unavailable"):
        list(_replaying(state, block, block.steps, {}))


@pytest.mark.parametrize("prompt", [62, 65])
def test_padded_prefix_hit_has_zero_drafts_instead_of_old_proposals(prompt):
    """The V2 runner clears drafts on add, including a resume one token past a KV page."""
    c = load("glm53-7l-fp8-b300-tp1-mtp5")
    dispatch = DEFAULT.resolve(c, CONFIG.read_bytes())
    requests = {0: A.Arrive(request=0, before_step=0, prompt_tokens=prompt, sampling=A.Sampling.GREEDY, seed=None)}
    carry = EMPTY
    if prompt == 62:
        for step, start, size in [(0, 0, 62), (1, 62, 6), (2, 63, 6)]:
            scheduled = A.Step(step=step, spans=(A.Span(request=0, start=start, length=size),),
                               launch_tokens=64 if not step else 6, accepted={0: 0} if step else {},
                               cached={}, preempted=())
            _, carry = plan_step(dispatch, requests, scheduled, 0, carry)
        carry = dataclasses.replace(carry, caches=EMPTY.caches)
    padded = A.Step(step=3, spans=(A.Span(request=0, start=64, length=6),), launch_tokens=6,
                    accepted={0: 0}, cached={0: 64}, preempted=())
    plan, after = plan_step(dispatch, requests, padded, 1, carry)
    embedding = next(p for p in plan.launches[0] if p.operation.startswith("embedding"))
    assert embedding.sources[0]["token"][1:] == (Constant(words=(0,) * 5, bits=32),)
    assert after.sampled_through[0] == 65 and len(plan.emits[0]) == 6
    assert "accept" in {p.operation for p in plan.launches[0]}


def test_padded_draft_validation_and_shifted_value():
    """Even an accepted zero must match the shifted draft input, including the high bits."""
    from types import SimpleNamespace

    import numpy as np

    from verity_vllm.errors import Refused
    from verity_vllm.kernels.kernel import Argument
    from verity_vllm.replay.align import Divergence, _by_value

    c = load("glm53-7l-fp8-b300-tp1-mtp5")
    dispatch = DEFAULT.resolve(c, CONFIG.read_bytes())
    requests = {0: A.Arrive(request=0, before_step=0, prompt_tokens=65, sampling=A.Sampling.GREEDY, seed=None)}
    span = A.Span(request=0, start=64, length=6)
    record = A.Step(step=0, spans=(span,), launch_tokens=6, accepted={0: 1}, cached={0: 64}, preempted=())
    for malformed in (dataclasses.replace(span, length=5), dataclasses.replace(span, start=63)):
        with pytest.raises(Refused, match="invalid padded verification"):
            plan_step(dispatch, requests, dataclasses.replace(record, spans=(malformed,), cached={0: malformed.start}),
                      0, EMPTY)
    plan, after = plan_step(dispatch, requests, record, 0, EMPTY)
    assert after.sampled_through[0] == 66
    k, arg, rows, pieces = next((k, a, call.rows, src[port]) for k, p in enumerate(plan.launches[0])
                               for call, src in zip(p.launch.calls, p.sources, strict=True) for port, a in call.inputs.items()
                               if isinstance(a, Argument) and a.carried and isinstance(src[port][0], Constant))
    assert pieces[0] == Constant(words=(0,), bits=32)
    ids = np.zeros(6, dtype=np.int64)
    reader = SimpleNamespace(read=lambda *_: ids)
    _by_value(plan, 0, k, arg, rows, pieces[:1], reader)
    for bad in (1, 1 << 32):
        ids[0] = bad
        with pytest.raises(Divergence, match="expected zero draft placeholders"):
            _by_value(plan, 0, k, arg, rows, pieces[:1], reader)
