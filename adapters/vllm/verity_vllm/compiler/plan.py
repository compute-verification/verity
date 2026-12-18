"""One step's advice to the ordered launches each rank's engine must make: the one prediction the circuit and the
replay both read."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import NoReturn

from ..advice import Arrive, Sampling, Span, Step
from ..errors import Refused
from ..kernels.dispatch import Dispatch, activation
from ..kernels.kernel import (
    Arg,
    Call,
    Columns,
    Held,
    Launch,
    Operand,
    Operation,
    Parameter,
    Rows,
    Shape,
    Wired,
    indexes,
)
from ..model.describe import MLP, Attention, Layer, Model, MoE, SparseMLA
from ..model.weights import Region, ScaleLayout, parameter, regions


@dataclass(frozen=True, kw_only=True)
class CallId:
    """Call ``call`` of launch ``launch`` of rank ``rank``'s plan of step ``step``: a call's identity in its epoch."""

    step: int
    rank: int
    launch: int
    call: int


@dataclass(frozen=True, kw_only=True)
class Slice:
    """Rows ``start`` to ``stop`` of a value, a row being one token's or one position's; ``stop`` is exclusive."""

    start: int
    stop: int


@dataclass(frozen=True, kw_only=True)
class Output:
    """Output port ``port`` of call ``call``, whole or its ``rows`` and ``columns``; the call may be another rank's or
    an earlier step's."""

    call: CallId
    port: str
    rows: Slice | None
    columns: Columns | None


@dataclass(frozen=True, kw_only=True)
class Weights:
    """The registered weights' region named ``region`` (`model.weights.Region.name`), whole or its ``rows`` (a
    table's, such as the rotary table's rows at the positions read)."""

    region: str
    rows: Slice | None


@dataclass(frozen=True, kw_only=True)
class Tokens:
    """Prompt positions ``rows`` of request ``request``: a certified input."""

    request: int
    rows: Slice


@dataclass(frozen=True, kw_only=True)
class Carried:
    """Positions ``rows`` of request ``request``'s cache ``cache`` at layer ``layer`` on rank ``rank``, as the KV state
    copied out at the replay block's boundary holds them."""

    cache: str
    rank: int
    layer: int
    request: int
    rows: Slice


@dataclass(frozen=True, kw_only=True)
class Constant:
    """A value the advice fixes (positions, slot indices, padding): ``words`` of ``bits`` bits each."""

    words: tuple[int, ...]
    bits: int


@dataclass(frozen=True, kw_only=True)
class Advised:
    """``rows`` rows no operation computed, which hold what the engine left there (a launch's padding): advice at the
    reading port's row width."""

    rows: int


Source = Output | Weights | Tokens | Carried | Constant | Advised
"""Where one piece of an input port's value comes from."""


@dataclass(frozen=True, kw_only=True)
class Planned:
    """One launch of the plan: the kernel's ``launch``, made for ``operation`` at ``layer`` (None outside the layers),
    and ``sources[i]`` where each input port of its call ``i`` comes from, the pieces concatenated by rows in order."""

    launch: Launch
    operation: Operation
    layer: int | None
    sources: tuple[Mapping[str, tuple[Source, ...]], ...]


@dataclass(frozen=True, kw_only=True)
class StepPlan:
    """Step ``step``'s launches, ``launches[rank]`` in the order that rank's engine makes them, in replay block
    ``replay_block``; ``emits[request]`` are the target's tokens at that request's logits rows, of which the step emits
    the first ``accepted`` + 1."""

    step: int
    replay_block: int
    launches: tuple[tuple[Planned, ...], ...]
    emits: Mapping[int, tuple[Output, ...]]


@dataclass(frozen=True, kw_only=True)
class Carry:
    """What one step leaves the next: ``tokens[(rank, request)][position]`` each generated input token, and
    ``caches[(rank, layer, cache, request)][position]`` each cache row written since the replay block began; a cache
    row not held here is `Carried`."""

    tokens: Mapping[tuple[int, int], Mapping[int, Source]]
    caches: Mapping[tuple[int, int, str, int], Mapping[int, Source]]


EMPTY = Carry(tokens=MappingProxyType({}), caches=MappingProxyType({}))

BF16 = "bfloat16"
POSITION_BITS = 64


# The layer programs: what each layer kind computes, in vLLM's order, as operations on named values of the pass.

@dataclass(frozen=True, kw_only=True)
class Read:
    """The pass's value ``key``, or its ``columns``."""

    key: str
    columns: Columns | None


@dataclass(frozen=True, kw_only=True)
class Gathered:
    """The value ``key`` of every rank, in rank order."""

    key: str


@dataclass(frozen=True, kw_only=True)
class Cache:
    """The layer's cache ``name``: read, every position of each row's request up to the row's; written, the rows'."""

    name: str


@dataclass(frozen=True, kw_only=True)
class Op:
    """One operation of a pass at vLLM's module ``module``: the kernel for (``operation``, ``format``) computes it,
    reading each operand from ``reads`` and binding each output operand it names to ``writes``."""

    operation: Operation
    module: str
    format: str
    features: tuple[int, int]
    layer: int | None
    reads: Mapping[str, Read | Gathered | Cache]
    writes: Mapping[str, str | Cache]


def _at(layer: int | None) -> Callable[..., Op]:
    """``Op`` at ``layer``, positionally: operation, module, format, features, reads, writes."""
    def op(operation: Operation, module: str, fmt: str, features: tuple[int, int],
           reads: Mapping[str, Read | Gathered | Cache], writes: Mapping[str, str | Cache]) -> Op:
        return Op(operation=operation, module=module, format=fmt, features=features, layer=layer, reads=reads,
                  writes=writes)
    return op


def _r(key: str, columns: Columns | None = None) -> Read:
    return Read(key=key, columns=columns)


def _cols(offset: int, width: int, stride: int = 0, count: int = 1) -> Columns:
    return Columns(offset=offset, width=width, stride=stride or width, count=count)


def _module(model: Model, role: str, layer: int | None = None) -> str:
    """The module holding the parameter of ``role``: the model's own, or decoder layer ``layer``'s."""
    return parameter(model, role, layer).removesuffix(".weight").removesuffix(".")


def _no_program(what: str) -> NoReturn:
    raise Refused("no-program", f"the plan has no program for {what}")


def _embedding(model: Model, out: str) -> list[Op]:
    if model.embed_scale:
        _no_program("an embedding scaled by sqrt(hidden)")
    m = _module(model, "embed")
    ops = [Op(operation=Operation.EMBEDDING, module=m, format=BF16, features=(model.vocab_rows, model.hidden),
              layer=None, reads={"tokens": _r("tokens")}, writes={"y": out})]
    if model.world > 1:
        ops.append(Op(operation=Operation.ALL_REDUCE, module=m, format=BF16, features=(model.hidden, model.hidden),
                      layer=None, reads={"x": Gathered(key=out)}, writes={"y": out}))
    return ops


def _summed(model: Model, block: Attention | SparseMLA | MLP | MoE, module: str, layer: int, out: str) -> list[Op]:
    """The sum across the ranks of a block that makes it itself, of its output ``out``, at its module ``module``."""
    if not (block.reduces and model.world > 1):
        return []
    return [Op(operation=Operation.ALL_REDUCE, module=module, format=BF16, features=(model.hidden, model.hidden),
               layer=layer, reads={"x": Gathered(key=out)}, writes={"y": out})]


def _norm(model: Model, module: str, layer: int | None, x: str | None, summed: bool) -> Op:
    """The norm before a block: of the residual stream alone where ``x`` is None, else of ``x`` added into it, summed
    across the ranks here unless ``summed``."""
    if model.norm != "rms":
        _no_program(f"a {model.norm} norm")
    h = (model.hidden, model.hidden)
    if x is None:
        return Op(operation=Operation.RMSNORM, module=module, format=BF16, features=h, layer=layer,
                  reads={"x": _r("hidden")}, writes={"y": "x"})
    if model.world > 1 and not summed:
        return Op(operation=Operation.ALL_REDUCE_RMSNORM, module=module, format=BF16, features=h, layer=layer,
                  reads={"x": Gathered(key=x), "residual": _r("hidden")}, writes={"y": "x", "residual": "hidden"})
    return Op(operation=Operation.ADD_RMSNORM, module=module, format=BF16, features=h, layer=layer,
              reads={"x": _r(x), "residual": _r("hidden")}, writes={"y": "x", "residual": "hidden"})


def _sparse_mla(model: Model, a: SparseMLA, p: str, layer: int, kv: str, index: bool) -> list[Op]:
    """Multi-head latent attention over the keys its indexer selects; ``index`` is False where the layer reads the
    selection an earlier layer or pass made. The norms, the cache writes and the query's rope are the launch groups the
    card fuses them into."""
    wf, H, ID, IH = model.weights.format, model.hidden, a.indexer.dim, a.indexer.heads
    QL, W, NOPE, R, NH = a.q_latent, a.kv_latent + a.rope, a.nope, a.rope, a.heads

    op = _at(layer)
    rope = _r("rope")
    ops = [op(Operation.LINEAR, f"{p}.fused_qkv_a_proj", wf, (H, QL + W), {"x": _r("x")}, {"y": "qkv"})]
    norm_reads: dict[str, Read | Gathered | Cache] = {"qkv": _r("qkv"), "rope": rope}
    norm_writes: dict[str, str | Cache] = {"qa": "qa", "latent": "latent", "kv": Cache(name="kv")}
    query_reads: dict[str, Read | Gathered | Cache] = {"ql": _r("ql"), "q": _r("q"), "rope": rope}
    query_writes: dict[str, str | Cache] = {"mq": "mq"}
    if index:
        ops.append(op(Operation.LINEAR, f"{p}.indexer.wk_weights_proj", BF16, (H, ID + IH), {"x": _r("x")},
                      {"y": "wk"}))
        norm_reads["wk"] = _r("wk")
        norm_writes["keys"] = Cache(name="indexer")
        query_reads |= {"iq": _r("iq"), "wk": _r("wk")}
        query_writes |= {"iq_fp8": "iq_fp8", "iw": "iw"}
    ops += [op(Operation.NORM_ROPE, p, kv, (QL + W, QL + W), norm_reads, norm_writes),
            op(Operation.LINEAR, f"{p}.q_b_proj", wf, (QL, NH * (NOPE + R)), {"x": _r("qa")}, {"y": "q"}),
            op(Operation.BATCHED_LINEAR, p, BF16, (NH * NOPE, NH * a.kv_latent),
               {"x": _r("q", _cols(0, NOPE, NOPE + R, NH))}, {"y": "ql"})]
    if index:
        ops.append(op(Operation.LINEAR, f"{p}.indexer.wq_b", wf, (QL, IH * ID), {"x": _r("qa")}, {"y": "iq"}))
    ops.append(op(Operation.QUERY, p, kv, (NH * W, NH * W), query_reads, query_writes))
    if index:
        ops.append(op(Operation.INDEXER, f"{p}.indexer", kv, (IH * ID, a.indexer.topk),
                      {"iq_fp8": _r("iq_fp8"), "iw": _r("iw"), "positions": _r("positions"),
                       "keys": Cache(name="indexer")}, {"selection": "selection"}))
    ops += [op(Operation.SPARSE_MLA, p, kv, (NH * W, NH * a.v_head),
               {"q": _r("q"), "mq": _r("mq"), "kv": Cache(name="kv"), "latent": _r("latent"),
                "selection": _r("selection"), "rope": rope}, {"o": "o"}),
            op(Operation.LINEAR, f"{p}.o_proj", wf, (NH * a.v_head, H), {"x": _r("o")}, {"y": "attn"})]
    return ops + _summed(model, a, f"{p}.o_proj", layer, "attn")


def _attention(model: Model, a: Attention, p: str, layer: int, kv: str) -> list[Op]:
    """Grouped-query attention; its kernels read the window, the cap and the scale from the layer."""
    wf, H, D = model.weights.format, model.hidden, a.head_dim
    if a.bias or a.out_bias:
        _no_program(f"{p}: biased attention projections")
    if a.qk_norm == "head" or (a.qk_norm == "all" and model.world > 1):
        _no_program(f"{p}: a {'per-head' if a.qk_norm == 'head' else 'gathered'} query and key norm")
    q, k, v = _cols(0, a.heads * D), _cols(a.heads * D, a.kv_heads * D), _cols((a.heads + a.kv_heads) * D,
                                                                                a.kv_heads * D)

    op = _at(layer)
    ops = [op(Operation.LINEAR, f"{p}.qkv_proj", wf, (H, (a.heads + 2 * a.kv_heads) * D), {"x": _r("x")},
              {"y": "qkv"})]
    qr, kr = _r("qkv", q), _r("qkv", k)
    if a.qk_norm != "none":
        width = D if a.qk_norm == "head" else None
        ops += [op(Operation.RMSNORM, f"{p}.q_norm", BF16, (width or a.heads * D,) * 2, {"x": qr}, {"y": "qn"}),
                op(Operation.RMSNORM, f"{p}.k_norm", BF16, (width or a.kv_heads * D,) * 2, {"x": kr}, {"y": "kn"})]
        qr, kr = _r("qn"), _r("kn")
    ops += [op(Operation.ROPE, f"{p}.rotary_emb", BF16, (a.heads * D, a.kv_heads * D),
               {"q": qr, "k": kr, "rope": _r("rope")}, {"q": "qr", "k": "kr"}),
            op(Operation.ATTENTION, f"{p}.attn", kv, (a.heads * D, a.heads * D),
               {"q": _r("qr"), "k": _r("kr"), "v": _r("qkv", v), "kv": Cache(name="kv")},
               {"o": "o", "kv": Cache(name="kv")}),
            op(Operation.LINEAR, f"{p}.o_proj", wf, (a.heads * D, H), {"x": _r("o")}, {"y": "attn"})]
    return ops + _summed(model, a, f"{p}.o_proj", layer, "attn")


def _ffn(model: Model, f: MLP | MoE, p: str, layer: int) -> list[Op]:
    """The block after attention. An MoE's order is vLLM's with the shared experts on the main stream: the gate, the
    shared experts, the routed experts (their selection first), their sum, and the sum across ranks where the block
    makes it."""
    wf, H = model.weights.format, model.hidden

    op = _at(layer)
    if isinstance(f, MLP):
        if not f.gated or f.bias:
            _no_program(f"{p}: an {'ungated' if not f.gated else 'biased'} MLP")
        return [op(Operation.LINEAR, f"{p}.gate_up_proj", wf, (H, 2 * f.width), {"x": _r("x")}, {"y": "gu"}),
                op(Operation.ACTIVATION, f"{p}.act_fn", activation(f), (2 * f.width, f.width), {"x": _r("gu")},
                   {"y": "m"}),
                op(Operation.LINEAR, f"{p}.down_proj", wf, (f.width, H), {"x": _r("m")}, {"y": "ffn"}),
                *_summed(model, f, f"{p}.down_proj", layer, "ffn")]
    reduced = f.reduces and model.world > 1
    if f.shared and reduced:
        raise Refused("no-kernel", f"{p}: shared experts in a block that sums across ranks itself")
    ops = [op(Operation.ROUTER, f"{p}.gate", BF16, (H, f.experts), {"x": _r("x")}, {"y": "router"})]
    if f.shared:
        ops.append(op(Operation.SHARED_EXPERTS, f"{p}.shared_experts", wf, (H, H), {"x": _r("x")}, {"y": "shared"}))
    ops.append(op(Operation.ROUTED_EXPERTS, p, wf, (H, H), {"x": _r("x"), "router": _r("router")},
                  {"y": "routed" if f.shared or reduced else "ffn"}))
    if f.shared:
        ops.append(op(Operation.ADD, p, BF16, (H, H), {"a": _r("shared"), "b": _r("routed")}, {"y": "ffn"}))
    if reduced:
        ops.append(op(Operation.ALL_REDUCE, p, BF16, (H, H), {"x": Gathered(key="routed")}, {"y": "ffn"}))
    return ops


def _layer(model: Model, layer: Layer, index: int, p: str, kv: str, first: bool, draft_pass: int) -> list[Op]:
    """Decoder layer ``index`` at vLLM's module ``p`` in pass ``draft_pass``; ``first`` where the residual stream
    enters it unnormalized."""
    if layer.norms != 2 or layer.parallel:
        raise Refused("no-program", f"{p}: the plan has no program for a layer with {layer.norms} norms"
                                    f"{' and parallel blocks' if layer.parallel else ''}")
    ops = [_norm(model, f"{p}.input_layernorm", index, None if first else "ffn",
                 not first and model.layers[index - 1].ffn.reduces)]
    a = layer.attention
    if isinstance(a, SparseMLA):
        ops += _sparse_mla(model, a, f"{p}.self_attn", index, kv, indexes(layer, draft_pass))
    else:
        ops += _attention(model, a, f"{p}.self_attn", index, kv)
    ops.append(_norm(model, f"{p}.post_attention_layernorm", index, "attn", a.reduces))
    return ops + _ffn(model, layer.ffn, f"{p}.mlp", index)


def _head(model: Model, operation: Operation, fmt: str) -> list[Op]:
    """The logits of the pass's rows, gathered across the ranks and cut to the vocabulary, and ``operation`` choosing
    a token from each; verification also reads each row's input token, the draft it verifies."""
    if model.logit_softcap is not None:
        _no_program("capped logits")
    V = model.vocab_rows
    ops = [Op(operation=Operation.LOGITS, module=_module(model, "embed" if model.tied_embeddings else "lm_head"),
              format=BF16, features=(model.hidden, V), layer=None, reads={"x": _r("x")}, writes={"y": "logits"})]
    if model.world > 1:
        ops.append(Op(operation=Operation.ALL_GATHER, module=_module(model, "lm_head"), format=BF16,
                      features=(V, V * model.world),
                      layer=None, reads={"x": Gathered(key="logits")}, writes={"y": "logits"}))
    cut = None if V * model.world == model.vocab else _cols(0, model.vocab)
    reads: dict[str, Read | Gathered | Cache] = {"logits": _r("logits", cut), "seeds": _r("seeds"),
                                                 "positions": _r("positions")}
    if operation is Operation.ACCEPT:
        reads["drafts"] = _r("tokens")
    return ops + [Op(operation=operation, module="sampler", format=fmt, features=(model.vocab, 1), layer=None,
                     reads=reads, writes={"tokens": "tokens"})]


def target_program(model: Model, kv: str) -> list[Op]:
    """The target model's pass up to its final norm: the embedding and every layer."""
    ops = _embedding(model, "hidden")
    for i, layer in enumerate(model.layers):
        ops += _layer(model, layer, i, _module(model, "layer", i), kv, i == 0, 0)
    return ops + [_norm(model, _module(model, "norm"), None, "ffn", model.layers[-1].ffn.reduces)]


def draft_program(model: Model, kv: str, draft_pass: int) -> list[Op]:
    """A draft pass up to its final norm: the drafting layer reads the token embedding beside the previous pass's
    final hidden state ``previous``; a later pass reads the first pass's key selection."""
    if model.draft is None:
        raise Refused("undescribed-model", "a drafting configuration on a model with no drafting layer")
    n = len(model.layers)
    p, H = parameter(model, "enorm", n).removesuffix(".enorm.weight"), model.hidden
    ops = _embedding(model, "embedded")
    ops += [Op(operation=Operation.DRAFT_NORM, module=p, format=BF16, features=(2 * H, 2 * H), layer=n,
               reads={"e": _r("embedded"), "h": _r("previous"), "positions": _r("positions")}, writes={"y": "eh"}),
            Op(operation=Operation.LINEAR, module=f"{p}.eh_proj", format=BF16, features=(2 * H, H), layer=n,
               reads={"x": _r("eh")}, writes={"y": "hidden"})]
    block = parameter(model, "draft.ln1", n).removesuffix(".input_layernorm.weight")
    ops += _layer(model, model.draft, n, block, kv, True, draft_pass)
    return ops + [_norm(model, _module(model, "head_norm", n), n, "ffn", model.draft.ffn.reduces)]


# Planning a step: each rank runs the programs over the step's passes, asking each operation's kernel for its launches
# and wiring every input port of every call to where its value comes from.

Row = tuple[int, int] | None
"""A launch row: (request, position), or None for padding."""
Value = list[Source | None] | Output
"""A pass's value: one source a launch row (None where no call computed it), or one whole output."""


def plan_step(dispatch: Dispatch, models: Sequence[Model], requests: Mapping[int, Arrive], step: Step,
              replay_block: int, carry: Carry) -> tuple[StepPlan, Carry]:
    """The plan of ``step``, ``models`` one a rank and ``requests`` every request open in it: the target pass at the
    step's launch, its head, and with drafting each draft pass; and what it leaves the next step. Refused
    ``advice-malformed`` for a span of a request not open, a span past the launch, an input token never generated or
    a verifying span without its accepted count."""
    c = dispatch.configuration
    rows: list[Row] = []
    for s in step.spans:
        if s.request not in requests or s.length < 1:
            raise Refused("advice-malformed", f"step {step.step}: a span of request {s.request}, which is not open")
        rows += [(s.request, s.start + j) for j in range(s.length)]
    if len(rows) > step.launch_tokens:
        raise Refused("advice-malformed", f"step {step.step}: {len(rows)} tokens launched at {step.launch_tokens}")
    rows += [None] * (step.launch_tokens - len(rows))
    head, cont = _heads(c.drafting is not None, requests, step)
    verifies = c.drafting is not None and any(s.start >= requests[s.request].prompt_tokens for s in step.spans)
    fmt = "greedy" if all(requests[s.request].sampling is Sampling.GREEDY for s in step.spans) else "seeded"
    tokens = {k: dict(v) for k, v in carry.tokens.items()}
    caches = {k: dict(v) for k, v in carry.caches.items()}
    planned: list[tuple[Planned, ...]] = []
    emits: dict[int, tuple[Output, ...]] = {}
    for rank, model in enumerate(models):
        p = _Rank(dispatch, model, step.step, rank, caches)
        env = p.inputs(rows, requests, tokens)
        p.run(target_program(model, c.kv_cache_dtype), env, rows, step.spans, 0)
        final = env["x"]
        h = p.select(env, head)
        p.run(_head(model, Operation.ACCEPT if verifies else Operation.SAMPLE, fmt), h, [rows[i] for i in head],
              _spans(rows, head), 0)
        sampled = h["tokens"]
        assert isinstance(sampled, list)
        for j, i in enumerate(head):
            row = rows[i]
            assert row is not None
            request, position = row
            if position <= cont[request][1] and position + 1 >= requests[request].prompt_tokens:
                tokens.setdefault((rank, request), {})[position + 1] = _one(sampled[j])
            if rank == 0:
                emits[request] = (*emits.get(request, ()), _one(sampled[j]))
        if c.drafting is not None:
            p.draft(c.drafting.tokens, rows, requests, env, final, cont, tokens, c.capture_sizes)
        planned.append(tuple(p.planned))
    if len({len(x) for x in planned}) > 1:
        raise Refused("unstatable-wiring", f"step {step.step}: the ranks' kernels predict different launch counts")
    plan = StepPlan(step=step.step, replay_block=replay_block, launches=tuple(planned), emits=MappingProxyType(emits))
    return plan, Carry(tokens=MappingProxyType({k: MappingProxyType(v) for k, v in tokens.items()}),
                       caches=MappingProxyType({k: MappingProxyType(v) for k, v in caches.items()}))


def _heads(drafting: bool, requests: Mapping[int, Arrive], step: Step) -> tuple[list[int], dict[int, tuple[int, int]]]:
    """The launch rows the head computes logits at, and each request's continuing row and position: the row whose
    sampled token is the request's next input."""
    head: list[int] = []
    cont: dict[int, tuple[int, int]] = {}
    i = 0
    for s in step.spans:
        verifies = drafting and s.start >= requests[s.request].prompt_tokens
        if verifies:
            accepted = step.accepted.get(s.request)
            if accepted is None or accepted >= s.length:
                raise Refused("advice-malformed", f"step {step.step}: request {s.request}'s accepted drafts")
            head += range(i, i + s.length)
            cont[s.request] = (i + accepted, s.start + accepted)
        else:
            head.append(i + s.length - 1)
            cont[s.request] = (i + s.length - 1, s.start + s.length - 1)
        i += s.length
    return head, cont


def _spans(rows: Sequence[Row], indices: Sequence[int]) -> tuple[Span, ...]:
    out: list[Span] = []
    for i in indices:
        row = rows[i]
        if row is None:
            continue
        if out and out[-1].request == row[0] and out[-1].start + out[-1].length == row[1]:
            out[-1] = replace(out[-1], length=out[-1].length + 1)
        else:
            out.append(Span(request=row[0], start=row[1], length=1))
    return tuple(out)


def _one(source: Source | None) -> Output:
    assert isinstance(source, Output)
    return source


class _Rank:
    """One rank's planning of one step: its launches so far and the caches every rank's planning updates."""

    def __init__(self, dispatch: Dispatch, model: Model, step: int, rank: int,
                 caches: dict[tuple[int, int, str, int], dict[int, Source]]) -> None:
        self.dispatch, self.model, self.step, self.rank, self.caches = dispatch, model, step, rank, caches
        self.planned: list[Planned] = []
        self.regions = {r.parameter: r.name for r in regions(model, scales(dispatch, model))}
        self.rope = self.regions[parameter(model, "cos_sin", None)]

    def inputs(self, rows: Sequence[Row], requests: Mapping[int, Arrive],
               tokens: Mapping[tuple[int, int], Mapping[int, Source]]) -> dict[str, Value]:
        """The target pass's tokens, positions and seeds, one a launch row."""
        def token(row: Row) -> Source:
            if row is None:
                return Advised(rows=1)
            request, position = row
            if position < requests[request].prompt_tokens:
                return Tokens(request=request, rows=Slice(start=position, stop=position + 1))
            got = tokens.get((self.rank, request), {}).get(position)
            if got is None:
                raise Refused("advice-malformed", f"step {self.step}: request {request}'s position {position} was "
                                                  "never generated")
            return got
        def seed(request: Arrive) -> int:
            if request.sampling is Sampling.GREEDY:
                return 0  # a greedy sampler reads no seed
            assert request.seed is not None  # Arrive refuses a sampling request without one
            return request.seed

        seeds: list[Source | None] = [Advised(rows=1) if r is None else
                                      Constant(words=(seed(requests[r[0]]),), bits=POSITION_BITS) for r in rows]
        return {"tokens": [token(r) for r in rows], "seeds": seeds, **self.positions(rows)}

    def positions(self, rows: Sequence[Row]) -> dict[str, Value]:
        """Each row's position, and the rotary table's row at it."""
        return {"positions": [Advised(rows=1) if r is None else Constant(words=(r[1],), bits=POSITION_BITS)
                              for r in rows],
                "rope": [Advised(rows=1) if r is None else
                         Weights(region=self.rope, rows=Slice(start=r[1], stop=r[1] + 1)) for r in rows]}

    def draft(self, passes: int, rows: Sequence[Row], requests: Mapping[int, Arrive], target: dict[str, Value],
              final: Value, cont: Mapping[int, tuple[int, int]], tokens: dict[tuple[int, int], dict[int, Source]],
              capture_sizes: Sequence[int]) -> None:
        """The draft passes: the first over the target's rows, each a token later than the target's, the continuing
        row's being the next token (the next prompt token in a prefill chunk before the last), and the rows past it,
        which vLLM writes neither token nor position of, holding what the buffers held; the later passes over one
        row a request continuing from the one before."""
        kv, model = self.dispatch.configuration.kv_cache_dtype, self.model
        given = target["tokens"]
        assert isinstance(given, list)
        at = {i: request for request, (i, _) in cont.items()}
        stale = {i for i, r in enumerate(rows) if r is not None and r[1] > cont[r[0]][1]}

        def shift(i: int, r: Row) -> Source | None:
            if r is None or i in stale:
                return Advised(rows=1)
            request, position = r
            if at.get(i) != request:
                return given[i + 1]
            if position + 1 < requests[request].prompt_tokens:
                return Tokens(request=request, rows=Slice(start=position + 1, stop=position + 2))
            return tokens[(self.rank, request)][position + 1]

        def kept(key: str) -> Value:
            v = target[key]
            assert isinstance(v, list)
            return [Advised(rows=1) if i in stale else x for i, x in enumerate(v)]

        env: dict[str, Value] = {"tokens": [shift(i, r) for i, r in enumerate(rows)], "positions": kept("positions"),
                                 "rope": kept("rope"), "seeds": target["seeds"], "previous": final}
        order = list(cont)
        heads = [cont[r][0] for r in order]
        current = list(rows)
        for k in range(passes):
            self.run(draft_program(model, kv, k + 1), env, current, _spans(current, range(len(current))),
                     k + 1)
            h = self.select(env, heads)
            self.run(_head(model, Operation.DRAFT_SELECT, "greedy"), h, [current[i] for i in heads],
                     _spans(current, heads), k + 1)
            drafted = h["tokens"]
            assert isinstance(drafted, list)
            for j, r in enumerate(order):
                tokens.setdefault((self.rank, r), {})[cont[r][1] + 2 + k] = _one(drafted[j])
            launch = min((n for n in capture_sizes if n >= len(order)), default=len(order))
            current = [(r, cont[r][1] + 1 + k) for r in order] + [None] * (launch - len(order))
            pad = len(current) - len(order)
            nxt = {"tokens": drafted, "seeds": _pick(env["seeds"], heads), "previous": _pick(h["x"], range(len(order)))}
            if "selection" in env:
                nxt["selection"] = _pick(env["selection"], heads)
            env = {key: _padded(v, pad) for key, v in nxt.items()} | self.positions(current)
            heads = list(range(len(order)))

    def select(self, env: Mapping[str, Value], indices: Sequence[int]) -> dict[str, Value]:
        return {k: v if isinstance(v, Output) else _pick(v, indices) for k, v in env.items()}

    def run(self, program: Sequence[Op], env: dict[str, Value], rows: Sequence[Row], spans: tuple[Span, ...],
            draft_pass: int) -> None:
        """Plan ``program`` over the launch ``rows``, binding what each operation writes into ``env``."""
        for op in program:
            shape = Shape(layer=op.layer, spans=spans, launch_tokens=len(rows), draft_pass=draft_pass,
                          module=op.module, features=op.features)
            kernel = self.dispatch.kernel(op.operation, op.format)
            base, written = len(self.planned), dict[str, Value]()
            for li, launch in enumerate(kernel.launches(shape, self.model, self.dispatch.configuration)):
                sources = []
                for ci, call in enumerate(launch.calls):
                    who = CallId(step=self.step, rank=self.rank, launch=base + li, call=ci)
                    sources.append(MappingProxyType({port: self.source(op, call, arg, env, rows, base)
                                                     for port, arg in call.inputs.items()}))
                    for port, out in call.outputs.items():
                        if isinstance(out.holds, Operand) and out.holds.name in op.writes:
                            self.bind(op, op.writes[out.holds.name], who, port, call, out, rows, written)
                self.planned.append(Planned(launch=launch, operation=op.operation, layer=op.layer,
                                            sources=tuple(sources)))
            env.update(written)

    def source(self, op: Op, call: Call, arg: Arg | Wired, env: Mapping[str, Value], rows: Sequence[Row],
               base: int) -> tuple[Source, ...]:
        if isinstance(arg, Wired):
            who = CallId(step=self.step, rank=self.rank, launch=base + arg.launch, call=arg.call)
            return (Output(call=who, port=arg.port, rows=None, columns=None),)
        if isinstance(arg.holds, Parameter):
            name = f"{op.module}.{arg.holds.name}"
            if name not in self.regions:
                raise Refused("unmapped-parameter", name)
            return (Weights(region=self.regions[name], rows=None),)
        read = op.reads.get(arg.holds.name)
        if read is None:
            raise Refused("no-kernel", f"{op.module}: the kernel reads {arg.holds.name!r}, which "
                                       f"{op.operation.value} does not have")
        span = call.rows if call.rows is not None else range(len(rows))
        if isinstance(read, Cache):
            ends: dict[int, int] = {}
            for row in (rows[i] for i in span):
                if row is not None:
                    request, position = row
                    ends[request] = max(ends.get(request, 0), position + 1)
            return tuple(x for request, end in ends.items() for x in self.cache(op, read.name, request, end))
        own = self.value(op, read.key, _within(None if isinstance(read, Gathered) else read.columns, arg.holds.columns,
                                               op), env, rows, span)
        if isinstance(read, Read):
            return own
        return tuple(replace(x, call=replace(x.call, rank=r)) if isinstance(x, Output) else x
                     for r in range(self.model.world) for x in own)

    def value(self, op: Op, key: str, columns: Columns | None, env: Mapping[str, Value], rows: Sequence[Row],
              span: range) -> tuple[Source, ...]:
        """``key`` at the rows ``span``; a padding row no call computed holds what the engine left there."""
        v = env.get(key)
        if v is None:
            raise Refused("unstatable-wiring", f"step {self.step}: {op.module} reads {key!r}, which no operation of "
                                               "the pass computed")
        if isinstance(v, Output):
            return (replace(v, columns=columns),)
        pieces = [Advised(rows=1) if v[i] is None and rows[i] is None else v[i] for i in span]
        if any(x is None for x in pieces):
            raise Refused("unstatable-wiring", f"step {self.step}: {op.module} reads rows of {key!r} no call computed")
        return tuple(_merge([replace(x, columns=columns) if isinstance(x, Output) else x for x in pieces if x is not None]))

    def cache(self, op: Op, name: str, request: int, end: int) -> list[Source]:
        assert op.layer is not None
        held = self.caches.get((self.rank, op.layer, name, request), {})
        out: list[Source] = []
        start = 0
        for position in sorted(p for p in held if p < end):
            if position > start:
                out.append(Carried(cache=name, rank=self.rank, layer=op.layer, request=request,
                                   rows=Slice(start=start, stop=position)))
            out.append(held[position])
            start = position + 1
        if start < end:
            out.append(Carried(cache=name, rank=self.rank, layer=op.layer, request=request,
                               rows=Slice(start=start, stop=end)))
        return _merge(out)

    def bind(self, op: Op, target: str | Cache, who: CallId, port: str, call: Call, out: Arg, rows: Sequence[Row],
             written: dict[str, Value]) -> None:
        """Bind output ``port`` of call ``who``: into a cache at once, since a later call of the same operation may
        read it; into the pass's values once the operation is planned."""
        first = call.rows.start if call.rows is not None else 0
        span = call.rows if call.rows is not None else range(len(rows))
        if isinstance(target, Cache):
            assert op.layer is not None
            for i in span:
                row = rows[i]
                if row is not None:
                    request, position = row
                    self.caches.setdefault((self.rank, op.layer, target.name, request), {})[position] = Output(
                        call=who, port=port, rows=Slice(start=i - first, stop=i - first + 1), columns=None)
            return
        if out.rows is not Rows.PER_TOKEN:
            written[target] = Output(call=who, port=port, rows=None, columns=None)
            return
        per = written.get(target)
        if not isinstance(per, list):
            per = written[target] = [None] * len(rows)
        for i in span:
            per[i] = Output(call=who, port=port, rows=Slice(start=i - first, stop=i - first + 1), columns=None)


def _within(outer: Columns | None, inner: Columns | None, op: Op) -> Columns | None:
    """The columns ``inner`` of a value already cut to ``outer``, as columns of the whole value."""
    if outer is None or inner is None:
        return inner or outer
    if outer.count != 1:
        raise Refused("unstatable-wiring", f"{op.module}: a column cut of a strided cut of a value")
    return Columns(offset=outer.offset + inner.offset, width=inner.width, stride=inner.stride, count=inner.count)


def scales(dispatch: Dispatch, model: Model) -> ScaleLayout:
    """The layout the configuration's FP8 linear kernel holds its weight scales in: what `Held` states, else the
    checkpoint's f32 blocks."""
    if model.weights.block is None:
        return ScaleLayout.F32_BLOCKS
    kernel = dispatch.kernel(Operation.LINEAR, model.weights.format)
    return kernel.scales if isinstance(kernel, Held) else ScaleLayout.F32_BLOCKS


def registered(dispatch: Dispatch, models: Sequence[Model]) -> tuple[Region, ...]:
    """Every rank's regions, each rank's FP8 scales in the layout its kernels hold them in."""
    return tuple(region for model in models for region in regions(model, scales(dispatch, model)))


def _pick(v: Value, indices: Sequence[int]) -> Value:
    return v if isinstance(v, Output) else [v[i] for i in indices]


def _padded(v: Value, pad: int) -> Value:
    return v if isinstance(v, Output) else [*v, *[Advised(rows=1)] * pad]


def _merge(pieces: Sequence[Source]) -> list[Source]:
    """Adjacent pieces of one value joined: consecutive rows of one output, one request's prompt or cache, constants
    of one width, padding."""
    out: list[Source] = []
    for x in pieces:
        y = out[-1] if out else None
        if (isinstance(x, Output) and isinstance(y, Output) and x.rows and y.rows and x.call == y.call
                and x.port == y.port and x.columns == y.columns and y.rows.stop == x.rows.start):
            out[-1] = replace(y, rows=Slice(start=y.rows.start, stop=x.rows.stop))
        elif (isinstance(x, (Tokens, Carried, Weights)) and type(x) is type(y) and x.rows and y.rows
              and replace(x, rows=y.rows) == y and y.rows.stop == x.rows.start):
            out[-1] = replace(y, rows=Slice(start=y.rows.start, stop=x.rows.stop))
        elif isinstance(x, Constant) and isinstance(y, Constant) and x.bits == y.bits:
            out[-1] = replace(y, words=y.words + x.words)
        elif isinstance(x, Advised) and isinstance(y, Advised):
            out[-1] = Advised(rows=y.rows + x.rows)
        else:
            out.append(x)
    return out
