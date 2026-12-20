"""Data: what each pass, layer and block kind computes, in vLLM's order, as operations on named values of the pass; and
the drafters, by `Drafting.method`. Module names are the architecture's parameters' (`Architecture.parameters`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import NoReturn

from ..advice import Arrive
from ..errors import Refused
from ..kernels.kernel import Columns, column_runs, layer
from ..model import describe as described
from ..model import weights
from ..model.describe import MLP, Attention, Model, MoE, SparseMLA
from ..model.weights import parameter
from .plan import (
    Advised,
    BlockKind,
    Cache,
    Drafter,
    Gathered,
    Op,
    Pass,
    Program,
    RankPlanner,
    Read,
    LaunchRow,
    Slice,
    Source,
    Tokens,
    PassValue,
    output,
    pick,
    spans,
)

BF16 = "bfloat16"


def activation(mlp: MLP) -> str:
    """The format an MLP's activation is keyed by: vLLM's op of its function, ``_and_mul`` where gated."""
    return f"{mlp.activation}_and_mul" if mlp.gated else mlp.activation


def _no_program(what: str) -> NoReturn:
    raise Refused("program-missing", f"the plan has no program for {what}")


def _r(key: str, columns: Columns | None = None) -> Read:
    return Read(key=key, columns=columns)


def _module(model: Model, role: str, layer: int | None = None) -> str:
    """The module holding the parameter of ``role``: the model's own, or decoder layer ``layer``'s."""
    return parameter(model, role, layer).removesuffix(".weight").removesuffix(".")


def _in(model: Model, at: Pass, role: str) -> str:
    """The module holding the parameter of the pass's decoder layer's ``role``, the draft layer's own in the draft
    layer."""
    return _module(model, f"draft.{role}" if at.layer == len(model.layers) else role, at.layer)


def _parent(module: str) -> str:
    return module.rpartition(".")[0]


def _op(at: Pass, operation: str, module: str, fmt: str, features: tuple[int, int],
        reads: Mapping[str, Read | Gathered | Cache], writes: Mapping[str, str | Cache]) -> Op:
    return Op(operation=operation, module=module, format=fmt, features=features, layer=at.layer, reads=reads,
              writes=writes)


def _embedding(model: Model, out: str, *, draft: bool = False) -> list[Op]:
    if model.embed_scale:
        _no_program("an embedding scaled by sqrt(hidden)")
    m = _module(model, "embed")
    ops = [Op(operation="embedding", module=m, format=BF16, features=(model.vocab_rows, model.hidden), layer=None,
              reads={"tokens": Read(key="tokens", columns=None, carried=draft)}, writes={"y": out})]
    if model.world > 1:
        ops.append(Op(operation="all_reduce", module=m, format=BF16, features=(model.hidden, model.hidden), layer=None,
                      reads={"x": Gathered(key=out)}, writes={"y": out}))
    return ops


def _summed(model: Model, at: Pass, reduces: bool, module: str, out: str) -> list[Op]:
    """The sum across the ranks of a block that makes it itself, of its output ``out``, at its module ``module``."""
    if not (reduces and model.world > 1):
        return []
    return [_op(at, "all_reduce", module, BF16, (model.hidden, model.hidden), {"x": Gathered(key=out)}, {"y": out})]


def _norm(model: Model, module: str, layer: int | None, x: str | None, summed: bool) -> Op:
    """The norm before a block: of the residual stream alone where ``x`` is None, else of ``x`` added into it, summed
    across the ranks here unless ``summed``."""
    if model.norm != "rms":
        _no_program(f"a {model.norm} norm")
    h = (model.hidden, model.hidden)
    if x is None:
        return Op(operation="rmsnorm", module=module, format=BF16, features=h, layer=layer,
                  reads={"x": _r("hidden"), "eps": _r("eps")}, writes={"y": "x"})
    if model.world > 1 and not summed:
        return Op(operation="all_reduce_rmsnorm", module=module, format=BF16, features=h, layer=layer,
                  reads={"x": Gathered(key=x), "residual": _r("hidden"), "eps": _r("eps")}, writes={"y": "x", "residual": "hidden"})
    return Op(operation="add_rmsnorm", module=module, format=BF16, features=h, layer=layer,
              reads={"x": _r(x), "residual": _r("hidden"), "eps": _r("eps")}, writes={"y": "x", "residual": "hidden"})


def _sparse_mla(model: Model, at: Pass) -> list[Op]:
    """Multi-head latent attention over the keys its indexer selects. A layer that owns an indexer runs it in the
    target pass and the first draft pass; later draft passes read the first's selection (vLLM's MTP proposer under
    index_share_for_mtp_iteration, which `describe` requires of a drafting layer). The norms, the cache writes and the
    query's rope are the launch groups the card fuses them into."""
    a = layer(model, at.layer).attention
    assert isinstance(a, SparseMLA)
    wf, H, ID, IH, kv = model.weights.format, model.hidden, a.indexer.dim, a.indexer.heads, at.configuration.kv_cache_dtype
    QL, W, NOPE, R, NH = a.q_latent, a.kv_latent + a.rope, a.nope, a.rope, a.heads
    o_proj, wk = _in(model, at, "o"), _in(model, at, "index_wk")
    p, index = _parent(o_proj), a.indexer.own and at.draft_pass <= 1

    rope = _r("rope")
    ops = [_op(at, "linear", _in(model, at, "qkv_a"), wf, (H, QL + W), {"x": _r("x")}, {"y": "qkv"})]
    norm_reads: dict[str, Read | Gathered | Cache] = {"qkv": _r("qkv"), "rope": rope, "eps": _r("eps")}
    norm_writes: dict[str, str | Cache] = {"qa": "qa", "latent": "latent", "kv": Cache(name="kv")}
    query_reads: dict[str, Read | Gathered | Cache] = {"ql": _r("ql"), "q": _r("q"), "rope": rope}
    query_writes: dict[str, str | Cache] = {"mq": "mq"}
    if index:
        ops.append(_op(at, "linear", wk, BF16, (H, ID + IH), {"x": _r("x")}, {"y": "wk"}))
        norm_reads["wk"] = _r("wk")
        norm_writes |= {"keys": Cache(name="indexer"), "key_scales": Cache(name="indexer_scales")}
        query_reads |= {"iq": _r("iq"), "wk": _r("wk")}
        query_writes |= {"iq_fp8": "iq_fp8", "iw": "iw"}
    ops += [_op(at, "norm_rope", p, kv, (QL + W, QL + W), norm_reads, norm_writes),
            _op(at, "linear", _in(model, at, "q_b"), wf, (QL, NH * (NOPE + R)), {"x": _r("qa")}, {"y": "q"}),
            _op(at, "batched_linear", p, BF16, (NH * NOPE, NH * a.kv_latent),
                {"x": _r("q", column_runs(0, NOPE, NOPE + R, NH))}, {"y": "ql"})]
    if index:
        ops.append(_op(at, "linear", _in(model, at, "index_wq_b"), wf, (QL, IH * ID), {"x": _r("qa")}, {"y": "iq"}))
    ops.append(_op(at, "query", p, kv, (NH * W, NH * W), query_reads, query_writes))
    if index:
        ops.append(_op(at, "indexer", _parent(wk), kv, (IH * ID, a.indexer.topk),
                       {"iq_fp8": _r("iq_fp8"), "iw": _r("iw"), "lengths": _r("lengths"),
                        "keys": Cache(name="indexer"), "key_scales": Cache(name="indexer_scales")},
                       {"selection": "selection"}))
    ops += [_op(at, "sparse_mla", p, kv, (NH * W, NH * a.v_head),
                {"q": _r("q"), "mq": _r("mq"), "kv": Cache(name="kv"), "latent": _r("latent"),
                 "k_pe": Read(key="latent", columns=column_runs(a.kv_latent, R), prefix=True),
                 "selection": _r("selection"), "rope": rope}, {"o": "o"}),
            _op(at, "linear", o_proj, wf, (NH * a.v_head, H), {"x": _r("o")}, {"y": "attn"})]
    return ops + _summed(model, at, a.reduces, o_proj, "attn")


def _gqa(model: Model, at: Pass) -> list[Op]:
    """Grouped-query attention; its kernels read the window, the cap and the scale from the layer."""
    a = layer(model, at.layer).attention
    assert isinstance(a, Attention)
    wf, H, D, kv = model.weights.format, model.hidden, a.head_dim, at.configuration.kv_cache_dtype
    o_proj = _in(model, at, "o")
    p = _parent(o_proj)
    if a.bias or a.out_bias:
        _no_program(f"{p}: biased attention projections")
    if a.qk_norm == "head" or (a.qk_norm == "all" and model.world > 1):
        _no_program(f"{p}: a {'per-head' if a.qk_norm == 'head' else 'gathered'} query and key norm")
    q, k, v = column_runs(0, a.heads * D), column_runs(a.heads * D, a.kv_heads * D), column_runs((a.heads + a.kv_heads) * D,
                                                                                a.kv_heads * D)
    ops = [_op(at, "linear", _in(model, at, "qkv"), wf, (H, (a.heads + 2 * a.kv_heads) * D), {"x": _r("x")},
               {"y": "qkv"})]
    qr, kr = _r("qkv", q), _r("qkv", k)
    if a.qk_norm != "none":
        ops += [_op(at, "rmsnorm", _in(model, at, "q_norm"), BF16, (a.heads * D,) * 2, {"x": qr}, {"y": "qn"}),
                _op(at, "rmsnorm", _in(model, at, "k_norm"), BF16, (a.kv_heads * D,) * 2, {"x": kr}, {"y": "kn"})]
        qr, kr = _r("qn"), _r("kn")
    ops += [_op(at, "rope", f"{p}.rotary_emb", BF16, (a.heads * D, a.kv_heads * D),
                {"q": qr, "k": kr, "rope": _r("rope")}, {"q": "qr", "k": "kr"}),
            _op(at, "attention", f"{p}.attn", kv, (a.heads * D, a.heads * D),
                {"q": _r("qr"), "k": _r("kr"), "v": _r("qkv", v), "kv": Cache(name="kv")},
                {"o": "o", "kv": Cache(name="kv")}),
            _op(at, "linear", o_proj, wf, (a.heads * D, H), {"x": _r("o")}, {"y": "attn"})]
    return ops + _summed(model, at, a.reduces, o_proj, "attn")


def _mlp(model: Model, at: Pass) -> list[Op]:
    f = layer(model, at.layer).ffn
    assert isinstance(f, MLP)
    wf, H, down = model.weights.format, model.hidden, _in(model, at, "down")
    if not f.gated or f.bias:
        _no_program(f"{_parent(down)}: an {'ungated' if not f.gated else 'biased'} MLP")
    return [_op(at, "linear", _in(model, at, "gate_up"), wf, (H, 2 * f.width), {"x": _r("x")}, {"y": "gu"}),
            _op(at, "activation", f"{_parent(down)}.act_fn", activation(f), (2 * f.width, f.width), {"x": _r("gu")},
                {"y": "m"}),
            _op(at, "linear", down, wf, (f.width, H), {"x": _r("m")}, {"y": "ffn"}),
            *_summed(model, at, f.reduces, down, "ffn")]


def _moe(model: Model, at: Pass) -> list[Op]:
    """vLLM's order with the shared experts on the main stream: the gate, the shared experts, the routed experts (their
    selection first), their sum, and the sum across ranks where the block makes it."""
    f = layer(model, at.layer).ffn
    assert isinstance(f, MoE)
    wf, H, gate = model.weights.format, model.hidden, _in(model, at, "router")
    p, reduced = _parent(gate), f.reduces and model.world > 1
    if f.shared and reduced:
        raise Refused("kernel-missing", f"{p}: shared experts in a block that sums across ranks itself")
    ops = [_op(at, "router", gate, BF16, (H, f.experts), {"x": _r("x")}, {"y": "router"})]
    if f.shared:
        ops.append(_op(at, "shared_experts", _parent(_in(model, at, "shared_down")), wf, (H, H), {"x": _r("x")},
                       {"y": "shared"}))
    ops.append(_op(at, "routed_experts", p, wf, (H, H), {"x": _r("x"), "router": _r("router")},
                   {"y": "routed" if f.shared or reduced else "ffn"}))
    if f.shared:
        ops.append(_op(at, "add", p, BF16, (H, H), {"a": _r("shared"), "b": _r("routed")}, {"y": "ffn"}))
    if reduced:
        ops.append(_op(at, "all_reduce", p, BF16, (H, H), {"x": Gathered(key="routed")}, {"y": "ffn"}))
    return ops


def _decoder_layer(model: Model, at: Pass) -> list[Op]:
    """A decoder layer: its norm, its attention block, its second norm and its feed-forward block, each block by its
    kind's program; the residual stream enters the first layer and the draft layer unnormalized."""
    here = layer(model, at.layer)
    if here.norms != 2 or here.parallel:
        raise Refused("program-missing", f"{_parent(_in(model, at, 'ln1'))}: the plan has no program for a layer with "
                                    f"{here.norms} norms{' and parallel blocks' if here.parallel else ''}")
    assert at.layer is not None
    first = at.layer in (0, len(model.layers))
    ops = [_norm(model, _in(model, at, "ln1"), at.layer, None if first else "ffn",
                 not first and model.layers[at.layer - 1].ffn.reduces)]
    ops += at.program(here.attention.kind)(model, at)
    ops.append(_norm(model, _in(model, at, "ln2"), at.layer, "attn", here.attention.reduces))
    return ops + at.program(here.ffn.kind)(model, at)


def _target(model: Model, at: Pass) -> list[Op]:
    """The target model's pass up to its final norm: the embedding and every layer."""
    ops = _embedding(model, "hidden")
    for i in range(len(model.layers)):
        ops += at.program("layer")(model, replace(at, layer=i))
    return ops + [_norm(model, _module(model, "norm"), None, "ffn", model.layers[-1].ffn.reduces)]


def _head(model: Model, at: Pass) -> list[Op]:
    """The logits of the pass's rows, gathered across the ranks and cut to the vocabulary, and the sampler choosing a
    token from each: a draft pass's selection, or the target's sampling or verification, which also reads each row's
    input token, the draft it verifies."""
    if model.logit_softcap is not None:
        _no_program("capped logits")
    V = model.vocab_rows
    ops = [] if at.draft_pass > 1 else [Op(operation="rows", module="logits_indices", format=BF16, features=(model.hidden,) * 2,
                                           layer=None, reads={"x": _r("x")}, writes={})]
    ops += [Op(operation="logits", module=_module(model, "embed" if model.tied_embeddings else "lm_head"),
              format=BF16, features=(model.hidden, V), layer=None, reads={"x": _r("x")}, writes={"y": "logits"})]
    if model.world > 1:
        ops.append(Op(operation="all_gather", module=_module(model, "lm_head"), format=BF16,
                      features=(V, V * model.world), layer=None, reads={"x": Gathered(key="logits")},
                      writes={"y": "logits"}))
    cut = None if V * model.world == model.vocab else column_runs(0, model.vocab)
    reads: dict[str, Read | Gathered | Cache] = {"logits": _r("logits", cut), "seeds": _r("seeds"),
                                                 "positions": _r("positions")}
    if at.verifies:
        reads["drafts"] = _r("tokens")
    sampler = "draft_select" if at.draft_pass else "accept" if at.verifies else "sample"
    ops.append(Op(operation=sampler, module="sampler", format=at.sampling, features=(model.vocab, 1), layer=None,
                  reads=reads, writes={"tokens": "tokens"}))
    if at.draft_pass > 1:
        last = at.configuration.drafting is not None and at.draft_pass >= at.configuration.drafting.tokens
        ops.append(Op(operation="draft_inputs", module="speculator", format=BF16,
                      features=(model.hidden, 0 if last else model.hidden), layer=None,
                      reads={"tokens": _r("tokens"), "x": _r("x")}, writes={}))
    return ops


def _mtp_pass(model: Model, at: Pass) -> list[Op]:
    """A draft pass of the drafting layer up to its final norm: the layer reads the token embedding beside the previous
    pass's final hidden state ``previous``."""
    if model.draft is None:
        raise Refused("model-undescribed", "a drafting configuration on a model with no drafting layer")
    n, H = len(model.layers), model.hidden
    at = replace(at, layer=n)
    ops = [] if at.draft_pass > 1 else [Op(operation="draft_positions", module="speculator", format="int64",
                                           features=(1, 1), layer=None, reads={"positions": _r("positions")}, writes={})]
    ops += _embedding(model, "embedded", draft=True)
    ops += [_op(at, "draft_norm", _parent(_module(model, "enorm", n)), BF16, (2 * H, 2 * H),
                {"e": _r("embedded"), "h": _r("previous"), "positions": _r("positions"), "eps": _r("eps")}, {"y": "eh"}),
            _op(at, "linear", _module(model, "eh_proj", n), BF16, (2 * H, H), {"x": _r("eh")}, {"y": "hidden"})]
    ops += at.program("layer")(model, at)
    return ops + [_norm(model, _module(model, "head_norm", n), n, "ffn", model.draft.ffn.reduces)]


PROGRAMS: Mapping[str, Program] = {"target": _target, "head": _head, "layer": _decoder_layer, "mtp": _mtp_pass}
"""Every program but the block kinds', by name: the target pass, the head, a decoder layer and each drafter's pass."""

BLOCKS: Mapping[str, BlockKind] = {
    "gqa": BlockKind(describe=described.gqa, program=_gqa, regions=weights.gqa),
    "sparse_mla": BlockKind(describe=described.sparse_mla, program=_sparse_mla, regions=weights.sparse_mla),
    "mlp": BlockKind(describe=described.mlp, program=_mlp, regions=weights.mlp),
    "moe": BlockKind(describe=described.moe, program=_moe, regions=weights.moe)}
"""Every block kind, by `Block.kind`."""


def _padded(v: PassValue, pad: int) -> PassValue:
    return v if not isinstance(v, list) else [*v, *[Advised(rows=1)] * pad]


class Mtp:
    """vLLM's MTP proposer: the drafting layer's passes. The first is over the target's rows, each a token later than
    the target's, the continuing row's being the next token (the next prompt token in a prefill chunk before the last),
    and the rows past it, which vLLM writes neither token nor position of, holding what the buffers held; each later
    pass is over one row a request continuing from the one before, launched at the next capture size, and attends to
    the keys the first pass selected for its request's row (vLLM's MTP speculator under index_share_for_mtp_iteration).
    """

    def passes(self, model: Model, at: Pass) -> list[list[Op]]:
        assert at.configuration.drafting is not None
        out = []
        for k in range(1, at.configuration.drafting.tokens + 1):
            here = replace(at, draft_pass=k, verifies=False, sampling="greedy")
            out += [here.program("mtp")(model, here), here.program("head")(model, here)]
        return out

    def draft(self, rank: RankPlanner, at: Pass, rows: Sequence[LaunchRow], requests: Mapping[int, Arrive],
              target: Mapping[str, PassValue], cont: Mapping[int, tuple[int, int]],
              tokens: dict[tuple[int, int], dict[int, Source]]) -> None:
        c = at.configuration
        assert c.drafting is not None
        given = target["tokens"]
        assert isinstance(given, list)
        ends = {i: request for request, (i, _) in cont.items()}
        stale = {i for i, r in enumerate(rows) if r is not None and r[1] > cont[r[0]][1]}

        def shift(i: int, r: LaunchRow) -> Source | None:
            if r is None or i in stale:
                return Advised(rows=1)
            request, position = r
            if ends.get(i) != request:
                return given[i + 1]
            if position + 1 < requests[request].prompt_tokens:
                return Tokens(request=request, rows=Slice(start=position + 1, stop=position + 2))
            return tokens[(rank.rank, request)][position + 1]

        def kept(key: str) -> PassValue:
            v = target[key]
            assert isinstance(v, list)
            return [Advised(rows=1) if i in stale else x for i, x in enumerate(v)]

        env: dict[str, PassValue] = {"tokens": [shift(i, r) for i, r in enumerate(rows)], "positions": kept("positions"),
                                 "lengths": kept("lengths"), "rope": kept("rope"), "eps": target["eps"], "seeds": target["seeds"], "previous": target["x"]}
        order = list(cont)
        heads = [cont[r][0] for r in order]
        current: list[LaunchRow] = list(rows)
        selected: tuple[int, ...] = ()
        for k in range(1, c.drafting.tokens + 1):
            here = replace(at, draft_pass=k, launch_tokens=len(current), verifies=False, sampling="greedy")
            rank.run(here.program("mtp")(rank.model, here), env, current, spans(current, range(len(current))), selected)
            h = rank.select(env, heads)
            rank.run(here.program("head")(rank.model, here), h, [current[i] for i in heads], spans(current, heads))
            drafted = h["tokens"]
            assert isinstance(drafted, list)
            for j, r in enumerate(order):
                tokens.setdefault((rank.rank, r), {})[cont[r][1] + 1 + k] = output(drafted[j])
            launch = min((n for n in c.capture_sizes if n >= len(order)), default=len(order))
            current = [(r, cont[r][1] + k) for r in order] + [None] * (launch - len(order))
            pad = len(current) - len(order)
            nxt = {"tokens": drafted, "seeds": pick(env["seeds"], heads), "previous": pick(h["x"], range(len(order)))}
            if "selection" in env:
                # the first pass's selection: each request's keys through its row there
                nxt["selection"] = pick(env["selection"], heads)
                selected = tuple(cont[r][1] + 1 for r in order)
            env = {key: _padded(v, pad) for key, v in nxt.items()} | rank.positions(current)
            heads = list(range(len(order)))


DRAFTERS: Mapping[str, Drafter] = {"mtp": Mtp()}
"""Every drafter, by `Drafting.method`."""
