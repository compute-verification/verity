"""The registered weights' layout at each rank: one region a vLLM parameter or buffer, named from the parameter."""

from __future__ import annotations

import enum
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from ..errors import Refused
from .architectures import ARCHITECTURES
from .describe import MLP, Attention, Layer, Model, MoE, SparseMLA, expert_block

Bits = Literal[8, 16, 32]


class ScaleLayout(enum.Enum):
    """How the loaded model holds an FP8 linear's weight scales: the checkpoint's f32 blocks, or, after DeepGEMM's
    relayout, one row of UE8M0 bytes an output row, a block's byte a K block, padded to whole 32-bit words."""

    F32_BLOCKS = "f32_blocks"
    UE8M0_ROWS = "ue8m0_rows"


@dataclass(frozen=True, kw_only=True)
class Region:
    """``leaves`` words of ``leaf_bits`` bits each, rank ``rank``'s copy of vLLM's parameter or buffer ``parameter``
    as vLLM holds it after loading the checkpoint; ``name`` is stable across epochs, ``r<rank>/`` and ``parameter``."""

    name: str
    rank: int
    parameter: str
    leaf_bits: Literal[8, 16, 32]
    leaves: int


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class _Walk:
    """Yields (role, layer, leaf_bits, leaves) for every region of a model, in a fixed order."""

    def __init__(self, model: Model, scales: ScaleLayout) -> None:
        self.model, self.scales = model, scales
        self.block = model.weights.block[0] if model.weights.block else 0

    def linear(self, role: str, layer: int | None, rows: int, cols: int,
               quantized: bool = True) -> Iterator[tuple[str, int | None, Bits, int]]:
        if self.block and quantized:
            yield role, layer, 8, rows * cols
            if self.scales is ScaleLayout.UE8M0_ROWS:
                yield role + "_scales", layer, 8, rows * 4 * _cdiv(_cdiv(cols, self.block), 4)
            else:
                yield role + "_scales", layer, 32, _cdiv(rows, self.block) * _cdiv(cols, self.block)
        else:
            yield role, layer, 16, rows * cols

    def experts(self, layer: int, moe: MoE) -> Iterator[tuple[str, int | None, Bits, int]]:
        hidden, e, w = self.model.hidden, moe.experts, moe.width
        if not self.block:
            yield from (("w13", layer, 16, e * 2 * w * hidden), ("w2", layer, 16, e * hidden * w))
            return
        g = expert_block(self.block, w, hidden)
        yield "w13", layer, 8, e * 2 * w * hidden
        yield "w2", layer, 8, e * hidden * w
        yield "w13_scales", layer, 32, e * _cdiv(2 * w, g) * _cdiv(hidden, g)
        yield "w2_scales", layer, 32, e * _cdiv(hidden, g) * _cdiv(w, g)

    def attention(self, i: int, a: Attention) -> Iterator[tuple[str, int | None, Bits, int]]:
        h, world = self.model.hidden, self.model.world
        yield from self.linear("qkv", i, (a.heads + 2 * a.kv_heads) * a.head_dim, h)
        if a.bias:
            yield "qkv_bias", i, 16, (a.heads + 2 * a.kv_heads) * a.head_dim
        if a.qk_norm == "head":
            yield from (("q_norm", i, 16, a.head_dim), ("k_norm", i, 16, a.head_dim))
        elif a.qk_norm == "all":
            # all heads' norm, whole at every rank; a rank's kv heads are never replicated where every rank holds q heads alike
            yield from (("q_norm", i, 16, a.heads * world * a.head_dim), ("k_norm", i, 16, a.kv_heads * world * a.head_dim))
        yield from self.linear("o", i, h, a.heads * a.head_dim)
        if a.out_bias:
            yield "o_bias", i, 16, h

    def sparse_mla(self, i: int, a: SparseMLA) -> Iterator[tuple[str, int | None, Bits, int]]:
        h = self.model.hidden
        yield from self.linear("qkv_a", i, a.q_latent + a.kv_latent + a.rope, h)
        yield "q_a_norm", i, 16, a.q_latent
        yield from self.linear("q_b", i, a.heads * (a.nope + a.rope), a.q_latent)
        yield "kv_a_norm", i, 16, a.kv_latent
        yield from self.linear("kv_b", i, a.heads * (a.nope + a.v_head), a.kv_latent)
        if self.block:
            # vLLM dequantizes kv_b into storage of its own at load; unquantized, the two are views of kv_b
            yield from (("w_uk_t", i, 16, a.heads * a.nope * a.kv_latent), ("w_uv", i, 16, a.heads * a.kv_latent * a.v_head))
        yield from self.linear("o", i, h, a.heads * a.v_head)
        yield from (("k_scale", i, 32, 1), ("q_scale", i, 32, 1))
        x = a.indexer
        if x.own:
            yield from self.linear("index_wq_b", i, x.heads * x.dim, a.q_latent)
            yield from self.linear("index_wk", i, x.dim + x.heads, h, quantized=False)
            yield from (("index_k_norm", i, 32, x.dim), ("index_k_norm_bias", i, 32, x.dim))

    def ffn(self, i: int, f: MLP | MoE) -> Iterator[tuple[str, int | None, Bits, int]]:
        h = self.model.hidden
        if isinstance(f, MLP):
            up = 2 * f.width if f.gated else f.width
            yield from self.linear("gate_up" if f.gated else "up", i, up, h)
            if f.bias:
                yield "gate_up_bias" if f.gated else "up_bias", i, 16, up
            yield from self.linear("down", i, h, f.width)
            if f.bias:
                yield "down_bias", i, 16, h
            return
        yield "router", i, 16, f.experts * h
        if f.router == "sigmoid_bias":
            yield "router_bias", i, 32, f.experts
        if f.shared:
            yield from self.linear("shared_gate_up", i, 2 * f.width * f.shared, h)
            yield from self.linear("shared_down", i, h, f.width * f.shared)
        yield from self.experts(i, f)

    def layer(self, i: int, layer: Layer) -> Iterator[tuple[str, int | None, Bits, int]]:
        h, biased = self.model.hidden, self.model.norm == "layer"
        yield "ln1", i, 16, h
        if biased:
            yield "ln1_bias", i, 16, h
        a = layer.attention
        yield from self.sparse_mla(i, a) if isinstance(a, SparseMLA) else self.attention(i, a)
        yield "ln2", i, 16, h
        if biased:
            yield "ln2_bias", i, 16, h
        if layer.norms == 4:
            yield from (("ln_pre_mlp", i, 16, h), ("ln_post_mlp", i, 16, h))
        yield from self.ffn(i, layer.ffn)

    def __iter__(self) -> Iterator[tuple[str, int | None, Bits, int]]:
        m = self.model
        yield "embed", None, 16, m.vocab_rows * m.hidden
        for i, layer in enumerate(m.layers):
            yield from self.layer(i, layer)
        yield "norm", None, 16, m.hidden
        if m.norm == "layer":
            yield "norm_bias", None, 16, m.hidden
        if not m.tied_embeddings:
            yield "lm_head", None, 16, m.vocab_rows * m.hidden
        yield "cos_sin", None, 16, m.rope.positions * m.rope.dim
        if m.embed_scale:
            yield "normalizer", None, 16, 1
        if m.draft is not None:
            n, h = len(m.layers), m.hidden
            yield from (("enorm", n, 16, h), ("hnorm", n, 16, h), ("eh_proj", n, 16, h * 2 * h), ("head_norm", n, 16, h))
            for role, _, bits, leaves in self.layer(n, m.draft):
                yield "draft." + role, n, bits, leaves


def parameter(model: Model, role: str, layer: int | None) -> str:
    """vLLM's name of ``role`` (a key of the architecture's parameters; ``_scales`` after an FP8 linear's role for its
    scales; ``draft.`` before a draft layer's role) at decoder layer ``layer``, None for the model's own."""
    names = ARCHITECTURES[model.architecture].parameters
    base = role.removeprefix("draft.").removesuffix("_scales")
    if role.startswith("draft."):
        prefix = names["draft"]
    elif layer is None or "{layer}" in names[base]:
        prefix = ""
    else:
        prefix = names["layer"]
    name = (prefix + names[base]).format(layer=layer)
    return name + "_scale_inv" if role.endswith("_scales") else name


def regions(model: Model, scales: ScaleLayout) -> tuple[Region, ...]:
    """Every region of ``model``'s rank, in a fixed order, its FP8 linears' scales in ``scales``, the layout of the
    kernel the configuration dispatches; the same for every epoch."""
    return tuple(Region(name=f"r{model.rank}/{p}", rank=model.rank, parameter=p, leaf_bits=bits, leaves=leaves)
                 for p, bits, leaves in ((parameter(model, role, layer), bits, leaves)
                                         for role, layer, bits, leaves in _Walk(model, scales)))


def region_of(model: Model, scales: ScaleLayout, vllm_parameter: str) -> Region:
    """The region vLLM's parameter ``vllm_parameter`` is read from. Refused ``unmapped-parameter``."""
    for region in regions(model, scales):
        if region.parameter == vllm_parameter:
            return region
    raise Refused("unmapped-parameter", vllm_parameter)
