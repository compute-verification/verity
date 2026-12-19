"""The registered weights' layout at each rank: one region a vLLM parameter or buffer, named from the parameter."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..errors import Refused
from .describe import MLP, Attention, Layer, Model, MoE, SparseMLA, expert_block

Bits = Literal[8, 16, 32]
RegionEntry = tuple[str, int | None, Bits, int]
"""A region as `regions` lists it: its role, its decoder layer (None for the model's own), its leaf bits and leaves."""


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True, kw_only=True)
class ScaleLayout:
    """How the loaded model holds the scales of a [rows, cols] block-FP8 weight of square blocks of ``block``:
    ``leaves(rows, cols, block)`` leaves of ``bits`` bits."""

    name: str
    bits: Bits
    leaves: Callable[[int, int, int], int]


F32_BLOCKS = ScaleLayout(name="f32_blocks", bits=32, leaves=lambda rows, cols, block: ceil_div(rows, block) * ceil_div(cols, block))
"""The checkpoint's: one f32 a block, which a kernel reads where it states no layout of its own."""


@dataclass(frozen=True, kw_only=True)
class Region:
    """``leaves`` words of ``leaf_bits`` bits each, rank ``rank``'s copy of vLLM's parameter or buffer ``parameter``
    as vLLM holds it after loading the checkpoint; ``name`` is stable across epochs, ``r<rank>/`` and ``parameter``."""

    name: str
    rank: int
    parameter: str
    leaf_bits: Literal[8, 16, 32]
    leaves: int


class RankRegions:
    """One rank's regions, for a block kind's function to list: ``layout`` the layout of the scales of the FP8 weight a parameter
    names; ``prefix`` is ``draft.`` inside the draft layer."""

    def __init__(self, model: Model, layout: Callable[[str], ScaleLayout], prefix: str) -> None:
        self.model, self.layout, self.prefix = model, layout, prefix
        self.block = model.weights.block[0] if model.weights.block else 0

    def scales(self, role: str, layer: int, rows: int, cols: int, block: int) -> RegionEntry:
        """The scales of ``role``'s FP8 weight, in the layout its kernels read them in."""
        s = self.layout(parameter(self.model, self.prefix + role, layer))
        return role + "_scales", layer, s.bits, s.leaves(rows, cols, block)

    def linear(self, role: str, layer: int, rows: int, cols: int, quantized: bool = True) -> Iterator[RegionEntry]:
        if self.block and quantized:
            yield role, layer, 8, rows * cols
            yield self.scales(role, layer, rows, cols, self.block)
        else:
            yield role, layer, 16, rows * cols


BlockRegions = Callable[[RankRegions, int, Any], Iterator[RegionEntry]]
"""A block kind's regions at decoder layer ``layer``, in a fixed order."""


def gqa(w: RankRegions, i: int, a: Attention) -> Iterator[RegionEntry]:
    h, world = w.model.hidden, w.model.world
    yield from w.linear("qkv", i, (a.heads + 2 * a.kv_heads) * a.head_dim, h)
    if a.bias:
        yield "qkv_bias", i, 16, (a.heads + 2 * a.kv_heads) * a.head_dim
    if a.qk_norm == "head":
        yield from (("q_norm", i, 16, a.head_dim), ("k_norm", i, 16, a.head_dim))
    elif a.qk_norm == "all":
        # all heads' norm, whole at every rank; a rank's kv heads are never replicated where every rank holds q heads alike
        yield from (("q_norm", i, 16, a.heads * world * a.head_dim), ("k_norm", i, 16, a.kv_heads * world * a.head_dim))
    yield from w.linear("o", i, h, a.heads * a.head_dim)
    if a.out_bias:
        yield "o_bias", i, 16, h


def sparse_mla(w: RankRegions, i: int, a: SparseMLA) -> Iterator[RegionEntry]:
    h = w.model.hidden
    yield from w.linear("qkv_a", i, a.q_latent + a.kv_latent + a.rope, h)
    yield "q_a_norm", i, 16, a.q_latent
    yield from w.linear("q_b", i, a.heads * (a.nope + a.rope), a.q_latent)
    yield "kv_a_norm", i, 16, a.kv_latent
    yield from w.linear("kv_b", i, a.heads * (a.nope + a.v_head), a.kv_latent)
    if w.block:
        # vLLM dequantizes kv_b into storage of its own at load; unquantized, the two are views of kv_b
        yield from (("w_uk_t", i, 16, a.heads * a.nope * a.kv_latent), ("w_uv", i, 16, a.heads * a.kv_latent * a.v_head))
    yield from w.linear("o", i, h, a.heads * a.v_head)
    yield from (("k_scale", i, 32, 1), ("q_scale", i, 32, 1))
    x = a.indexer
    if x.own:
        yield from w.linear("index_wq_b", i, x.heads * x.dim, a.q_latent)
        yield from w.linear("index_wk", i, x.dim + x.heads, h, quantized=False)
        yield from (("index_k_norm", i, 32, x.dim), ("index_k_norm_bias", i, 32, x.dim))


def mlp(w: RankRegions, i: int, f: MLP) -> Iterator[RegionEntry]:
    h = w.model.hidden
    up = 2 * f.width if f.gated else f.width
    yield from w.linear("gate_up" if f.gated else "up", i, up, h)
    if f.bias:
        yield "gate_up_bias" if f.gated else "up_bias", i, 16, up
    yield from w.linear("down", i, h, f.width)
    if f.bias:
        yield "down_bias", i, 16, h


def moe(w: RankRegions, i: int, f: MoE) -> Iterator[RegionEntry]:
    h, e, width = w.model.hidden, f.experts, f.width
    yield "router", i, 16, e * h
    if f.router == "sigmoid_bias":
        yield "router_bias", i, 32, e
    if f.shared:
        yield from w.linear("shared_gate_up", i, 2 * width * f.shared, h)
        yield from w.linear("shared_down", i, h, width * f.shared)
    bits: Bits = 8 if w.block else 16
    yield from (("w13", i, bits, e * 2 * width * h), ("w2", i, bits, e * h * width))
    if w.block:
        g = expert_block(w.block, width, h)
        for role, rows, cols in (("w13", 2 * width, h), ("w2", h, width)):
            role, _, b, leaves = w.scales(role, i, rows, cols, g)
            yield role, i, b, e * leaves


def _entries(model: Model, layout: Callable[[str], ScaleLayout], block_regions: Mapping[str, BlockRegions]) -> Iterator[RegionEntry]:
    def blocks(i: int, layer: Layer, w: RankRegions) -> Iterator[RegionEntry]:
        h, biased = model.hidden, model.norm == "layer"
        yield "ln1", i, 16, h
        if biased:
            yield "ln1_bias", i, 16, h
        yield from regions_of(layer.attention.kind)(w, i, layer.attention)
        yield "ln2", i, 16, h
        if biased:
            yield "ln2_bias", i, 16, h
        if layer.norms == 4:
            yield from (("ln_pre_mlp", i, 16, h), ("ln_post_mlp", i, 16, h))
        yield from regions_of(layer.ffn.kind)(w, i, layer.ffn)

    def regions_of(kind: str) -> BlockRegions:
        if kind not in block_regions:
            raise Refused("parameter-unmapped", f"a {kind} block, whose regions no block kind states")
        return block_regions[kind]

    m, w = model, RankRegions(model, layout, "")
    yield "embed", None, 16, m.vocab_rows * m.hidden
    for i, layer in enumerate(m.layers):
        yield from blocks(i, layer, w)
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
        for role, _, bits, leaves in blocks(n, m.draft, RankRegions(model, layout, "draft.")):
            yield "draft." + role, n, bits, leaves


def parameter(model: Model, role: str, layer: int | None) -> str:
    """vLLM's name of ``role`` (a key of the architecture's parameters; ``_scales`` after an FP8 linear's role for its
    scales; ``draft.`` before a draft layer's role) at decoder layer ``layer``, None for the model's own."""
    names = model.parameters
    base = role.removeprefix("draft.").removesuffix("_scales")
    if role.startswith("draft."):
        prefix = names["draft"]
    elif layer is None or "{layer}" in names[base]:
        prefix = ""
    else:
        prefix = names["layer"]
    name = (prefix + names[base]).format(layer=layer)
    return name + "_scale_inv" if role.endswith("_scales") else name


def regions(model: Model, layout: Callable[[str], ScaleLayout], block_regions: Mapping[str, BlockRegions]) -> tuple[Region, ...]:
    """Every region of ``model``'s rank, in a fixed order, each block's by its kind's function in ``block_regions``, an FP8
    weight's scales in ``layout`` of the weight's parameter; the same for every epoch."""
    return tuple(Region(name=f"r{model.rank}/{p}", rank=model.rank, parameter=p, leaf_bits=bits, leaves=leaves)
                 for p, bits, leaves in ((parameter(model, role, layer), bits, leaves)
                                         for role, layer, bits, leaves in _entries(model, layout, block_regions)))


