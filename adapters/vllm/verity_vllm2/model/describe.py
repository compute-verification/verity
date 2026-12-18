"""The model as one rank runs it, described from its checkpoint's config.json; every structural refusal is here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..configuration import Checkpoint


@dataclass(frozen=True, kw_only=True)
class Rope:
    """Rotary position embedding over ``dim`` dimensions at ``base``; ``interleaved`` pairs adjacent dimensions."""

    base: float
    dim: int
    interleaved: bool


@dataclass(frozen=True, kw_only=True)
class WeightFormat:
    """How the checkpoint stores its linear weights: ``block`` is the (rows, columns) a scale covers, None unscaled."""

    dtype: Literal["bfloat16", "float8_e4m3fn"]
    block: tuple[int, int] | None


@dataclass(frozen=True, kw_only=True)
class Attention:
    """Grouped-query attention at the rank: its own ``heads`` and ``kv_heads``."""

    heads: int
    kv_heads: int
    head_dim: int
    qk_norm: Literal["none", "head", "all"]
    bias: bool


@dataclass(frozen=True, kw_only=True)
class Indexer:
    """Sparse attention's key selector: ``topk`` keys a query; ``own`` is False where the layer reuses an earlier
    layer's selection."""

    heads: int
    dim: int
    topk: int
    own: bool


@dataclass(frozen=True, kw_only=True)
class SparseMLA:
    """Multi-head latent attention over the keys its indexer selects, at the rank."""

    heads: int
    q_latent: int
    kv_latent: int
    rope: int
    nope: int
    v_head: int
    indexer: Indexer


@dataclass(frozen=True, kw_only=True)
class MLP:
    width: int
    activation: Literal["silu", "gelu"]
    bias: bool


@dataclass(frozen=True, kw_only=True)
class MoE:
    """Routed experts, ``topk`` a token among ``experts``, with ``shared`` shared experts; ``width`` is an expert's at
    the rank."""

    experts: int
    topk: int
    scale: float
    width: int
    shared: int
    renormalize: bool
    router: Literal["softmax", "sigmoid_bias"]


@dataclass(frozen=True, kw_only=True)
class Layer:
    attention: Attention | SparseMLA
    ffn: MLP | MoE


@dataclass(frozen=True, kw_only=True)
class Model:
    """One checkpoint at rank ``rank`` of ``world``; ``draft`` is the layer that drafts tokens, None without one."""

    architecture: str
    vocab: int
    hidden: int
    layers: tuple[Layer, ...]
    draft: Layer | None
    tied_embeddings: bool
    eps: float
    rope: Rope
    weights: WeightFormat
    world: int
    rank: int


def describe(config_json: bytes, checkpoint: Checkpoint, world: int, rank: int) -> Model:
    """The model ``config_json`` states, at ``rank`` of ``world``. Refused ``undescribed-model`` for a config.json that
    is not ``checkpoint``'s or that no architecture describes, naming the key, and ``indivisible`` naming the width."""
    raise NotImplementedError
