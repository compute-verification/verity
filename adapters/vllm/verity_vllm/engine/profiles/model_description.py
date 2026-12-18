"""An architecture as the serving compiler reads it: one description, composed of shared blocks, built from a checkpoint's
`config.json` (`describe`)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from verity.circuits.types import RecordType
from verity_vllm.engine.profiles.family_facts import FAMILY_FACTS

__all__ = ["MLP", "Attention", "Indexer", "ModelDescription", "MoE", "SparseMLA", "Undescribed", "describe"]


class Undescribed(ValueError):
    """The checkpoint has a structure no block describes; the message names it."""


@dataclass(frozen=True)
class Attention:
    """Grouped-query attention over full-width rotary positions: NH query heads, KVH key/value heads, each D wide."""
    NH: int
    KVH: int
    D: int


@dataclass(frozen=True)
class Indexer:
    """The sparse attention's key selector: ``heads`` of ``dim``, selecting ``topk`` keys, computed at ``layers`` (the others
    reuse an earlier layer's selection)."""
    heads: int
    dim: int
    topk: int
    layers: frozenset[int]


@dataclass(frozen=True)
class SparseMLA:
    """Multi-head latent attention over the indexer's selected keys: NH heads, query latent QL, key/value latent KVL, rotary
    width R, NOPE non-rotary and VH value widths."""
    NH: int
    QL: int
    KVL: int
    R: int
    NOPE: int
    VH: int
    indexer: Indexer


@dataclass(frozen=True)
class MLP:
    """The gated MLP of ``width``."""
    width: int
    act: str = "silu"


@dataclass(frozen=True)
class MoE:
    """Routed experts: E experts of ``width``, ``topk`` a token, their sum scaled by ``scale``, beside ``shared`` shared ones."""
    E: int
    topk: int
    scale: float
    width: int
    shared: int


@dataclass(frozen=True)
class ModelDescription:
    """``layers`` holds each decoder layer's feed-forward kind, ``"dense"`` (`mlp`) or ``"moe"`` (`moe`); ``draft_layers`` the
    multi-token-prediction layers; ``fp8_block`` the block of a block-scaled FP8 checkpoint."""
    model_type: str
    H: int
    V: int
    EPS: float
    max_pos: int
    tie: bool
    attention: Attention | SparseMLA
    mlp: MLP
    layers: tuple[str, ...]
    moe: MoE | None = None
    draft_layers: int = 0
    fp8_block: int | None = None

    @property
    def NL(self) -> int:
        return len(self.layers)

    @property
    def first_moe(self) -> int:
        """The number of dense layers before the first MoE layer."""
        return next((L for L, k in enumerate(self.layers) if k == "moe"), self.NL)

    def weights_type(self, world: int, kv_cache_dtype: str, scale_layout: str) -> RecordType:
        """The weights one rank of ``world`` registers, the block-FP8 scales in ``scale_layout`` and, under ``kv_cache_dtype``
        fp8, the cache's ``k_scale``."""
        from verity_vllm.program.model import mla_weights_type
        a, m = self.attention, self.moe
        if not isinstance(a, SparseMLA) or m is None:
            raise Undescribed(f"{self.model_type}: registered weights are described for sparse latent attention only")
        if kv_cache_dtype not in ("auto", "fp8", "fp8_ds_mla"):
            raise ValueError(f"kv_cache_dtype={kv_cache_dtype!r}: only fp8 on an MLA family has a weights field")
        C: dict[str, Any] = {
            "H": self.H, "V": self.V // world, "NL": self.NL, "FIRST_DENSE": self.first_moe,
            "INDEXER_LAYERS": tuple(sorted(a.indexer.layers)), "MAX_POS": self.max_pos, "NH": a.NH // world, "Q_LORA": a.QL,
            "KV_LORA": a.KVL, "QK_NOPE": a.NOPE, "QK_ROPE": a.R, "V_HEAD": a.VH, "I_DENSE": self.mlp.width // world,
            "NUM_EXPERTS": m.E, "I": m.width // world, "SHARED_EXPERTS": m.shared, "INDEX_HEADS": a.indexer.heads,
            "INDEX_HEAD_DIM": a.indexer.dim, "KV_CACHE_FP8": kv_cache_dtype != "auto", "DRAFT_LAYER": self.draft_layers == 1}
        if self.fp8_block is not None:
            C["FP8_BLOCK"] = self.fp8_block
            if scale_layout != "f32_blocks":
                C["FP8_WEIGHT_SCALES"] = scale_layout
        return mla_weights_type(C)


def _fp8_block(c: Mapping[str, Any]) -> int | None:
    q = c.get("quantization_config") or {}
    return int(q["weight_block_size"][0]) if q.get("quant_method") == "fp8" else None


def _sparse_mla(c: Mapping[str, Any]) -> ModelDescription:
    NL, dense = int(c["num_hidden_layers"]), int(c["first_k_dense_replace"])
    indexer = Indexer(int(c["index_n_heads"]), int(c["index_head_dim"]), int(c["index_topk"]),
                      frozenset(L for L, t in enumerate(c["indexer_types"][:NL]) if t == "full"))
    attention = SparseMLA(int(c["num_attention_heads"]), int(c["q_lora_rank"]), int(c["kv_lora_rank"]), int(c["qk_rope_head_dim"]),
                          int(c["qk_nope_head_dim"]), int(c["v_head_dim"]), indexer)
    moe = MoE(int(c["n_routed_experts"]), int(c["num_experts_per_tok"]), float(c["routed_scaling_factor"]),
              int(c["moe_intermediate_size"]), int(c.get("n_shared_experts") or 0))
    return ModelDescription(str(c["model_type"]), int(c["hidden_size"]), int(c["vocab_size"]), float(c["rms_norm_eps"]),
                            int(c["max_position_embeddings"]), bool(c.get("tie_word_embeddings", False)), attention,
                            MLP(int(c["intermediate_size"])), tuple("dense" if i < dense else "moe" for i in range(NL)), moe,
                            int(c.get("num_nextn_predict_layers") or 0), _fp8_block(c))


def _dense(c: Mapping[str, Any], family: Mapping[str, Any]) -> ModelDescription:
    H, NH = int(c["hidden_size"]), int(c["num_attention_heads"])
    act = str(c.get("hidden_act", "silu"))
    rules = family.get("rules") or {}
    bias_key = rules.get("qkv_bias_key")
    other = [f for f, on in (
        ("its family's own facts", bool(family.get("facts"))), ("a per-head q/k norm", "qk_norm" in rules),
        ("attention biases", bool(rules.get("qkv_bias") or bias_key and c.get(bias_key))), ("MLP biases", bool(c.get("mlp_bias"))),
        ("a sliding window", bool(c.get("sliding_window")) and c.get("use_sliding_window", True) is not False),
        (f"activation {act!r}", act != "silu"), ("a partial rotary width", c.get("partial_rotary_factor", 1) != 1),
        ("a block-scaled FP8 checkpoint", _fp8_block(c) is not None),
        ("another quantization", bool(c.get("quantization_config")) and _fp8_block(c) is None)) if on]
    if other:
        raise Undescribed(f"{c.get('model_type')}: " + ", ".join(other))
    NL = int(c["num_hidden_layers"])
    return ModelDescription(str(c["model_type"]), H, int(c["vocab_size"]), float(c["rms_norm_eps"]), int(c["max_position_embeddings"]),
                            bool(c.get("tie_word_embeddings", False)),
                            Attention(NH, int(c.get("num_key_value_heads") or NH), int(c.get("head_dim") or H // NH)),
                            MLP(int(c["intermediate_size"]), act), ("dense",) * NL)


#: the describer of each constructor `FAMILY_FACTS` names
_BY_ARCH = {"dense": _dense, "dsa-moe": lambda c, family: _sparse_mla(c)}


def describe(hf_config: Mapping[str, Any]) -> ModelDescription:
    """The description of the checkpoint whose `config.json` is ``hf_config``; `Undescribed` for a family or a structure no
    block describes, `KeyError` for a key its family's blocks read and the config lacks."""
    family = FAMILY_FACTS.get(str(hf_config.get("model_type", "")).lower())
    by = _BY_ARCH.get(str((family or {}).get("arch")))
    if family is None or by is None:
        raise Undescribed(f"model_type {hf_config.get('model_type')!r}: no description of its constructor")
    return by(hf_config, family)
