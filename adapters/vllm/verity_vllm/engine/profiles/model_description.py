"""An architecture as the compiler, the dispatch and replay read it: its decoder layers in order, each its attention and
feed-forward blocks, read from a checkpoint's `config.json` and its family's facts (`configuration`, `describe`)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from verity.circuits.types import RecordType
from verity_vllm.engine.profiles import family_facts as FF

__all__ = ["MLP", "Attention", "Indexer", "Layer", "ModelDescription", "MoE", "SparseMLA", "Undescribed", "configuration", "describe",
           "effective_sliding_window", "moe_width_key", "rank_hf_config", "sharded_keys"]


class Undescribed(ValueError):
    """The checkpoint has a structure no block describes; the message names it."""


@dataclass(frozen=True)
class Attention:
    """Grouped-query attention: NH query heads, KVH key/value heads, each D wide, rotated over its first ``rotary`` widths;
    ``bias`` on the q/k/v projection, ``qk_norm`` a per-head norm of q and k, ``window`` a sliding window, ``softcap`` the
    logits' cap, ``scale`` the query scalar where it is not D, ``clip`` the q/k/v clip."""
    NH: int
    KVH: int
    D: int
    rotary: int
    bias: bool = False
    qk_norm: bool = False
    window: int | None = None
    softcap: float | None = None
    scale: float | None = None
    clip: float | None = None


@dataclass(frozen=True)
class Indexer:
    """The sparse attention's key selector: ``heads`` of ``dim``, selecting ``topk`` keys; ``own`` whether its layer computes
    the selection (else it reuses an earlier layer's)."""
    heads: int
    dim: int
    topk: int
    own: bool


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

    @property
    def scale(self) -> float:
        return float(self.NOPE + self.R) ** -0.5


@dataclass(frozen=True)
class MLP:
    """The MLP of ``width``, gated unless ``act`` is ungated (GPT-NeoX's ``gelu``); ``bias`` on its projections."""
    width: int
    act: str = "silu"
    bias: bool = False


@dataclass(frozen=True)
class MoE:
    """Routed experts: E experts of ``width``, ``topk`` a token, their sum scaled by ``scale``, beside ``shared`` shared ones;
    ``renormalize`` whether the top-k weights are renormalized."""
    E: int
    topk: int
    scale: float
    width: int
    shared: int
    renormalize: bool = True


@dataclass(frozen=True)
class Layer:
    """One decoder layer: its attention, then its feed-forward block, each after a norm; ``norms`` per layer (two, or four
    where each block's output is normed too); ``parallel`` where both blocks read the layer's input."""
    attention: Attention | SparseMLA
    ffn: MLP | MoE
    norms: int = 2
    parallel: bool = False


@dataclass(frozen=True)
class ModelDescription:
    """``layers`` in order, ``draft`` the multi-token-prediction layers; ``norm`` ``rms``, ``rms_plus_one`` (x * (1 + w)) or
    ``layer``; ``embed_scale`` whether the embedding is scaled by sqrt(H); ``fused_embed_norm`` whether one launch computes
    the embedding and layer 0's input norm at one rank; ``weights`` the linears' format, as `dispatch` names formats.
    ``config`` is the configuration it was read from (`configuration` at one rank), ``source`` its `config.json`."""
    model_type: str
    H: int
    V: int
    EPS: float
    max_pos: int
    tie: bool
    rope_theta: float
    layers: tuple[Layer, ...]
    draft: tuple[Layer, ...] = ()
    norm: str = "rms"
    embed_scale: bool = False
    logit_softcap: float | None = None
    rope_scaling: Mapping[str, Any] | None = field(default=None, compare=False)
    fused_embed_norm: bool = False
    weights: str = "bf16"
    config: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)
    source: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def NL(self) -> int:
        return len(self.layers)

    @property
    def fp8_block(self) -> int | None:
        """The block of a block-scaled FP8 checkpoint."""
        return int(self.weights.removeprefix("fp8_block")) if self.weights.startswith("fp8_block") else None

    @property
    def first_moe(self) -> int:
        """The number of layers before the first MoE layer."""
        return next((L for L, layer in enumerate(self.layers) if isinstance(layer.ffn, MoE)), self.NL)

    def weights_type(self, world: int, kv_cache_dtype: str, scale_layout: str) -> RecordType:
        """The weights one rank of ``world`` registers (`program.model.weights_type`), the block-FP8 scales in ``scale_layout``
        and, under ``kv_cache_dtype`` fp8 on latent attention, the cache's ``k_scale``."""
        from verity_vllm.program.model import weights_type
        C, _ = configuration(self.source, world=world)
        if any(isinstance(layer.attention, SparseMLA) for layer in self.layers):
            if kv_cache_dtype not in ("auto", "fp8", "fp8_ds_mla"):
                raise ValueError(f"kv_cache_dtype={kv_cache_dtype!r}: only fp8 on an MLA family has a weights field")
            if len(self.draft) > 1:
                raise Undescribed(f"{self.model_type}: {len(self.draft)} draft layers (the draft weights are one layer's)")
            C["KV_CACHE_FP8"], C["DRAFT_LAYER"] = kv_cache_dtype != "auto", bool(self.draft)
            if self.fp8_block is not None and scale_layout != "f32_blocks":
                C["FP8_WEIGHT_SCALES"] = scale_layout
        elif kv_cache_dtype != "auto":
            raise ValueError(f"kv_cache_dtype={kv_cache_dtype!r}: only fp8 on an MLA family has a weights field")
        return weights_type(C)


def moe_width_key(cfg: Mapping[str, Any]) -> str | None:
    k = FF.facts_for(dict(cfg)).get("moe_width_key")
    return k if k and cfg.get(k) is not None else None


def sharded_keys(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """The HF keys vLLM's parallel layers divide by the world: heads, kv heads, the MLP (or expert) width, the vocabulary."""
    return ("num_attention_heads", "num_key_value_heads", moe_width_key(cfg) or "intermediate_size", "vocab_size")


def rank_hf_config(cfg: Mapping[str, Any], world: int) -> dict[str, Any]:
    """The rank-local HF configuration (`world` = 1: the full one, with the experts' width as `intermediate_size` for MoE families)."""
    out = dict(cfg)
    if "num_key_value_heads" not in out or out["num_key_value_heads"] is None:
        out["num_key_value_heads"] = out["num_attention_heads"]
    if world > 1:
        if not out.get("head_dim"):
            out["head_dim"] = int(out["hidden_size"]) // int(out["num_attention_heads"])   # the FULL model's head width: a rank keeps it
        for k in sharded_keys(cfg):
            if k == "num_key_value_heads" and out[k] < world and world % out[k] == 0:
                out[k] = 1          # QKVParallelLinear: each key/value head on world // heads ranks (num_kv_head_replicas)
                continue
            if out[k] % world:
                raise ValueError(f"{k}={out[k]} is not divisible by the world {world}")
            out[k] = out[k] // world
    mk = moe_width_key(cfg)
    if mk:
        out["intermediate_size"] = out[mk]
    return out


def effective_sliding_window(cfg: Mapping[str, Any]) -> int | None:
    """The `sliding_window` vLLM's model code sees: the config key, unless the family gates it (Qwen2's `use_sliding_window: false`)."""
    gate = FF.FAMILY_FACTS.get(FF.family_of(dict(cfg)), {}).get("sliding_window_gate")
    if gate is not None and not cfg.get(gate):
        return None
    return cfg.get("sliding_window") or None


def quant_contract(cfg: Mapping[str, Any], arch: str) -> dict[str, Any] | None:
    """The checkpoint quantization `config_of` validates: sparse attention's family keeps its DSA projections, norms, biases,
    embeddings, LM head and MoE gates in their served non-FP8 dtypes, so of its kept modules only the routers are stated."""
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict) or arch != "dsa-moe":
        return qc
    routers = [f"model.layers.{n}.mlp.gate" for n in range(int(cfg.get("num_hidden_layers") or 0))]
    return {**qc, "modules_to_not_convert": routers}


def configuration(cfg: Mapping[str, Any], *, world: int = 1, repo: str | None = None,
                  revision: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """`(C, provenance)`: `program.model.config_of` over the rank-local ``cfg`` at one rank of ``world`` with its family's rules and
    facts (`family_facts`), and for sparse latent attention its derived widths, dense MLP width and indexer layers."""
    fam = FF.facts_for(dict(cfg))
    from verity_vllm.program import model as analytic
    rcfg = rank_hf_config(cfg, world)
    analytic_cfg = dict(rcfg)
    analytic_cfg["quantization_config"] = quant_contract(rcfg, fam["arch"])
    rules = {FF.family_of(dict(cfg)): fam["rules"]}
    # the facts read C (sqrt(H), the rotary width): two passes
    C0, _ = analytic.config_of(analytic_cfg, model=repo, revision=revision, family_rules=rules)
    hand, hprov = FF.resolve_facts(rcfg, C0)
    C, prov = analytic.config_of(analytic_cfg, model=repo, revision=revision, family_rules=rules, hand=hand)
    if rcfg.get("quantization_config"):
        C["quantization_config"] = dict(rcfg["quantization_config"])
    prov.update({k: v for k, v in hprov.items() if k in C})
    C["ROPE_THETA"] = float(C["ROPE_THETA"])                            # config.json writes 100000 or 100000.0; the profiles always said float
    if fam["arch"] == "dsa-moe":
        # the prefill FA2 call sees q / k at qk_nope + qk_rope and v padded to it; the decode path never reads D
        C["D"], prov["D"] = int(C["QK_NOPE"]) + int(C["QK_ROPE"]), "derived"
        C["ROT"], prov["ROT"] = int(C["QK_ROPE"]), "derived"
        C["QKV"], prov["QKV"] = int(C["Q_LORA"]) + int(C["KV_LORA"]) + int(C["QK_ROPE"]), "derived"
        if int(cfg["intermediate_size"]) % world:
            raise ValueError(f"intermediate_size={cfg['intermediate_size']} is not divisible by the world {world}")
        C["I_DENSE"], prov["I_DENSE"] = int(cfg["intermediate_size"]) // world, "hf-config"
        indexer_types = tuple(cfg.get("indexer_types") or ())
        if indexer_types:
            if len(indexer_types) < int(C["NL"]):
                raise ValueError(f"indexer_types has {len(indexer_types)} entries for NL={C['NL']}")
            C["INDEXER_LAYERS"], prov["INDEXER_LAYERS"] = tuple(i for i, kind in enumerate(indexer_types[:int(C["NL"])])
                                                                if kind == "full"), "hf-config"
    return C, prov


def _sparse_mla(cfg: Mapping[str, Any], C: Mapping[str, Any]) -> dict[str, Any]:
    own = frozenset(C["INDEXER_LAYERS"])

    def attention(own_indexer: bool) -> SparseMLA:
        return SparseMLA(int(C["NH"]), int(C["Q_LORA"]), int(C["KV_LORA"]), int(C["QK_ROPE"]), int(C["QK_NOPE"]), int(C["V_HEAD"]),
                         Indexer(int(C["INDEX_HEADS"]), int(C["INDEX_HEAD_DIM"]), int(C["INDEX_TOPK"]), own_indexer))
    moe = MoE(int(C["NUM_EXPERTS"]), int(C["TOPK"]), float(C["ROUTED_SCALING_FACTOR"]), int(C["I"]), int(C["SHARED_EXPERTS"]),
              bool(C["RENORMALIZE"]))
    dense = MLP(int(C["I_DENSE"]))
    layers = tuple(Layer(attention(L in own), dense if L < int(C["FIRST_DENSE"]) else moe) for L in range(int(C["NL"])))
    draft = (Layer(attention(True), moe),) * int(cfg.get("num_nextn_predict_layers") or 0)
    return {"layers": layers, "draft": draft, "fused_embed_norm": True}


def _decoder(cfg: Mapping[str, Any], C: Mapping[str, Any]) -> dict[str, Any]:
    from verity_vllm.program.model import rotary_dim
    window = effective_sliding_window(cfg)
    act = str(C.get("hidden_act") or cfg.get("hidden_act") or "silu")
    softcap = C.get("attn_logit_softcapping")
    scalar = C.get("query_pre_attn_scalar")

    types = cfg.get("layer_types")
    even = FF.facts_for(dict(cfg)).get("sliding_layers") == "even"

    def attention(L: int) -> Attention:
        windowed = window is not None and (types[L] == "sliding_attention" if types else not even or L % 2 == 0)
        return Attention(int(C["NH"]), int(C["KVH"]), int(C["D"]), rotary_dim(dict(C)), bool(C["BIAS"]), bool(C.get("QK_NORM")),
                         int(window) if window is not None and windowed else None, None if softcap is None else float(softcap),
                         None if scalar is None else float(scalar), C.get("CLIP_QKV"))
    if C.get("NUM_EXPERTS"):
        ffn: MLP | MoE = MoE(int(C["NUM_EXPERTS"]), int(C["TOPK"]), 1.0, int(C["I"]), int(C.get("SHARED_EXPERTS") or 0),
                             bool(C.get("RENORMALIZE", True)))
    else:
        ffn = MLP(int(C["I"]), act, bool(C.get("dense_bias") or cfg.get("mlp_bias")))
    norms, parallel = int(C.get("layer_norms") or 2), bool(C.get("use_parallel_residual"))
    final = C.get("final_logit_softcapping")
    return {"layers": tuple(Layer(attention(L), ffn, norms, parallel) for L in range(int(C["NL"]))),
            "norm": "layer" if C.get("NORM") == "layernorm" else "rms_plus_one" if C.get("rmsnorm_plus_one") else "rms",
            "embed_scale": C.get("embed_normalizer") is not None, "logit_softcap": None if final is None else float(final)}


def describe(hf_config: Mapping[str, Any]) -> ModelDescription:
    """The description of the checkpoint whose `config.json` is ``hf_config``; `ValueError` for a family the facts table does
    not list, `KeyError` for a key its family's blocks read and the config lacks."""
    C, _ = configuration(hf_config)
    blocks = (_sparse_mla if FF.facts_for(dict(hf_config))["arch"] == "dsa-moe" else _decoder)(hf_config, C)
    return ModelDescription(str(hf_config["model_type"]), int(C["H"]), int(C["V"]), float(C["EPS"]), int(C["MAX_POS"]),
                            bool(C["tie_word_embeddings"]), float(C["ROPE_THETA"]), rope_scaling=C.get("rope_scaling"),
                            weights=f"fp8_block{C['FP8_BLOCK']}" if C.get("FP8_BLOCK") else "int8" if C.get("INT8_EXACT") else "bf16",
                            config=C, source=dict(hf_config), **blocks)
