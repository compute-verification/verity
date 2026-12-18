"""The model as one rank runs it, described from its checkpoint's config.json; every structural refusal is here."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, NoReturn

from ..configuration import Checkpoint
from ..errors import Refused
from .architectures import LLAMA3_ROPE, VOCAB_PADDING, Architecture, Derived


@dataclass(frozen=True, kw_only=True)
class Llama3Scaling:
    """The wavelength blend of Llama 3's rotary frequencies."""

    factor: float
    low_freq_factor: float
    high_freq_factor: float
    original_positions: int


@dataclass(frozen=True, kw_only=True)
class Rope:
    """Rotary position embedding over the first ``dim`` dimensions of a head at ``base``, its table over
    ``positions`` positions; ``interleaved`` pairs adjacent dimensions, else the two halves."""

    base: float
    dim: int
    interleaved: bool
    positions: int
    scaling: Llama3Scaling | None


@dataclass(frozen=True, kw_only=True)
class WeightFormat:
    """How the checkpoint stores its weights: ``dtype`` its unquantized tensors; ``block`` the (rows, columns) one
    scale covers where its linears are float8_e4m3fn with float32 block scales, None where they are ``dtype``."""

    dtype: Literal["bfloat16", "float16"]
    block: tuple[int, int] | None

    @property
    def format(self) -> str:
        """The dispatch format of a quantized linear's weights: ``dtype``, or ``fp8_block<rows>``."""
        return self.dtype if self.block is None else f"fp8_block{self.block[0]}"


@dataclass(frozen=True, kw_only=True)
class Attention:
    """Grouped-query attention at the rank: its own ``heads`` and ``kv_heads``; ``bias`` on the q/k/v projection,
    ``out_bias`` on the output's; ``window`` the keys a query sees, None for all; ``softcap`` the logits' cap, None for
    none; ``scale`` the logits' scale; ``reduces`` where its output projection sums across the ranks itself, rather
    than leaving the sum to the norm after it."""

    kind: ClassVar[str] = "gqa"
    heads: int
    kv_heads: int
    head_dim: int
    qk_norm: Literal["none", "head", "all"]
    bias: bool
    out_bias: bool
    window: int | None
    softcap: float | None
    scale: float
    reduces: bool


@dataclass(frozen=True, kw_only=True)
class Indexer:
    """Sparse attention's key selector: ``topk`` keys a query; ``own`` is False where the layer reuses an earlier
    layer's selection; ``eps`` its key norm's."""

    heads: int
    dim: int
    topk: int
    own: bool
    interleaved: bool
    eps: float


@dataclass(frozen=True, kw_only=True)
class SparseMLA:
    """Multi-head latent attention over the keys its indexer selects, at the rank; ``reduces`` as `Attention`'s."""

    kind: ClassVar[str] = "sparse_mla"
    heads: int
    q_latent: int
    kv_latent: int
    rope: int
    nope: int
    v_head: int
    scale: float
    indexer: Indexer
    reduces: bool


@dataclass(frozen=True, kw_only=True)
class MLP:
    """``width`` at the rank; ``gated`` multiplies the activation of one projection by another; ``reduces`` where its
    down projection sums across the ranks itself."""

    kind: ClassVar[str] = "mlp"
    width: int
    activation: Literal["silu", "gelu", "gelu_tanh"]
    gated: bool
    bias: bool
    reduces: bool


@dataclass(frozen=True, kw_only=True)
class MoE:
    """Routed experts, ``topk`` a token among ``experts``, their weights times ``scale``, with ``shared`` shared
    experts; ``width`` is an expert's at the rank; ``reduces`` where the block sums its output across the ranks itself,
    rather than leaving the sum to the norm after it."""

    kind: ClassVar[str] = "moe"
    experts: int
    topk: int
    scale: float
    width: int
    shared: int
    renormalize: bool
    router: Literal["softmax", "sigmoid_bias"]
    reduces: bool


@dataclass(frozen=True, kw_only=True)
class Layer:
    """``norms`` 4 also norms each block's output; ``parallel`` where both blocks read the layer's input."""

    attention: Attention | SparseMLA
    ffn: MLP | MoE
    norms: Literal[2, 4]
    parallel: bool


@dataclass(frozen=True, kw_only=True)
class Model:
    """One checkpoint at rank ``rank`` of ``world``; ``draft`` is the layer that drafts tokens, None without one.
    ``vocab_rows`` are the rank's rows of the embedding and LM head; ``embed_scale`` multiplies the embedding by
    sqrt(hidden); ``logit_softcap`` caps the logits, None for none."""

    architecture: str
    parameters: Mapping[str, str]
    vocab: int
    vocab_rows: int
    hidden: int
    layers: tuple[Layer, ...]
    draft: Layer | None
    tied_embeddings: bool
    eps: float
    norm: Literal["rms", "rms_plus_one", "layer"]
    embed_scale: bool
    logit_softcap: float | None
    rope: Rope
    weights: WeightFormat
    world: int
    rank: int


def _refuse(detail: str) -> NoReturn:
    raise Refused("undescribed-model", detail)


class _Reader:
    def __init__(self, config: Mapping[str, object], arch: Architecture) -> None:
        self.config, self.arch = config, arch

    def raw(self, key: str) -> object:
        value: object = self.config
        for part in key.split("."):
            value = value.get(part) if isinstance(value, Mapping) else None
        return value

    def get(self, field: str) -> object:
        key = self.arch.keys[field]
        for k in key.keys:
            if (value := self.raw(k)) is not None:
                return value
        if key.fallback is None:
            _refuse(f"config.json states none of {', '.join(key.keys)}")
        return key.fallback

    def integer(self, field: str) -> int:
        value = self.get(field)
        if type(value) is not int:
            _refuse(f"{field} is {value!r}, not an integer")
        return value

    def number(self, field: str) -> float:
        value = self.get(field)
        if type(value) not in (int, float):
            _refuse(f"{field} is {value!r}, not a number")
        return float(value)  # type: ignore[arg-type]

    def flag(self, field: str) -> bool:
        value = self.get(field)
        if type(value) is not bool:
            _refuse(f"{field} is {value!r}, not a boolean")
        return value


_ACTIVATIONS: Mapping[str, Literal["silu", "gelu", "gelu_tanh"]] = {
    "silu": "silu", "gelu": "gelu", "gelu_pytorch_tanh": "gelu_tanh"}
_DTYPES: Mapping[object, Literal["bfloat16", "float16"]] = {"bfloat16": "bfloat16", "float16": "float16"}


def _split(total: int, world: int, what: str) -> int:
    if total % world:
        raise Refused("indivisible", f"{what} = {total} among {world} ranks")
    return total // world


def expert_block(block: int, width: int, hidden: int) -> int:
    """The block of a rank's FP8 expert scales, vLLM's refine_fp8_moe_block_shape: the checkpoint's where it divides
    the expert width at the rank, else gcd(block, width, hidden) when at least 32. Refused ``indivisible`` else."""
    if width % block == 0:
        return block
    if (g := math.gcd(block, width, hidden)) < 32:
        raise Refused("indivisible", f"the experts' width {width} at the rank has no FP8 scale block (gcd {g})")
    return g


def _weights(r: _Reader, moe: bool) -> WeightFormat:
    dtype = _DTYPES.get(r.get("dtype"))
    if dtype is None:
        _refuse(f"dtype {r.get('dtype')!r}")
    q = r.raw("quantization_config")
    if q is None:
        return WeightFormat(dtype=dtype, block=None)
    if not isinstance(q, Mapping):
        _refuse(f"quantization_config {q!r}")
    stated = {k: q.get(k) for k in ("quant_method", "fmt", "activation_scheme")}
    if stated != {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic"}:
        _refuse(f"quantization {stated}: only block-scaled dynamic e4m3 FP8 is described")
    block = q.get("weight_block_size")
    if not (isinstance(block, list) and len(block) == 2 and block[0] == block[1] and type(block[0]) is int
            and block[0] > 0 and block[0] % 32 == 0):
        _refuse(f"weight_block_size {block!r} is not a square block of a multiple of 32")
    kept = q.get("modules_to_not_convert") or []
    if not isinstance(kept, list):
        _refuse(f"modules_to_not_convert {kept!r}")
    routers = (r.arch.parameters["router"].removesuffix(".weight"),) if moe else ()
    allowed = ("lm_head", "embed_tokens", "norm", "norm.bias", "e_score_correction_bias", *r.arch.unquantized,
               *r.arch.unbuilt, *routers)
    mixed = [m for m in kept if not (isinstance(m, str) and m.endswith(allowed))]
    if mixed:
        _refuse(f"modules_to_not_convert keeps linears unquantized: {mixed[:3]}")
    for suffix in r.arch.unquantized:
        if not any(isinstance(m, str) and m.endswith(suffix) for m in kept):
            _refuse(f"an FP8 {suffix}, which vLLM builds unquantized")
    if routers and sum(1 for m in kept if isinstance(m, str) and m.endswith(routers)) < r.integer("layers") - (
            r.integer("dense_layers") if r.arch.ffn == "mlp_then_moe" else 0):
        _refuse("an FP8 MoE router, which vLLM builds unquantized")
    return WeightFormat(dtype=dtype, block=(block[0], block[0]))


def _rope(r: _Reader, attention: Attention | SparseMLA) -> Rope:
    scaling = r.raw("rope_scaling") or r.raw("rope_parameters")
    kind = scaling.get("rope_type", scaling.get("type", "default")) if isinstance(scaling, Mapping) else "default"
    llama3 = None
    if kind == LLAMA3_ROPE and r.arch.attention == "gqa":
        assert isinstance(scaling, Mapping)
        stated = [scaling.get(k) for k in ("factor", "low_freq_factor", "high_freq_factor")]
        original = scaling.get("original_max_position_embeddings")
        if not all(type(v) in (int, float) for v in stated) or type(original) is not int:
            _refuse(f"{kind} rope scaling {dict(scaling)!r}")
        factor, low, high = (float(v) for v in stated)  # type: ignore[arg-type]
        llama3 = Llama3Scaling(factor=factor, low_freq_factor=low, high_freq_factor=high, original_positions=original)
    elif kind != "default":
        _refuse(f"rope_type {kind!r}")
    dim = attention.rope if isinstance(attention, SparseMLA) else int(attention.head_dim * r.number("rope_fraction"))
    return Rope(base=r.number("theta"), dim=dim, interleaved=r.arch.rope_interleaved, positions=r.integer("positions"),
                scaling=llama3)


def _gqa(r: _Reader, world: int) -> Mapping[int, Attention]:
    heads, kv = r.integer("heads"), r.integer("kv_heads")
    derived = r.get("head_dim")
    head_dim = r.integer("hidden") // heads if isinstance(derived, Derived) else r.integer("head_dim")
    softcap = r.number("softcap") if "softcap" in r.arch.keys else 0.0
    scale = (r.number("query_scalar") if "query_scalar" in r.arch.keys else head_dim) ** -0.5
    window = r.integer("window") if r.arch.window != "none" else 0
    types = r.raw("layer_types")
    if isinstance(types, list) and len(types) < r.integer("layers"):
        _refuse(f"layer_types has {len(types)} entries for {r.integer('layers')} layers")

    def attention(layer: int) -> Attention:
        if isinstance(types, list):
            slides = types[layer] == "sliding_attention"
        else:
            slides = r.arch.window == "all" or layer % 2 == 0
        return Attention(heads=_split(heads, world, "num_attention_heads"),
                         kv_heads=1 if kv < world and world % kv == 0 else _split(kv, world, "num_key_value_heads"),
                         head_dim=head_dim, qk_norm=r.arch.qk_norm, bias=r.flag("qkv_bias"), out_bias=r.flag("o_bias"),
                         window=window if window and slides else None, softcap=softcap or None, scale=scale,
                         reduces=r.flag("attention_reduces"))

    return {layer: attention(layer) for layer in range(r.integer("layers"))}


def _sparse_mla(r: _Reader, world: int, layers: int) -> Mapping[int, SparseMLA]:
    freq, offset, n = r.integer("index_freq"), r.integer("index_offset"), r.integer("layers")
    own = {layer: layer >= n or max(layer - offset + 1, 0) % freq == 0 for layer in range(layers)}
    stated = r.get("indexer_types")
    if isinstance(stated, list) and [kind == "full" for kind in stated[:r.integer("layers")]] != [
            own[layer] for layer in range(r.integer("layers"))]:
        _refuse("indexer_types disagrees with index_topk_freq and index_skip_topk_offset, which vLLM reads")
    nope, rope = r.integer("nope"), r.integer("rope")
    return {layer: SparseMLA(heads=_split(r.integer("heads"), world, "num_attention_heads"), q_latent=r.integer("q_latent"),
                             kv_latent=r.integer("kv_latent"), rope=rope, nope=nope, v_head=r.integer("v_head"),
                             scale=(nope + rope) ** -0.5, reduces=r.flag("attention_reduces"),
                             indexer=Indexer(heads=r.integer("index_heads"), dim=r.integer("index_dim"),
                                             topk=r.integer("index_topk"), own=own[layer],
                                             interleaved=r.flag("index_interleaved"), eps=r.number("index_eps")))
            for layer in range(layers)}


def _mlp(r: _Reader, world: int) -> MLP:
    activation = _ACTIVATIONS.get(str(r.get("activation")))
    if activation is None:
        _refuse(f"hidden activation {r.get('activation')!r}")
    return MLP(width=_split(r.integer("width"), world, "intermediate_size"), activation=activation, gated=r.arch.gated,
               bias=r.flag("mlp_bias"), reduces=r.flag("mlp_reduces"))


def _moe(r: _Reader, world: int) -> MoE:
    assert r.arch.router is not None
    return MoE(experts=r.integer("experts"), topk=r.integer("topk"), scale=r.number("routed_scale"),
               width=_split(r.integer("moe_width"), world, "the experts' width"), shared=r.integer("shared"),
               renormalize=r.flag("renormalize"), router=r.arch.router, reduces=r.flag("moe_reduces"))


def describe(config_json: bytes, checkpoint: Checkpoint, world: int, rank: int,
             architectures: Mapping[str, Architecture]) -> Model:
    """The model ``config_json`` states, at ``rank`` of ``world``, as ``architectures`` describe each model type. Refused ``undescribed-model`` for a config.json that
    is not ``checkpoint``'s or that no architecture describes, naming the key, and ``indivisible`` naming the width."""
    if hashlib.sha512(config_json).hexdigest() != checkpoint.config_sha512:
        _refuse(f"config.json is not {checkpoint.repo}'s at {checkpoint.revision}")
    if not 0 <= rank < world:
        raise Refused("configuration-malformed", f"rank {rank} of {world}")
    try:
        config = json.loads(config_json)
    except ValueError as e:
        _refuse(f"config.json is not JSON: {e}")
    if not isinstance(config, dict):
        _refuse("config.json is not an object")
    arch = architectures.get(str(config.get("model_type")))
    if arch is None:
        _refuse(f"model_type {config.get('model_type')!r}")
    if config.get("architectures") != [arch.vllm_class]:
        _refuse(f"architectures {config.get('architectures')!r} for model_type {arch.model_type!r}")
    for key, values in arch.requires.items():
        if not any(config.get(key) == v and type(config.get(key)) is type(v) for v in values):
            _refuse(f"{key} = {config.get(key)!r}")
    r = _Reader(config, arch)
    n = r.integer("layers")
    draft_layers = r.integer("draft_layers") if "draft_layers" in arch.keys else 0
    if draft_layers > 1:
        _refuse(f"{draft_layers} draft layers")
    if draft_layers and not r.flag("index_share"):
        _refuse("index_share_for_mtp_iteration unset: later draft passes would run their own indexer")
    attentions: Mapping[int, Attention | SparseMLA] = (
        _sparse_mla(r, world, n + draft_layers) if arch.attention == "sparse_mla" else _gqa(r, world))
    first_moe = n if arch.ffn == "mlp" else 0 if arch.ffn == "moe" else r.integer("dense_layers")
    mlp = _mlp(r, world) if first_moe else None
    moe = _moe(r, world) if first_moe < n or draft_layers else None
    parallel = r.flag("parallel") if "parallel" in arch.keys else False

    def layer(i: int) -> Layer:
        ffn = mlp if i < first_moe else moe
        assert ffn is not None
        return Layer(attention=attentions[i], ffn=ffn, norms=arch.norms, parallel=parallel)

    weights = _weights(r, moe is not None)
    if weights.block is not None:
        _fp8_divides(weights.block[0], world, attentions[0], mlp, moe)
        if moe is not None:
            expert_block(weights.block[0], moe.width, r.integer("hidden"))
    vocab = r.integer("vocab")
    final = r.number("final_softcap") if "final_softcap" in arch.keys else 0.0
    return Model(architecture=arch.model_type, parameters=arch.parameters, vocab=vocab, hidden=r.integer("hidden"),
                 vocab_rows=_split(-(-vocab // VOCAB_PADDING) * VOCAB_PADDING, world, "the padded vocabulary"),
                 layers=tuple(layer(i) for i in range(n)), draft=layer(n) if draft_layers else None,
                 tied_embeddings=r.flag("tied"), eps=r.number("eps"), norm=arch.norm, embed_scale=arch.embed_scale,
                 logit_softcap=final or None, rope=_rope(r, attentions[0]), weights=weights, world=world, rank=rank)


def _fp8_divides(block: int, world: int, attention: Attention | SparseMLA, mlp: MLP | None, moe: MoE | None) -> None:
    """vLLM's FP8 block rule: a row-split linear's input at the rank, and each output part of a column-split linear, or
    of a merged unsplit one but its last, is a whole number of blocks."""
    split = world > 1
    rows: dict[str, int] = {}
    parts: dict[str, tuple[int, ...]] = {}
    if isinstance(attention, SparseMLA):
        a = attention
        rows["o_proj"] = a.heads * a.v_head
        parts["fused_qkv_a_proj"] = (a.q_latent, a.kv_latent + a.rope)
        if split:
            parts |= {"q_b_proj": (a.heads * (a.nope + a.rope),), "kv_b_proj": (a.heads * (a.nope + a.v_head),)}
    else:
        rows["o_proj"] = attention.heads * attention.head_dim
        parts["qkv_proj"] = (attention.heads * attention.head_dim, *(2 * (attention.kv_heads * attention.head_dim,)))
    if mlp is not None:
        rows["down_proj"] = mlp.width
        parts["gate_up_proj"] = (mlp.width, mlp.width) if mlp.gated else (mlp.width,)
    if moe is not None and moe.shared:
        rows["shared_experts.down_proj"] = moe.width * moe.shared
        parts["shared_experts.gate_up_proj"] = (moe.width * moe.shared,) * 2
    checked = [(f"{name}'s input at the rank", width) for name, width in rows.items() if split]
    checked += [(f"{name}'s output part", width) for name, sizes in parts.items()
                for width in (sizes if split and name != "fused_qkv_a_proj" else sizes[:-1])]
    for what, width in checked:
        if width % block:
            raise Refused("indivisible", f"{what} = {width} is not a whole number of FP8 blocks of {block}")
