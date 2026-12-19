"""The model as one rank runs it, described from its checkpoint's config.json; every structural refusal is here."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, NoReturn, Protocol, runtime_checkable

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


class Block(Protocol):
    """One block of a layer at the rank, of the kind its key in `Extensions.blocks` names: ``reduces`` where it sums
    its output across the ranks itself; ``unquantized`` the roles vLLM builds unquantized in an FP8 checkpoint."""

    @property
    def kind(self) -> str: ...

    @property
    def reduces(self) -> bool: ...

    @property
    def unquantized(self) -> tuple[str, ...]: ...

    def fp8(self, block: int, world: int, hidden: int) -> None:
        """Refused ``width-indivisible`` where vLLM's FP8 block rule (`whole_blocks`) fails at ``world`` ranks."""
        ...


@runtime_checkable
class AttentionBlock(Block, Protocol):
    """A block in the attention's place: rotary over its first ``rotary`` dimensions of a head, which takes the
    rope_types ``rope_scalings`` besides the default."""

    @property
    def rotary(self) -> int: ...

    @property
    def rope_scalings(self) -> tuple[str, ...]: ...


def whole_blocks(block: int, world: int, rows: Mapping[str, int], parts: Mapping[str, tuple[int, ...]],
                 replicated: tuple[str, ...] = ()) -> None:
    """vLLM's FP8 block rule: a row-split linear's input at the rank (``rows``), and each output part of a column-split
    linear (``parts``), or of a merged unsplit one (``replicated`` or ``world`` 1) but its last, is a whole number of
    blocks. Refused ``width-indivisible`` else."""
    split = world > 1
    checked = [(f"{name}'s input at the rank", width) for name, width in rows.items() if split]
    checked += [(f"{name}'s output part", width) for name, sizes in parts.items()
                for width in (sizes if split and name not in replicated else sizes[:-1])]
    for what, width in checked:
        if width % block:
            raise Refused("width-indivisible", f"{what} = {width} is not a whole number of FP8 blocks of {block}")


@dataclass(frozen=True, kw_only=True)
class Attention:
    """Grouped-query attention at the rank: its own ``heads`` and ``kv_heads``; ``bias`` on the q/k/v projection,
    ``out_bias`` on the output's; ``window`` the keys a query sees, None for all; ``softcap`` the logits' cap, None for
    none; ``scale`` the logits' scale; ``reduces`` where its output projection sums across the ranks itself, rather
    than leaving the sum to the norm after it."""

    kind: ClassVar[str] = "gqa"
    rope_scalings: ClassVar[tuple[str, ...]] = (LLAMA3_ROPE,)
    unquantized: ClassVar[tuple[str, ...]] = ()
    heads: int
    kv_heads: int
    head_dim: int
    rotary: int
    qk_norm: Literal["none", "head", "all"]
    bias: bool
    out_bias: bool
    window: int | None
    softcap: float | None
    scale: float
    reduces: bool

    def fp8(self, block: int, world: int, hidden: int) -> None:
        d = self.head_dim
        whole_blocks(block, world, {"o_proj": self.heads * d}, {"qkv_proj": (self.heads * d, *(2 * (self.kv_heads * d,)))})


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
    rope_scalings: ClassVar[tuple[str, ...]] = ()
    unquantized: ClassVar[tuple[str, ...]] = ()
    heads: int
    q_latent: int
    kv_latent: int
    rope: int
    nope: int
    v_head: int
    scale: float
    indexer: Indexer
    reduces: bool

    @property
    def rotary(self) -> int:
        return self.rope

    def fp8(self, block: int, world: int, hidden: int) -> None:
        split = {"q_b_proj": (self.heads * (self.nope + self.rope),), "kv_b_proj": (self.heads * (self.nope + self.v_head),)}
        whole_blocks(block, world, {"o_proj": self.heads * self.v_head},
                     {"fused_qkv_a_proj": (self.q_latent, self.kv_latent + self.rope), **(split if world > 1 else {})},
                     replicated=("fused_qkv_a_proj",))


@dataclass(frozen=True, kw_only=True)
class MLP:
    """``width`` at the rank; ``gated`` multiplies the activation of one projection by another; ``reduces`` where its
    down projection sums across the ranks itself."""

    kind: ClassVar[str] = "mlp"
    unquantized: ClassVar[tuple[str, ...]] = ()
    width: int
    activation: Literal["silu", "gelu", "gelu_tanh"]
    gated: bool
    bias: bool
    reduces: bool

    def fp8(self, block: int, world: int, hidden: int) -> None:
        w = self.width
        whole_blocks(block, world, {"down_proj": w}, {"gate_up_proj": (w, w) if self.gated else (w,)})


@dataclass(frozen=True, kw_only=True)
class MoE:
    """Routed experts, ``topk`` a token among ``experts``, their weights times ``scale``, with ``shared`` shared
    experts; ``width`` is an expert's at the rank; ``reduces`` where the block sums its output across the ranks itself,
    rather than leaving the sum to the norm after it."""

    kind: ClassVar[str] = "moe"
    unquantized: ClassVar[tuple[str, ...]] = ("router",)
    experts: int
    topk: int
    scale: float
    width: int
    shared: int
    renormalize: bool
    router: Literal["softmax", "sigmoid_bias"]
    reduces: bool

    def fp8(self, block: int, world: int, hidden: int) -> None:
        if self.shared:
            w = self.width * self.shared
            whole_blocks(block, world, {"shared_experts.down_proj": w}, {"shared_experts.gate_up_proj": (w, w)})
        expert_block(block, self.width, hidden)


@dataclass(frozen=True, kw_only=True)
class Layer:
    """``norms`` 4 also norms each block's output; ``parallel`` where both blocks read the layer's input."""

    attention: AttentionBlock
    ffn: Block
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
    raise Refused("model-undescribed", detail)


class Reader:
    """config.json read through an architecture's keys, each read refused ``model-undescribed`` naming the key."""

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


def split(total: int, world: int, what: str) -> int:
    """``total`` among ``world`` ranks. Refused ``width-indivisible`` naming ``what`` where it does not divide."""
    if total % world:
        raise Refused("width-indivisible", f"{what} = {total} among {world} ranks")
    return total // world


def expert_block(block: int, width: int, hidden: int) -> int:
    """The block of a rank's FP8 expert scales, vLLM's refine_fp8_moe_block_shape: the checkpoint's where it divides
    the expert width at the rank, else gcd(block, width, hidden) when at least 32. Refused ``width-indivisible`` else."""
    if width % block == 0:
        return block
    if (g := math.gcd(block, width, hidden)) < 32:
        raise Refused("width-indivisible", f"the experts' width {width} at the rank has no FP8 scale block (gcd {g})")
    return g


Describer = Callable[[Reader, int, int], Mapping[int, Block]]
"""A block kind's blocks at ``world`` ranks by decoder layer, among the first ``layers`` (a draft layer last), one for
each layer the kind covers."""


def _weights(r: Reader, layers: tuple[Layer, ...], served: int) -> WeightFormat:
    """The weights' format; the first ``served`` of ``layers`` are the target's, each listing its blocks' unquantized
    modules as not converted."""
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
    built = Counter(r.arch.parameters[role].removesuffix(".weight")
                    for x in layers[:served] for b in (x.attention, x.ffn) for role in b.unquantized)
    unconverted = {r.arch.parameters[role].removesuffix(".weight")
                   for x in layers for b in (x.attention, x.ffn) for role in b.unquantized}
    allowed = ("lm_head", "embed_tokens", "norm", "norm.bias", "e_score_correction_bias", *r.arch.unquantized,
               *r.arch.unbuilt, *unconverted)
    mixed = [m for m in kept if not (isinstance(m, str) and m.endswith(allowed))]
    if mixed:
        _refuse(f"modules_to_not_convert keeps linears unquantized: {mixed[:3]}")
    for suffix, count in [*((s, 1) for s in r.arch.unquantized), *built.items()]:
        if sum(1 for m in kept if isinstance(m, str) and m.endswith(suffix)) < count:
            _refuse(f"an FP8 {suffix}, which vLLM builds unquantized")
    return WeightFormat(dtype=dtype, block=(block[0], block[0]))


def _rope(r: Reader, attention: AttentionBlock) -> Rope:
    scaling = r.raw("rope_scaling") or r.raw("rope_parameters")
    kind = scaling.get("rope_type", scaling.get("type", "default")) if isinstance(scaling, Mapping) else "default"
    llama3 = None
    if kind == LLAMA3_ROPE and kind in attention.rope_scalings:
        assert isinstance(scaling, Mapping)
        stated = [scaling.get(k) for k in ("factor", "low_freq_factor", "high_freq_factor")]
        original = scaling.get("original_max_position_embeddings")
        if not all(type(v) in (int, float) for v in stated) or type(original) is not int:
            _refuse(f"{kind} rope scaling {dict(scaling)!r}")
        factor, low, high = (float(v) for v in stated)  # type: ignore[arg-type]
        llama3 = Llama3Scaling(factor=factor, low_freq_factor=low, high_freq_factor=high, original_positions=original)
    elif kind != "default":
        _refuse(f"rope_type {kind!r}")
    return Rope(base=r.number("theta"), dim=attention.rotary, interleaved=r.arch.rope_interleaved,
                positions=r.integer("positions"), scaling=llama3)


def gqa(r: Reader, world: int, layers: int) -> Mapping[int, Attention]:
    heads, kv = r.integer("heads"), r.integer("kv_heads")
    derived = r.get("head_dim")
    head_dim = r.integer("hidden") // heads if isinstance(derived, Derived) else r.integer("head_dim")
    softcap = r.number("softcap") if "softcap" in r.arch.keys else 0.0
    scale = (r.number("query_scalar") if "query_scalar" in r.arch.keys else head_dim) ** -0.5
    window = r.integer("window") if r.arch.window != "none" else 0
    types = r.raw("layer_types")
    if isinstance(types, list) and len(types) < layers:
        _refuse(f"layer_types has {len(types)} entries for {layers} layers")

    def attention(layer: int) -> Attention:
        if isinstance(types, list):
            slides = types[layer] == "sliding_attention"
        else:
            slides = r.arch.window == "all" or layer % 2 == 0
        return Attention(heads=split(heads, world, "num_attention_heads"),
                         kv_heads=1 if kv < world and world % kv == 0 else split(kv, world, "num_key_value_heads"),
                         head_dim=head_dim, rotary=int(head_dim * r.number("rope_fraction")), qk_norm=r.arch.qk_norm,
                         bias=r.flag("qkv_bias"), out_bias=r.flag("o_bias"),
                         window=window if window and slides else None, softcap=softcap or None, scale=scale,
                         reduces=r.flag("attention_reduces"))

    return {layer: attention(layer) for layer in range(layers)}


def sparse_mla(r: Reader, world: int, layers: int) -> Mapping[int, SparseMLA]:
    freq, offset, n = r.integer("index_freq"), r.integer("index_offset"), r.integer("layers")
    if layers > n and not r.flag("index_share"):
        _refuse("index_share_for_mtp_iteration unset: later draft passes would run their own indexer")
    own = {layer: layer >= n or max(layer - offset + 1, 0) % freq == 0 for layer in range(layers)}
    stated = r.get("indexer_types")
    if isinstance(stated, list) and [kind == "full" for kind in stated[:n]] != [own[layer] for layer in range(n)]:
        _refuse("indexer_types disagrees with index_topk_freq and index_skip_topk_offset, which vLLM reads")
    nope, rope = r.integer("nope"), r.integer("rope")
    return {layer: SparseMLA(heads=split(r.integer("heads"), world, "num_attention_heads"), q_latent=r.integer("q_latent"),
                             kv_latent=r.integer("kv_latent"), rope=rope, nope=nope, v_head=r.integer("v_head"),
                             scale=(nope + rope) ** -0.5, reduces=r.flag("attention_reduces"),
                             indexer=Indexer(heads=r.integer("index_heads"), dim=r.integer("index_dim"),
                                             topk=r.integer("index_topk"), own=own[layer],
                                             interleaved=r.flag("index_interleaved"), eps=r.number("index_eps")))
            for layer in range(layers)}


def _dense(r: Reader, layers: int) -> int:
    """The layers below the first MoE block: as many as the ``dense_layers`` key states, else none."""
    return min(r.integer("dense_layers"), layers) if "dense_layers" in r.arch.keys else 0


def mlp(r: Reader, world: int, layers: int) -> Mapping[int, MLP]:
    """Every layer, or with a ``dense_layers`` key the layers below the first MoE block."""
    below = _dense(r, layers) if "dense_layers" in r.arch.keys else layers
    if not below:
        return {}
    activation = _ACTIVATIONS.get(str(r.get("activation")))
    if activation is None:
        _refuse(f"hidden activation {r.get('activation')!r}")
    return dict.fromkeys(range(below), MLP(width=split(r.integer("width"), world, "intermediate_size"),
                                           activation=activation, gated=r.arch.gated, bias=r.flag("mlp_bias"),
                                           reduces=r.flag("mlp_reduces")))


def moe(r: Reader, world: int, layers: int) -> Mapping[int, MoE]:
    """Every layer from the first MoE block on (`_dense`)."""
    if (first := _dense(r, layers)) >= layers:
        return {}
    assert r.arch.router is not None
    return dict.fromkeys(range(first, layers), MoE(
        experts=r.integer("experts"), topk=r.integer("topk"), scale=r.number("routed_scale"),
        width=split(r.integer("moe_width"), world, "the experts' width"), shared=r.integer("shared"),
        renormalize=r.flag("renormalize"), router=r.arch.router, reduces=r.flag("moe_reduces")))


def _blocks(r: Reader, world: int, layers: int, kinds: tuple[str, ...], describers: Mapping[str, Describer],
            place: str) -> list[Block]:
    """Each layer's one block in ``place``, of one of ``kinds``."""
    found: dict[int, list[Block]] = {}
    for kind in kinds:
        if kind not in describers:
            _refuse(f"a {kind} block, which no block kind describes")
        for i, block in describers[kind](r, world, layers).items():
            if block.kind != kind:
                _refuse(f"the {kind} block kind describes a {block.kind} block")
            found.setdefault(i, []).append(block)
    for i in range(layers):
        if len(found.get(i, ())) != 1:
            _refuse(f"layer {i} has {len(found.get(i, ()))} {place} blocks of {', '.join(kinds)}")
    return [found[i][0] for i in range(layers)]


def describe(config_json: bytes, checkpoint: Checkpoint, world: int, rank: int,
             architectures: Mapping[str, Architecture], describers: Mapping[str, Describer]) -> Model:
    """The model ``config_json`` states, at ``rank`` of ``world``, as ``architectures`` describe each model type and
    ``describers`` each block kind. Refused ``model-undescribed`` for a config.json that is not ``checkpoint``'s or
    that no architecture describes, naming the key, and ``width-indivisible`` naming the width."""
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
    r = Reader(config, arch)
    n = r.integer("layers")
    draft_layers = r.integer("draft_layers") if "draft_layers" in arch.keys else 0
    if draft_layers > 1:
        _refuse(f"{draft_layers} draft layers")
    attentions = _blocks(r, world, n + draft_layers, arch.attention, describers, "attention")
    if not all(isinstance(a, AttentionBlock) for a in attentions):
        _refuse(f"a block of {', '.join(arch.attention)} in the attention's place states no rotary width")
    ffns = _blocks(r, world, n + draft_layers, arch.ffn, describers, "feed-forward")
    parallel = r.flag("parallel") if "parallel" in arch.keys else False
    layers = tuple(Layer(attention=a, ffn=f, norms=arch.norms, parallel=parallel)  # type: ignore[arg-type]
                   for a, f in zip(attentions, ffns))
    weights = _weights(r, layers, n)
    if weights.block is not None:
        for block in dict.fromkeys(b for x in layers for b in (x.attention, x.ffn)):
            block.fp8(weights.block[0], world, r.integer("hidden"))
    vocab = r.integer("vocab")
    final = r.number("final_softcap") if "final_softcap" in arch.keys else 0.0
    return Model(architecture=arch.model_type, parameters=arch.parameters, vocab=vocab, hidden=r.integer("hidden"),
                 vocab_rows=split(-(-vocab // VOCAB_PADDING) * VOCAB_PADDING, world, "the padded vocabulary"),
                 layers=layers[:n], draft=layers[n] if draft_layers else None, tied_embeddings=r.flag("tied"),
                 eps=r.number("eps"), norm=arch.norm, embed_scale=arch.embed_scale, logit_softcap=final or None,
                 rope=_rope(r, layers[0].attention), weights=weights, world=world, rank=rank)
