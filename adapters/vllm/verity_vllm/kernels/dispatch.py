"""Data: which kernel computes each operation on each card architecture and mode, or why none does."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from op_circuits.registry import cublas_bf16, dsa
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32, HopperBF16WgmmaDot16

from ..configuration import Configuration, Mode
from ..errors import Refused
from ..model.describe import MLP, Model, MoE, SparseMLA
from . import single as S
from .attention import (
    BatchedLinear,
    FusedQ,
    NormRope,
    RaggedAttention,
    SparseMla,
    SparseMlaIndexer,
)
from .collectives import AllGather, AllReduce, AllReduceRmsNorm
from .kernel import Kernel, Operation, pins
from .moe import PersistentLinear, Router, RoutedExperts, SharedExperts, Tile, TritonExperts
from .sampling import Verify


@dataclass(frozen=True, kw_only=True)
class NoKernel:
    """vLLM serves the operation here, and no op circuit computes it: ``why``, for the refusal."""

    why: str


@dataclass(frozen=True, kw_only=True)
class Choice:
    """One key, looked up exactly: the card's ``architecture``, ``mode``, ``operation`` and weight, cache or sampling
    ``format``."""

    architecture: str
    mode: Mode
    operation: Operation
    format: str
    kernel: Kernel | NoKernel


O, DEFAULT, INVARIANT = Operation, Mode.DEFAULT, Mode.BATCH_INVARIANT
BF16, FP8_BLOCK, FP8, KV_BF16 = "bfloat16", "fp8_block128", "fp8", "bf16"

BF16_LINEAR = S.cublas_linear(HopperBF16WgmmaDot16)
ALL_REDUCE_RMSNORM = AllReduceRmsNorm(add_norm=S.ADD_RMSNORM_CUDA)
W_UK_T = BatchedLinear(batched=cublas_bf16.BatchedGemmWord, dot=HopperBF16WgmmaDot16, parameter="W_UK_T")
W_UV = BatchedLinear(batched=cublas_bf16.BatchedGemmWord, dot=HopperBF16WgmmaDot16, parameter="W_UV")

UNLIFTED_GQA = NoKernel(why="FlashAttention's per-row statics are not lifted into this package")
UNEVIDENCED_NEOX = NoKernel(why="`_C.rotary_embedding`'s NeoX instantiation (`attention.Rotary`) has no difftest at this "
                                "build, only its is_neox=False instantiation")
UNLIFTED_PERSISTENT = NoKernel(why="the Triton persistent matmul's launch table is not lifted into this package")
NO_FP8_INVARIANT = NoKernel(why="no block-FP8 linear is batch invariant")
NO_SPARSE_INVARIANT = NoKernel(why="vLLM has no sparse-MLA backend under batch invariance")
SEEDED = NoKernel(why="no op circuit computes the seeded sampler's temperature, top-k, top-p and Gumbel chain")

TRITON_MOE_TILES: Mapping[tuple[str, int, int], Mapping[int, Tile]] = {
    ("NVIDIA H200", 256, 256): {
        1: Tile(m=8, n=32, k=128, group=1, warps=4), 2: Tile(m=8, n=32, k=128, group=1, warps=4),
        4: Tile(m=8, n=64, k=128, group=1, warps=4), 8: Tile(m=16, n=64, k=128, group=32, warps=4),
        16: Tile(m=16, n=128, k=128, group=16, warps=4), 24: Tile(m=16, n=128, k=128, group=16, warps=4),
        32: Tile(m=16, n=128, k=128, group=16, warps=4), 48: Tile(m=16, n=128, k=128, group=64, warps=4),
        64: Tile(m=16, n=128, k=128, group=64, warps=4), 96: Tile(m=16, n=128, k=128, group=16, warps=4),
        128: Tile(m=16, n=128, k=128, group=32, warps=4), 256: Tile(m=16, n=128, k=128, group=32, warps=4),
        512: Tile(m=16, n=128, k=128, group=16, warps=4), 1024: Tile(m=64, n=128, k=128, group=32, warps=4),
        1536: Tile(m=64, n=128, k=128, group=32, warps=4), 2048: Tile(m=64, n=128, k=128, group=32, warps=4),
        3072: Tile(m=64, n=128, k=128, group=32, warps=4), 4096: Tile(m=64, n=128, k=128, group=16, warps=4)},
}
"""vLLM's tuned `fused_moe` tables of block-FP8 [128, 128] experts (`TritonExperts.tiles`)."""

SILU_AND_MUL = "silu_and_mul"

KEYS: tuple[tuple[Operation, str], ...] = (
    (O.EMBEDDING, BF16), (O.RMSNORM, BF16), (O.ADD_RMSNORM, BF16), (O.ACTIVATION, SILU_AND_MUL), (O.ADD, BF16),
    (O.ALL_REDUCE, BF16), (O.ALL_REDUCE_RMSNORM, BF16), (O.ALL_GATHER, BF16), (O.DRAFT_NORM, BF16), (O.LOGITS, BF16),
    (O.SAMPLE, "greedy"), (O.SAMPLE, "seeded"), (O.DRAFT_SELECT, "greedy"), (O.LINEAR, BF16), (O.LINEAR, FP8_BLOCK),
    (O.ACCEPT, "greedy"), (O.ACCEPT, "seeded"),
    (O.ROPE, BF16), (O.ATTENTION, KV_BF16), (O.ATTENTION, FP8), (O.BATCHED_LINEAR, BF16), (O.NORM_ROPE, FP8),
    (O.QUERY, FP8), (O.INDEXER, FP8), (O.SPARSE_MLA, FP8), (O.NORM_ROPE, KV_BF16), (O.QUERY, KV_BF16),
    (O.INDEXER, KV_BF16), (O.SPARSE_MLA, KV_BF16), (O.ROUTER, BF16), (O.ROUTED_EXPERTS, FP8_BLOCK),
    (O.ROUTED_EXPERTS, BF16), (O.SHARED_EXPERTS, FP8_BLOCK), (O.SHARED_EXPERTS, BF16))
"""Every (operation, format) a choice is keyed by; each architecture and mode states a choice for each. An operation
over the KV cache is keyed by its `KvFormat`, an activation by `activation`."""


def _rows(arch: str, mode: Mode, given: Mapping[tuple[Operation, str], Kernel | NoKernel],
          rest: NoKernel) -> tuple[Choice, ...]:
    """A choice for every key: ``given``'s, else ``rest``."""
    return tuple(Choice(architecture=arch, mode=mode, operation=op, format=f, kernel=given.get((op, f), rest))
                 for op, f in KEYS)


def _shared(mode: Mode) -> dict[tuple[Operation, str], Kernel | NoKernel]:
    """The choices every architecture makes alike in ``mode``."""
    rms, add_rms = (S.RMSNORM_CUDA, S.ADD_RMSNORM_CUDA) if mode is DEFAULT else (S.RMSNORM_TRITON, S.ADD_RMSNORM_INVARIANT)
    return {(O.EMBEDDING, BF16): S.EMBEDDING, (O.RMSNORM, BF16): rms, (O.ADD_RMSNORM, BF16): add_rms,
            (O.ACTIVATION, SILU_AND_MUL): S.SILU_MUL, (O.ADD, BF16): S.ADD, (O.ALL_REDUCE, BF16): AllReduce(),
            (O.ALL_GATHER, BF16): AllGather(), (O.DRAFT_NORM, BF16): S.DRAFT_NORM, (O.SAMPLE, "greedy"): S.TOKEN_SELECT,
            (O.SAMPLE, "seeded"): SEEDED, (O.DRAFT_SELECT, "greedy"): S.TOKEN_SELECT,
            (O.ACCEPT, "greedy"): Verify(), (O.ACCEPT, "seeded"): SEEDED, (O.ROPE, BF16): UNEVIDENCED_NEOX,
            (O.ATTENTION, KV_BF16): UNLIFTED_GQA, (O.ATTENTION, FP8): UNLIFTED_GQA}


def _blackwell_datacenter(arch: str) -> tuple[Choice, ...]:
    """TRT-LLM-gen's sparse MLA, DeepGEMM's block-FP8 linears and TRT-LLM's MoE."""
    default = {
        **_shared(DEFAULT), (O.LINEAR, BF16): BF16_LINEAR, (O.LOGITS, BF16): BF16_LINEAR, (O.LINEAR, FP8_BLOCK): S.MXF8_LINEAR,
        (O.ALL_REDUCE_RMSNORM, BF16): ALL_REDUCE_RMSNORM, (O.BATCHED_LINEAR, BF16): W_UK_T,
        (O.NORM_ROPE, FP8): NormRope(), (O.QUERY, FP8): FusedQ(),
        (O.INDEXER, FP8): SparseMlaIndexer(logits=dsa.DsaMqaLogitsBlackwell),
        (O.SPARSE_MLA, FP8): SparseMla(linear=S.MXF8_LINEAR, batched=W_UV, kv_dot=BlackwellE4m3QmmaDot32,
                                       ragged=RaggedAttention(dot=HopperBF16WgmmaDot16)),
        (O.ROUTER, BF16): Router(tier="sm100f", dot=HopperBF16WgmmaDot16), (O.ROUTED_EXPERTS, FP8_BLOCK): RoutedExperts(),
        (O.ROUTED_EXPERTS, BF16): NoKernel(why="no capture of the bf16 fused_moe_kernel admits a Definition"),
        (O.SHARED_EXPERTS, FP8_BLOCK): SharedExperts(linear=S.MXF8_LINEAR, activation=S.SILU_MUL),
        (O.SHARED_EXPERTS, BF16): SharedExperts(linear=BF16_LINEAR, activation=S.SILU_MUL)}
    unlifted_bf16_cache = NoKernel(why="the sparse MLA over a bf16 latent cache is not lifted into this package")
    invariant = NoKernel(why=f"no batch-invariant launch on {arch} has a correspondence run, and vLLM has no sparse-MLA "
                             "backend under batch invariance there")
    return (*_rows(arch, DEFAULT, default, unlifted_bf16_cache), *_rows(arch, INVARIANT, {}, invariant))


def _hopper(arch: str) -> tuple[Choice, ...]:
    """FlashInfer's block-FP8 linears; the Triton MoE and the sparse MLA backends here are not lifted."""
    default = {
        **_shared(DEFAULT), (O.LINEAR, BF16): BF16_LINEAR, (O.LOGITS, BF16): BF16_LINEAR,
        (O.LINEAR, FP8_BLOCK): S.FLASHINFER_FP8_LINEAR, (O.ALL_REDUCE_RMSNORM, BF16): ALL_REDUCE_RMSNORM,
        (O.ROUTER, BF16): Router(tier="sm90", dot=HopperBF16WgmmaDot16),
        (O.ROUTED_EXPERTS, FP8_BLOCK): TritonExperts(dot=HopperBF16WgmmaDot16, tiles=TRITON_MOE_TILES),
        (O.ROUTED_EXPERTS, BF16): NoKernel(why="the Triton fused_moe_kernel's default tiles for bf16 experts are not "
                                               "lifted into this package"),
        (O.SHARED_EXPERTS, FP8_BLOCK): SharedExperts(linear=S.FLASHINFER_FP8_LINEAR, activation=S.SILU_MUL),
        (O.SHARED_EXPERTS, BF16): SharedExperts(linear=BF16_LINEAR, activation=S.SILU_MUL)}
    unlifted = NoKernel(why="FlashMLA's and FlashAttention 3's sparse MLA are not lifted into this package")
    return (*_rows(arch, DEFAULT, default, unlifted), *_invariant(arch, {}))


def _consumer(arch: str) -> tuple[Choice, ...]:
    """The persistent matmul at its default tile (no tuned table for the family), which every unquantized linear,
    the router's gate and the logits alike, runs under batch invariance; and the Triton experts."""
    persistent = PersistentLinear(dot=HopperBF16WgmmaDot16)
    lifted: dict[tuple[Operation, str], Kernel] = {
        (O.LINEAR, BF16): persistent, (O.ROUTER, BF16): persistent, (O.LOGITS, BF16): persistent,
        (O.ROUTED_EXPERTS, BF16): TritonExperts(dot=HopperBF16WgmmaDot16, tiles=TRITON_MOE_TILES)}
    return (*_rows(arch, DEFAULT, {}, NoKernel(why=f"no default-mode serving on {arch} is recorded or asserted")),
            *_invariant(arch, lifted))


def _invariant(arch: str, lifted: Mapping[tuple[Operation, str], Kernel]) -> tuple[Choice, ...]:
    """Batch-invariant mode: the Triton norms and every all-reduce by NCCL; FlashInfer's fused all-reduce off;
    ``lifted`` the architecture's own kernels."""
    given = {**_shared(INVARIANT), (O.LINEAR, FP8_BLOCK): NO_FP8_INVARIANT, (O.SHARED_EXPERTS, FP8_BLOCK): NO_FP8_INVARIANT,
             (O.ROUTED_EXPERTS, FP8_BLOCK): NO_FP8_INVARIANT,
             (O.ROUTED_EXPERTS, BF16): NoKernel(why="the Triton experts' Definitions are recorded on no other card"),
             **lifted, (O.ALL_REDUCE_RMSNORM, BF16): NoKernel(why="batch invariance turns FlashInfer's fused all-reduce off")}
    for key in KEYS:
        if key[0] in (O.NORM_ROPE, O.QUERY, O.INDEXER, O.SPARSE_MLA):
            given[key] = NO_SPARSE_INVARIANT
    return _rows(arch, INVARIANT, given, UNLIFTED_PERSISTENT)


CHOICES: tuple[Choice, ...] = (*_blackwell_datacenter("sm_103a"), *_blackwell_datacenter("sm_100a"), *_hopper("sm_90a"),
                               *_consumer("sm_120a"))
"""Every choice; no two share a key."""


def activation(mlp: MLP) -> str:
    """The format an MLP's activation is keyed by: vLLM's op of its function, ``_and_mul`` where gated."""
    return f"{mlp.activation}_and_mul" if mlp.gated else mlp.activation


def needs(configuration: Configuration, model: Model) -> tuple[tuple[Operation, str], ...]:
    """Every (operation, format) serving ``model`` on ``configuration`` computes, in first use; seeded sampling and
    verification are resolved when a step needs them."""
    weights = model.weights.format
    kv = configuration.kv_cache_dtype
    out: list[tuple[Operation, str]] = [(O.EMBEDDING, BF16), (O.RMSNORM, BF16)]
    blocks = [b for layer in (*model.layers, *((model.draft,) if model.draft is not None else ()))
              for b in (layer.attention, layer.ffn)]
    if model.world == 1 or any(b.reduces for b in blocks):
        out.append((O.ADD_RMSNORM, BF16))
    for layer in (*model.layers, *((model.draft,) if model.draft is not None else ())):
        a = layer.attention
        out.append((O.LINEAR, weights))
        if isinstance(a, SparseMLA):
            out += [(O.NORM_ROPE, kv), (O.BATCHED_LINEAR, BF16), (O.QUERY, kv), (O.SPARSE_MLA, kv)]
            if a.indexer.own:
                out += [(O.LINEAR, BF16), (O.INDEXER, kv)]
        else:
            out += [(O.ROPE, BF16), (O.ATTENTION, kv)]
        if isinstance(layer.ffn, MoE):
            out += [(O.ROUTER, BF16), (O.ROUTED_EXPERTS, weights)]
            if layer.ffn.shared:
                out += [(O.SHARED_EXPERTS, weights), (O.ADD, BF16)]
        else:
            assert isinstance(layer.ffn, MLP)
            out.append((O.ACTIVATION, activation(layer.ffn)))
    out += [(O.LOGITS, BF16), (O.SAMPLE, "greedy")]
    if model.world > 1:
        out += [(O.ALL_REDUCE, BF16), (O.ALL_GATHER, BF16)]
        if not all(b.reduces for b in blocks):
            out.append((O.ALL_REDUCE_RMSNORM, BF16))
    if configuration.drafting is not None:
        out += [(O.DRAFT_NORM, BF16), (O.LINEAR, BF16), (O.ACCEPT, "greedy"), (O.DRAFT_SELECT, "greedy")]
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class Dispatch:
    """The kernels of one configuration, every operation its model needs resolved before serving."""

    configuration: Configuration
    kernels: Mapping[tuple[Operation, str], Kernel]

    @classmethod
    def of(cls, configuration: Configuration, model: Model) -> Dispatch:
        """Refused ``no-kernel``, naming every operation and format without one, unless every operation ``model``
        needs on ``configuration`` has a choice holding a kernel."""
        missing = []
        for key in needs(configuration, model):
            try:
                _kernel(configuration, *key)
            except Refused as e:
                missing.append(e.detail)
        if missing:
            raise Refused("no-kernel", "; ".join(missing))
        here = {(c.operation, c.format): c.kernel for c in CHOICES
                if (c.architecture, c.mode) == (configuration.card.arch, configuration.mode)}
        return cls(configuration=configuration, kernels={k: v for k, v in here.items() if not isinstance(v, NoKernel)})

    @property
    def pins(self) -> frozenset[str]:
        """Every pin a launch of this configuration's kernels can name, which serving must arm (`recorder.pins.cover`)."""
        return frozenset().union(*(pins(k) for k in self.kernels.values()))

    def kernel(self, operation: Operation, format: str) -> Kernel:
        """Total over what `of` resolved: no card or mode argument, so one step cannot mix two cards' kernels.
        Refused ``no-kernel`` for one its configuration has no kernel for (seeded sampling, where unsupported)."""
        found = self.kernels.get((operation, format))
        return found if found is not None else _kernel(self.configuration, operation, format)


def _kernel(configuration: Configuration, operation: Operation, format: str) -> Kernel:
    where = f"{operation.value} {format} on {configuration.card.arch} in mode {configuration.mode.value}"
    found = next((c.kernel for c in CHOICES if (c.architecture, c.mode, c.operation, c.format) == (
        configuration.card.arch, configuration.mode, operation, format)), None)
    if found is None:
        raise Refused("no-kernel", f"{where}: no choice")
    if isinstance(found, NoKernel):
        raise Refused("no-kernel", f"{where}: {found.why}")
    return found
