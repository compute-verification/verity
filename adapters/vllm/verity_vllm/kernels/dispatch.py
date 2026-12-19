"""Data: which kernel computes each operation, or each run of operations vLLM fuses, on each card architecture and
mode, or why none does."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from op_circuits.registry import bf16_gemm_check
from operations.sample import argmax, speculative
from verity.circuits.ops.boolean.gemm import BlackwellE4m3QmmaDot32, HopperBF16WgmmaDot16

from ..configuration import Mode
from . import single_launch as S
from .attention import (
    BatchedLinear,
    FusedQ,
    NormRope,
    SparseMla,
    SparseMlaIndexer,
)
from .collectives import AllGather, AllReduce, AllReduceRmsNorm
from .kernel import Kernel
from .moe import PersistentLinear, Router, RoutedExperts, SharedExperts, Tile, TritonExperts
from .sampling import DraftInputs, DraftPositions, Gather, GumbelSample, Stage, Verify


@dataclass(frozen=True, kw_only=True)
class NoKernel:
    """vLLM serves the operation here, and no op circuit computes it: ``why``, for the refusal."""

    why: str


@dataclass(frozen=True, kw_only=True)
class EvidenceRun:
    """`op_circuits.evidence`'s run ``run`` of ``property`` on the card of the architecture's compute capability."""

    property: str
    run: str


@dataclass(frozen=True, kw_only=True)
class DevicePin:
    """``evidence[field]`` of the device pin at the architecture's compute capability (`bf16_gemm_check.DEVICE_PINS`),
    whose routes the kernel reads per shape."""

    field: str


Evidence = EvidenceRun | DevicePin


OperationKey = tuple[str, str]
"""An operation and its weight, cache or sampling format."""


@dataclass(frozen=True, kw_only=True)
class Choice:
    """One row, looked up exactly: the card's ``architecture``, ``mode``, and ``ops``, the run of keys of consecutive
    operations of a program its kernel computes together, one for most; ``evidence`` fixes the tensor-core step of a
    kernel of an operation in `TENSOR_CORE` on that architecture."""

    architecture: str
    mode: Mode
    ops: tuple[OperationKey, ...]
    kernel: Kernel | NoKernel
    evidence: tuple[Evidence, ...]


DEFAULT, INVARIANT = Mode.DEFAULT, Mode.BATCH_INVARIANT
BF16, FP8_BLOCK, FP8, KV_BF16 = "bfloat16", "fp8_block128", "fp8", "bf16"

BF16_LINEAR = S.cublas_linear(HopperBF16WgmmaDot16)
ALL_REDUCE_RMSNORM = AllReduceRmsNorm(add_norm=S.ADD_RMSNORM_CUDA)
BATCHED_W_UK_T = BatchedLinear(dot=HopperBF16WgmmaDot16, parameter="W_UK_T")
BATCHED_W_UV = BatchedLinear(dot=HopperBF16WgmmaDot16, parameter="W_UV", into=True)

NO_GQA_CIRCUIT = NoKernel(why="FlashAttention's per-row statics have no circuit in this package")
NO_NEOX_RECORDING = NoKernel(why="`_C.rotary_embedding`'s NeoX instantiation (`attention.Rotary`) has no difftest at this "
                                "build, only its is_neox=False instantiation")
NO_STEP_RECORDING = NoKernel(why="no evidence run or device pin at this compute capability fixes its tensor-core step")
NO_PERSISTENT_MATMUL_CIRCUIT = NoKernel(why="the Triton persistent matmul's launch table has no circuit in this package")
NO_FP8_INVARIANT = NoKernel(why="no block-FP8 linear is batch invariant")
NO_SPARSE_INVARIANT = NoKernel(why="vLLM has no sparse-MLA backend under batch invariance")
NO_SEEDED_SAMPLER = NoKernel(why="V2 samples a seeded request through the greedy sampler's launches with Gumbel noise, and "
                                 "verifies its drafts by a probability test: no op circuit states those launches")

SELECT = Stage(definition=argmax.ArgmaxIndex,
               statics=lambda n, m: {"width": m.vocab, "format": "bf16", "nan": "skipped", "reduction": "tree"})
GREEDY_SAMPLE = GumbelSample(select=SELECT)
GREEDY_VERIFY = Verify(select=SELECT, accept=Stage(definition=speculative.SpeculativeAccept,
                                                       statics=lambda k, m: {"draft_count": k, "mode": "greedy", "width": None}))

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
"""vLLM's tuned `fused_moe` tables of block-FP8 [128, 128] experts (`TritonExperts.tiles`), each under the device name
vLLM's file of it carries."""

SILU_AND_MUL = "silu_and_mul"

TENSOR_CORE = frozenset({"linear", "logits", "batched_linear", "router", "routed_experts", "shared_experts",
                         "sparse_mla", "indexer", "attention"})
"""The operations whose kernels run a tensor-core step, which a row's ``evidence`` fixes on its architecture or the
row is a gap."""

CUBLAS_PIN = DevicePin(field="cublas")


def _run(property: str, run: str = "default") -> EvidenceRun:
    return EvidenceRun(property=property, run=run)


_BF16_GEMM, _BLOCK_FP8, _DSA = _run("glm53_bf16_gemm_capture"), _run("glm53_block_fp8_capture", "v4"), _run("glm53_dsa_capture")
_CUBLAS = (_BF16_GEMM, CUBLAS_PIN)

BLACKWELL_DATACENTER_EVIDENCE: Mapping[str, Mapping[OperationKey, tuple[Evidence, ...]]] = {
    "sm_103a": {
        ("linear", BF16): _CUBLAS, ("logits", BF16): _CUBLAS, ("shared_experts", BF16): _CUBLAS,
        ("linear", FP8_BLOCK): (_BLOCK_FP8,), ("shared_experts", FP8_BLOCK): (_BLOCK_FP8,),
        ("batched_linear", BF16): (_BF16_GEMM, _DSA),
        ("sparse_mla", FP8): (_run("glm53_fp8_decode_dump"), _run("glm53_b300_prefill_capture"), _BLOCK_FP8, _BF16_GEMM,
                              _DSA),
        ("indexer", FP8): (_run("glm53_dsa_capture", "mqa_logits"),),
        ("router", BF16): (_run("glm53_bf16_gemm_capture", "router"), _run("glm53_bf16_gemm_capture", "router_dispatch"),
                           _run("glm53_bf16_gemm_capture", "f32"), CUBLAS_PIN),
        ("routed_experts", FP8_BLOCK): (_run("glm53_trtllm_moe_capture"),)},
    "sm_100a": {
        ("linear", BF16): (CUBLAS_PIN,), ("logits", BF16): (CUBLAS_PIN,), ("shared_experts", BF16): (CUBLAS_PIN,)},
}
"""What fixes each datacenter Blackwell row's tensor-core step, by architecture."""

HOPPER_EVIDENCE: Mapping[OperationKey, tuple[Evidence, ...]] = {
    ("linear", BF16): _CUBLAS, ("logits", BF16): _CUBLAS, ("shared_experts", BF16): _CUBLAS,
    ("linear", FP8_BLOCK): (_run("fp8_block_capture"),), ("shared_experts", FP8_BLOCK): (_run("fp8_block_capture"),),
    ("router", BF16): _CUBLAS, ("routed_experts", FP8_BLOCK): (_BLOCK_FP8,)}
"""What fixes each sm_90a row's tensor-core step."""

_TRITON_DOT = (_run("moe_expert_probe"),)

CONSUMER_EVIDENCE: Mapping[OperationKey, tuple[Evidence, ...]] = {
    ("linear", BF16): _TRITON_DOT, ("router", BF16): _TRITON_DOT, ("logits", BF16): _TRITON_DOT,
    ("routed_experts", BF16): _TRITON_DOT}
"""What fixes each batch-invariant sm_120a row's tensor-core step."""


Table = tuple[str, Mode, Mapping[OperationKey, Kernel | NoKernel], NoKernel, Mapping[OperationKey, tuple[Evidence, ...]]]
"""An architecture's rows in a mode: the kernels it states by key, the reason for any other key, and its evidence."""


def _shared(mode: Mode) -> dict[OperationKey, Kernel | NoKernel]:
    """The choices every architecture makes alike in ``mode``."""
    rms, add_rms = (S.RMSNORM_CUDA, S.ADD_RMSNORM_CUDA) if mode is DEFAULT else (S.RMSNORM_TRITON, S.ADD_RMSNORM_INVARIANT)
    return {("embedding", BF16): S.EMBEDDING, ("rmsnorm", BF16): rms, ("add_rmsnorm", BF16): add_rms,
            ("activation", SILU_AND_MUL): S.SILU_MUL, ("add", BF16): S.ADD, ("all_reduce", BF16): AllReduce(),
            ("all_gather", BF16): AllGather(), ("draft_norm", BF16): S.DRAFT_NORM, ("sample", "greedy"): GREEDY_SAMPLE,
            ("sample", "seeded"): NO_SEEDED_SAMPLER, ("draft_select", "greedy"): S.DRAFT_SELECT,
            ("accept", "greedy"): GREEDY_VERIFY,
            ("rows", BF16): Gather(), ("rows", "int32"): Gather(), ("draft_positions", "int64"): DraftPositions(),
            ("draft_inputs", BF16): DraftInputs(), ("accept", "seeded"): NO_SEEDED_SAMPLER, ("rope", BF16): NO_NEOX_RECORDING,
            ("attention", KV_BF16): NO_GQA_CIRCUIT, ("attention", FP8): NO_GQA_CIRCUIT}


def _blackwell_datacenter(arch: str) -> tuple[Table, ...]:
    """TRT-LLM-gen's sparse MLA, DeepGEMM's block-FP8 linears and TRT-LLM's MoE."""
    default = {
        **_shared(DEFAULT), ("linear", BF16): BF16_LINEAR, ("logits", BF16): BF16_LINEAR, ("linear", FP8_BLOCK): S.MXF8_LINEAR,
        ("all_reduce_rmsnorm", BF16): ALL_REDUCE_RMSNORM, ("batched_linear", BF16): BATCHED_W_UK_T,
        ("norm_rope", FP8): NormRope(), ("query", FP8): FusedQ(),
        ("indexer", FP8): SparseMlaIndexer(logits="deepgemm_tcgen05"),
        ("sparse_mla", FP8): SparseMla(batched=BATCHED_W_UV, kv_dot=BlackwellE4m3QmmaDot32, linear=S.MXF8_LINEAR,
                                       dot=HopperBF16WgmmaDot16),
        ("router", BF16): Router(table=bf16_gemm_check.dispatch_sm100f, dot=HopperBF16WgmmaDot16), ("routed_experts", FP8_BLOCK): RoutedExperts(),
        ("routed_experts", BF16): NoKernel(why="no capture of the bf16 fused_moe_kernel admits a Definition"),
        ("shared_experts", FP8_BLOCK): SharedExperts(linear=S.MXF8_LINEAR, activation=S.SILU_MUL),
        ("shared_experts", BF16): SharedExperts(linear=BF16_LINEAR, activation=S.SILU_MUL)}
    no_bf16_cache_circuit = NoKernel(why="the sparse MLA over a bf16 latent cache has no circuit in this package")
    invariant = NoKernel(why=f"no batch-invariant launch on {arch} has a correspondence run, and vLLM has no sparse-MLA "
                             "backend under batch invariance there")
    return ((arch, DEFAULT, default, no_bf16_cache_circuit, BLACKWELL_DATACENTER_EVIDENCE.get(arch, {})),
            (arch, INVARIANT, {}, invariant, {}))


def _hopper(arch: str) -> tuple[Table, ...]:
    """FlashInfer's block-FP8 linears; the Triton MoE and the sparse MLA backends here have no circuit."""
    default = {
        **_shared(DEFAULT), ("linear", BF16): BF16_LINEAR, ("logits", BF16): BF16_LINEAR,
        ("linear", FP8_BLOCK): S.FLASHINFER_FP8_LINEAR, ("all_reduce_rmsnorm", BF16): ALL_REDUCE_RMSNORM,
        ("router", BF16): Router(table=bf16_gemm_check.dispatch_sm90, dot=HopperBF16WgmmaDot16),
        ("routed_experts", FP8_BLOCK): TritonExperts(dot=HopperBF16WgmmaDot16, tiles=TRITON_MOE_TILES),
        ("routed_experts", BF16): NoKernel(why="the Triton fused_moe_kernel's default tiles for bf16 experts have no "
                                               "circuit in this package"),
        ("shared_experts", FP8_BLOCK): SharedExperts(linear=S.FLASHINFER_FP8_LINEAR, activation=S.SILU_MUL),
        ("shared_experts", BF16): SharedExperts(linear=BF16_LINEAR, activation=S.SILU_MUL)}
    no_sparse_mla_circuit = NoKernel(why="FlashMLA's and FlashAttention 3's sparse MLA have no circuit in this package")
    return (arch, DEFAULT, default, no_sparse_mla_circuit, HOPPER_EVIDENCE), _invariant(arch, {}, {})


def _consumer(arch: str) -> tuple[Table, ...]:
    """The persistent matmul at its default tile (no tuned table for the family), which every unquantized linear,
    the router's gate and the logits alike, runs under batch invariance; and the Triton experts."""
    persistent = PersistentLinear(dot=HopperBF16WgmmaDot16)
    own: dict[OperationKey, Kernel] = {
        ("linear", BF16): persistent, ("router", BF16): persistent, ("logits", BF16): persistent,
        ("routed_experts", BF16): TritonExperts(dot=HopperBF16WgmmaDot16, tiles=TRITON_MOE_TILES)}
    return ((arch, DEFAULT, {}, NoKernel(why=f"no default-mode serving on {arch} is recorded or asserted"), {}),
            _invariant(arch, own, CONSUMER_EVIDENCE))


def _invariant(arch: str, own: Mapping[OperationKey, Kernel], evidence: Mapping[OperationKey, tuple[Evidence, ...]]) -> Table:
    """Batch-invariant mode: the Triton norms and every all-reduce by NCCL; FlashInfer's fused all-reduce off; no sparse
    MLA; ``own`` the architecture's own kernels."""
    given = {**_shared(INVARIANT), ("linear", FP8_BLOCK): NO_FP8_INVARIANT, ("shared_experts", FP8_BLOCK): NO_FP8_INVARIANT,
             ("routed_experts", FP8_BLOCK): NO_FP8_INVARIANT,
             ("routed_experts", BF16): NoKernel(why="the Triton experts' Definitions are recorded on no other card"),
             **own, ("all_reduce_rmsnorm", BF16): NoKernel(why="batch invariance turns FlashInfer's fused all-reduce off"),
             **{(op, f): NO_SPARSE_INVARIANT for op in ("norm_rope", "query", "indexer", "sparse_mla") for f in (FP8, KV_BF16)}}
    return arch, INVARIANT, given, NO_PERSISTENT_MATMUL_CIRCUIT, evidence


def _rows(tables: Sequence[Table]) -> tuple[Choice, ...]:
    """A choice for every key any table states, in every table: its own, else its reason; a tensor-core kernel without
    evidence is a gap."""
    keys = dict.fromkeys(key for _, _, given, _, _ in tables for key in given)

    def choice(arch: str, mode: Mode, key: OperationKey, kernel: Kernel | NoKernel, shown: tuple[Evidence, ...]) -> Choice:
        if key[0] in TENSOR_CORE and not isinstance(kernel, NoKernel) and not shown:
            kernel = NO_STEP_RECORDING
        return Choice(architecture=arch, mode=mode, ops=(key,), kernel=kernel,
                      evidence=() if isinstance(kernel, NoKernel) else shown)
    return tuple(choice(arch, mode, key, given.get(key, rest), evidence.get(key, ()))
                 for arch, mode, given, rest, evidence in tables for key in keys)


FUSED: Mapping[tuple[OperationKey, ...], Kernel] = {
    (("embedding", BF16), ("rmsnorm", BF16)): S.EMBED_NORM, (("embedding", BF16), ("draft_norm", BF16)): S.EMBED_EH_NORM}
"""The runs vLLM fuses into one launch, each where the rank holds the whole embedding table, the only place the run
occurs (with more ranks an all-reduce follows the embedding)."""

TABLES = (*_blackwell_datacenter("sm_103a"), *_blackwell_datacenter("sm_100a"), *_hopper("sm_90a"), *_consumer("sm_120a"))

CHOICES: tuple[Choice, ...] = (*_rows(TABLES), *(Choice(architecture=arch, mode=mode, ops=ops, kernel=kernel, evidence=())
                                                 for arch, mode, *_ in TABLES for ops, kernel in FUSED.items()))
"""Every choice; no two share an architecture, mode and run."""
