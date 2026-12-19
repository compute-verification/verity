"""Data: which kernel computes each operation, or each run of operations vLLM fuses, on each card architecture and
mode, or why none does."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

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
    """The run ``run`` of ``property`` (`EVIDENCE_RUNS`) on the card of the architecture's compute capability, which
    ``shows`` the row's tensor-core step."""

    property: str
    run: str
    shows: str


EVIDENCE_RUNS = Path(__file__).with_name("evidence_runs")
"""The runs the rows name, one file a run: ``<property>/<card>/<run>.json``, the card a data sheet's name."""


@dataclass(frozen=True, kw_only=True)
class DevicePin:
    """``evidence[field]`` of the device pin at the architecture's compute capability (`gemm_routes.DEVICE_PINS`),
    whose routes the kernel reads per shape and which ``shows`` the row's tensor-core step."""

    field: str
    shows: str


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
"""vLLM's tuned `fused_moe` tables of block-FP8 [128, 128] experts (`TritonExperts.tiles`)."""

SILU_AND_MUL = "silu_and_mul"

TENSOR_CORE = frozenset({"linear", "logits", "batched_linear", "router", "routed_experts", "shared_experts",
                         "sparse_mla", "indexer", "attention"})
"""The operations whose kernels run a tensor-core step, which a row's ``evidence`` fixes on its architecture or the
row is a gap."""

CUBLAS_PIN = DevicePin(field="cublas", shows="cuBLAS's bf16 routes at the probed shapes, each the one candidate whose twin over "
                                        "HopperBF16WgmmaDot16 computes every word of the route probe; a launch at a shape "
                                        "without a pinned route is refused")



_B300_CUBLAS = (EvidenceRun(property="glm53_bf16_gemm_capture", run="default",
                   shows="cuBLAS's bf16 routes on cc 10.3 at GLM-5.3's linear shapes equal their twins over "
                         "HopperBF16WgmmaDot16 (the device pin's routes)"), CUBLAS_PIN)
_B300_BF16_STEP = (EvidenceRun(property="glm53_bf16_gemm_capture", run="default",
                       shows="cuBLAS's bf16 k16 step on cc 10.3 is HopperBF16WgmmaDot16"),
                   EvidenceRun(property="glm53_dsa_capture", run="default",
                       shows="TRT-LLM-gen's bf16 tcgen05 kind::f16 steps on cc 10.3 equal HopperBF16WgmmaDot16"))
_B300_MXF8 = (EvidenceRun(property="glm53_block_fp8_capture", run="v4",
                  shows="DeepGEMM's cc 10.x fp8 linear equals DeepGemmFp8LinearMxf8_v1 over E4m3Mxf8Dot32 at M 1 to 1024"),)

BLACKWELL_DATACENTER_EVIDENCE: Mapping[str, Mapping[OperationKey, tuple[Evidence, ...]]] = {
    "sm_103a": {
        ("linear", BF16): _B300_CUBLAS, ("logits", BF16): _B300_CUBLAS, ("shared_experts", BF16): _B300_CUBLAS,
        ("linear", FP8_BLOCK): _B300_MXF8, ("shared_experts", FP8_BLOCK): _B300_MXF8,
        ("batched_linear", BF16): _B300_BF16_STEP,
        ("sparse_mla", FP8): (
            EvidenceRun(property="glm53_fp8_decode_dump", run="default",
                shows="TRT-LLM-gen's sparse MLA decode on the fp8 cache equals SparseMlaE4m3Trtllm_v1 over "
                      "BlackwellE4m3QmmaDot32"),
            EvidenceRun(property="glm53_b300_prefill_capture", run="default",
                shows="TRT-LLM-gen's ragged MHA prefill equals RaggedMhaTrtllm_v1 over HopperBF16WgmmaDot16"),
            *_B300_MXF8, *_B300_BF16_STEP),
        ("indexer", FP8): (EvidenceRun(property="glm53_dsa_capture", run="mqa_logits",
                               shows="DeepGEMM's cc 10.x fp8 MQA logits equal DsaMqaLogitsBlackwell_v1"),),
        ("router", BF16): (
            EvidenceRun(property="glm53_bf16_gemm_capture", run="router",
                shows="the gate's cuteDSL ll_bf16 kernel at M 1 to 16 equals LlBf16DotprodGemm_v1 or LlBf16SplitKGemm_v1"),
            EvidenceRun(property="glm53_bf16_gemm_capture", run="router_dispatch",
                shows="vLLM's cc 10.x GateLinear table and its dispatch at every M 1 to 16"),
            EvidenceRun(property="glm53_bf16_gemm_capture", run="f32",
                shows="cuBLAS's f32-output routes on cc 10.3 past 16 rows equal their twins over HopperBF16WgmmaDot16"),
            CUBLAS_PIN),
        ("routed_experts", FP8_BLOCK): (EvidenceRun(property="glm53_trtllm_moe_capture", run="default",
                                            shows="FlashInfer's TRT-LLM block-FP8 MoE equals the trtllm_moe Definitions"),)},
    "sm_100a": {
        ("linear", BF16): (CUBLAS_PIN,), ("logits", BF16): (CUBLAS_PIN,), ("shared_experts", BF16): (CUBLAS_PIN,)},
}
"""What fixes each datacenter Blackwell row's tensor-core step, by architecture."""

_H200_CUBLAS = (EvidenceRun(property="glm53_bf16_gemm_capture", run="default",
                    shows="cuBLAS's bf16 and f32-output routes on cc 9.0 equal their chains of HopperBF16WgmmaDot16"),
                CUBLAS_PIN)
_H200_FP8 = (EvidenceRun(property="fp8_block_capture", run="default",
                 shows="CUTLASS's blockwise FP8 GEMM on cc 9.0 equals ScaledMmFp8BlockSharedScale_v1, whose e4m3 k32 step "
                       "the FlashInfer and DeepGEMM linears' Definitions compose"),)

HOPPER_EVIDENCE: Mapping[OperationKey, tuple[Evidence, ...]] = {
    ("linear", BF16): _H200_CUBLAS, ("logits", BF16): _H200_CUBLAS, ("shared_experts", BF16): _H200_CUBLAS,
    ("linear", FP8_BLOCK): _H200_FP8, ("shared_experts", FP8_BLOCK): _H200_FP8,
    ("router", BF16): (EvidenceRun(property="glm53_bf16_gemm_capture", run="default",
                           shows="the gate's sm_90 ll_bf16 tier and cuBLAS's f32-output routes on cc 9.0"), CUBLAS_PIN),
    ("routed_experts", FP8_BLOCK): (EvidenceRun(property="glm53_block_fp8_capture", run="v4",
                                        shows="the fused_moe_kernel at GLM-5.3's wgmma tiles equals the MoeExpertFp8 "
                                              "forms over HopperE4m3QgmmaDot32"),)}
"""What fixes each sm_90a row's tensor-core step."""

_TRITON_SM120 = (EvidenceRun(property="moe_expert_probe", run="default",
                     shows="Triton's bf16 tl.dot on cc 12.0 (the fused_moe_kernel) is HopperBF16WgmmaDot16 on every "
                           "output, where the Ampere step differs"),)

CONSUMER_EVIDENCE: Mapping[OperationKey, tuple[Evidence, ...]] = {
    ("linear", BF16): _TRITON_SM120, ("router", BF16): _TRITON_SM120, ("logits", BF16): _TRITON_SM120,
    ("routed_experts", BF16): _TRITON_SM120}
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
        ("router", BF16): Router(tier="sm100f", dot=HopperBF16WgmmaDot16), ("routed_experts", FP8_BLOCK): RoutedExperts(),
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
        ("router", BF16): Router(tier="sm90", dot=HopperBF16WgmmaDot16),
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
