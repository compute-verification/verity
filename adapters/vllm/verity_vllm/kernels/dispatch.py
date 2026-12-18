"""Data: which kernel computes each operation, or each run of operations vLLM fuses, on each card architecture and
mode, or why none does; and the dispatch of one configuration, its programs resolved against them."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from op_circuits.registry import cublas_bf16, dsa
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32, HopperBF16WgmmaDot16

from ..compiler.plan import Drafter, Op, Pass, Program
from ..configuration import Configuration, Mode
from ..errors import Refused
from ..model.describe import Model
from ..model.weights import Walker
from ..pins import Pin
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
from .kernel import Kernel, pins
from .moe import PersistentLinear, Router, RoutedExperts, SharedExperts, Tile, TritonExperts
from .sampling import Verify


@dataclass(frozen=True, kw_only=True)
class NoKernel:
    """vLLM serves the operation here, and no op circuit computes it: ``why``, for the refusal."""

    why: str


@dataclass(frozen=True, kw_only=True)
class Run:
    """`op_circuits.evidence`'s run ``run`` of ``property`` on the card of the architecture's compute capability, which
    ``shows`` the row's tensor-core step."""

    property: str
    run: str
    shows: str


@dataclass(frozen=True, kw_only=True)
class DevicePin:
    """``evidence[field]`` of the device pin at the architecture's compute capability (`bf16_gemm_check.DEVICE_PINS`),
    whose routes the kernel reads per shape and which ``shows`` the row's tensor-core step."""

    field: str
    shows: str


Evidence = Run | DevicePin


Key = tuple[str, str]
"""An operation and its weight, cache or sampling format."""


@dataclass(frozen=True, kw_only=True)
class Choice:
    """One row, looked up exactly: the card's ``architecture``, ``mode``, and ``ops``, the run of keys of consecutive
    operations of a program its kernel computes together, one for most; ``evidence`` fixes the tensor-core step of a
    kernel of an operation in `TENSOR_CORE` on that architecture."""

    architecture: str
    mode: Mode
    ops: tuple[Key, ...]
    kernel: Kernel | NoKernel
    evidence: tuple[Evidence, ...]


DEFAULT, INVARIANT = Mode.DEFAULT, Mode.BATCH_INVARIANT
BF16, FP8_BLOCK, FP8, KV_BF16 = "bfloat16", "fp8_block128", "fp8", "bf16"

BF16_LINEAR = S.cublas_linear(HopperBF16WgmmaDot16)
ALL_REDUCE_RMSNORM = AllReduceRmsNorm(add_norm=S.ADD_RMSNORM_CUDA)
W_UK_T = BatchedLinear(batched=cublas_bf16.BatchedGemmWord, dot=HopperBF16WgmmaDot16, parameter="W_UK_T")
W_UV = BatchedLinear(batched=cublas_bf16.BatchedGemmWord, dot=HopperBF16WgmmaDot16, parameter="W_UV")

UNLIFTED_GQA = NoKernel(why="FlashAttention's per-row statics are not lifted into this package")
UNEVIDENCED_NEOX = NoKernel(why="`_C.rotary_embedding`'s NeoX instantiation (`attention.Rotary`) has no difftest at this "
                                "build, only its is_neox=False instantiation")
UNEVIDENCED_STEP = NoKernel(why="no evidence run or device pin at this compute capability fixes its tensor-core step")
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

TENSOR_CORE = frozenset({"linear", "logits", "batched_linear", "router", "routed_experts", "shared_experts",
                         "sparse_mla", "indexer", "attention"})
"""The operations whose kernels run a tensor-core step, which a row's ``evidence`` fixes on its architecture or the
row is a gap."""

CUBLAS_PIN = DevicePin(field="cublas", shows="cuBLAS's bf16 routes at the probed shapes, each the one candidate whose twin over "
                                        "HopperBF16WgmmaDot16 computes every word of the route probe; a launch at a shape "
                                        "without a pinned route is refused")



_B300_CUBLAS = (Run(property="glm53_bf16_gemm_capture", run="default",
                   shows="cuBLAS's bf16 routes on cc 10.3 at GLM-5.3's linear shapes equal their twins over "
                         "HopperBF16WgmmaDot16 (the device pin's routes)"), CUBLAS_PIN)
_B300_BF16_STEP = (Run(property="glm53_bf16_gemm_capture", run="default",
                       shows="cuBLAS's bf16 k16 step on cc 10.3 is HopperBF16WgmmaDot16"),
                   Run(property="glm53_dsa_capture", run="default",
                       shows="TRT-LLM-gen's bf16 tcgen05 kind::f16 steps on cc 10.3 equal HopperBF16WgmmaDot16"))
_B300_MXF8 = (Run(property="glm53_block_fp8_capture", run="v4",
                  shows="DeepGEMM's cc 10.x fp8 linear equals DeepGemmFp8LinearMxf8_v1 over E4m3Mxf8Dot32 at M 1 to 1024"),)

BLACKWELL_DATACENTER_EVIDENCE: Mapping[str, Mapping[Key, tuple[Evidence, ...]]] = {
    "sm_103a": {
        ("linear", BF16): _B300_CUBLAS, ("logits", BF16): _B300_CUBLAS, ("shared_experts", BF16): _B300_CUBLAS,
        ("linear", FP8_BLOCK): _B300_MXF8, ("shared_experts", FP8_BLOCK): _B300_MXF8,
        ("batched_linear", BF16): _B300_BF16_STEP,
        ("sparse_mla", FP8): (
            Run(property="glm53_fp8_decode_dump", run="default",
                shows="TRT-LLM-gen's sparse MLA decode on the fp8 cache equals SparseMlaE4m3Trtllm_v1 over "
                      "BlackwellE4m3QmmaDot32"),
            Run(property="glm53_b300_prefill_capture", run="default",
                shows="TRT-LLM-gen's ragged MHA prefill equals RaggedMhaTrtllm_v1 over HopperBF16WgmmaDot16"),
            *_B300_MXF8, *_B300_BF16_STEP),
        ("indexer", FP8): (Run(property="glm53_dsa_capture", run="mqa_logits",
                               shows="DeepGEMM's cc 10.x fp8 MQA logits equal DsaMqaLogitsBlackwell_v1"),),
        ("router", BF16): (
            Run(property="glm53_bf16_gemm_capture", run="router",
                shows="the gate's cuteDSL ll_bf16 kernel at M 1 to 16 equals LlBf16DotprodGemm_v1 or LlBf16SplitKGemm_v1"),
            Run(property="glm53_bf16_gemm_capture", run="router_dispatch",
                shows="vLLM's cc 10.x GateLinear table and its dispatch at every M 1 to 16"),
            Run(property="glm53_bf16_gemm_capture", run="f32",
                shows="cuBLAS's f32-output routes on cc 10.3 past 16 rows equal their twins over HopperBF16WgmmaDot16"),
            CUBLAS_PIN),
        ("routed_experts", FP8_BLOCK): (Run(property="glm53_trtllm_moe_capture", run="default",
                                            shows="FlashInfer's TRT-LLM block-FP8 MoE equals the trtllm_moe Definitions"),)},
    "sm_100a": {
        ("linear", BF16): (CUBLAS_PIN,), ("logits", BF16): (CUBLAS_PIN,), ("shared_experts", BF16): (CUBLAS_PIN,)},
}
"""What fixes each datacenter Blackwell row's tensor-core step, by architecture."""

_H200_CUBLAS = (Run(property="glm53_bf16_gemm_capture", run="default",
                    shows="cuBLAS's bf16 and f32-output routes on cc 9.0 equal their chains of HopperBF16WgmmaDot16"),
                CUBLAS_PIN)
_H200_FP8 = (Run(property="fp8_block_capture", run="default",
                 shows="CUTLASS's blockwise FP8 GEMM on cc 9.0 equals ScaledMmFp8BlockSharedScale_v1, whose e4m3 k32 step "
                       "the FlashInfer and DeepGEMM linears' Definitions compose"),)

HOPPER_EVIDENCE: Mapping[Key, tuple[Evidence, ...]] = {
    ("linear", BF16): _H200_CUBLAS, ("logits", BF16): _H200_CUBLAS, ("shared_experts", BF16): _H200_CUBLAS,
    ("linear", FP8_BLOCK): _H200_FP8, ("shared_experts", FP8_BLOCK): _H200_FP8,
    ("router", BF16): (Run(property="glm53_bf16_gemm_capture", run="default",
                           shows="the gate's sm_90 ll_bf16 tier and cuBLAS's f32-output routes on cc 9.0"), CUBLAS_PIN),
    ("routed_experts", FP8_BLOCK): (Run(property="glm53_block_fp8_capture", run="v4",
                                        shows="the fused_moe_kernel at GLM-5.3's wgmma tiles equals the MoeExpertFp8 "
                                              "forms over HopperE4m3QgmmaDot32"),)}
"""What fixes each sm_90a row's tensor-core step."""

_TRITON_SM120 = (Run(property="moe_expert_probe", run="default",
                     shows="Triton's bf16 tl.dot on cc 12.0 (the fused_moe_kernel) is HopperBF16WgmmaDot16 on every "
                           "output, where the Ampere step differs"),)

CONSUMER_EVIDENCE: Mapping[Key, tuple[Evidence, ...]] = {
    ("linear", BF16): _TRITON_SM120, ("router", BF16): _TRITON_SM120, ("logits", BF16): _TRITON_SM120,
    ("routed_experts", BF16): _TRITON_SM120}
"""What fixes each batch-invariant sm_120a row's tensor-core step."""


Table = tuple[str, Mode, Mapping[Key, Kernel | NoKernel], NoKernel, Mapping[Key, tuple[Evidence, ...]]]
"""An architecture's rows in a mode: the kernels it states by key, the reason for any other key, and its evidence."""


def _shared(mode: Mode) -> dict[Key, Kernel | NoKernel]:
    """The choices every architecture makes alike in ``mode``."""
    rms, add_rms = (S.RMSNORM_CUDA, S.ADD_RMSNORM_CUDA) if mode is DEFAULT else (S.RMSNORM_TRITON, S.ADD_RMSNORM_INVARIANT)
    return {("embedding", BF16): S.EMBEDDING, ("rmsnorm", BF16): rms, ("add_rmsnorm", BF16): add_rms,
            ("activation", SILU_AND_MUL): S.SILU_MUL, ("add", BF16): S.ADD, ("all_reduce", BF16): AllReduce(),
            ("all_gather", BF16): AllGather(), ("draft_norm", BF16): S.DRAFT_NORM, ("sample", "greedy"): S.TOKEN_SELECT,
            ("sample", "seeded"): SEEDED, ("draft_select", "greedy"): S.TOKEN_SELECT,
            ("accept", "greedy"): Verify(), ("accept", "seeded"): SEEDED, ("rope", BF16): UNEVIDENCED_NEOX,
            ("attention", KV_BF16): UNLIFTED_GQA, ("attention", FP8): UNLIFTED_GQA}


def _blackwell_datacenter(arch: str) -> tuple[Table, ...]:
    """TRT-LLM-gen's sparse MLA, DeepGEMM's block-FP8 linears and TRT-LLM's MoE."""
    default = {
        **_shared(DEFAULT), ("linear", BF16): BF16_LINEAR, ("logits", BF16): BF16_LINEAR, ("linear", FP8_BLOCK): S.MXF8_LINEAR,
        ("all_reduce_rmsnorm", BF16): ALL_REDUCE_RMSNORM, ("batched_linear", BF16): W_UK_T,
        ("norm_rope", FP8): NormRope(), ("query", FP8): FusedQ(),
        ("indexer", FP8): SparseMlaIndexer(logits=dsa.DsaMqaLogitsBlackwell),
        ("sparse_mla", FP8): SparseMla(linear=S.MXF8_LINEAR, batched=W_UV, kv_dot=BlackwellE4m3QmmaDot32,
                                       ragged=RaggedAttention(dot=HopperBF16WgmmaDot16)),
        ("router", BF16): Router(tier="sm100f", dot=HopperBF16WgmmaDot16), ("routed_experts", FP8_BLOCK): RoutedExperts(),
        ("routed_experts", BF16): NoKernel(why="no capture of the bf16 fused_moe_kernel admits a Definition"),
        ("shared_experts", FP8_BLOCK): SharedExperts(linear=S.MXF8_LINEAR, activation=S.SILU_MUL),
        ("shared_experts", BF16): SharedExperts(linear=BF16_LINEAR, activation=S.SILU_MUL)}
    unlifted_bf16_cache = NoKernel(why="the sparse MLA over a bf16 latent cache is not lifted into this package")
    invariant = NoKernel(why=f"no batch-invariant launch on {arch} has a correspondence run, and vLLM has no sparse-MLA "
                             "backend under batch invariance there")
    return ((arch, DEFAULT, default, unlifted_bf16_cache, BLACKWELL_DATACENTER_EVIDENCE.get(arch, {})),
            (arch, INVARIANT, {}, invariant, {}))


def _hopper(arch: str) -> tuple[Table, ...]:
    """FlashInfer's block-FP8 linears; the Triton MoE and the sparse MLA backends here are not lifted."""
    default = {
        **_shared(DEFAULT), ("linear", BF16): BF16_LINEAR, ("logits", BF16): BF16_LINEAR,
        ("linear", FP8_BLOCK): S.FLASHINFER_FP8_LINEAR, ("all_reduce_rmsnorm", BF16): ALL_REDUCE_RMSNORM,
        ("router", BF16): Router(tier="sm90", dot=HopperBF16WgmmaDot16),
        ("routed_experts", FP8_BLOCK): TritonExperts(dot=HopperBF16WgmmaDot16, tiles=TRITON_MOE_TILES),
        ("routed_experts", BF16): NoKernel(why="the Triton fused_moe_kernel's default tiles for bf16 experts are not "
                                               "lifted into this package"),
        ("shared_experts", FP8_BLOCK): SharedExperts(linear=S.FLASHINFER_FP8_LINEAR, activation=S.SILU_MUL),
        ("shared_experts", BF16): SharedExperts(linear=BF16_LINEAR, activation=S.SILU_MUL)}
    unlifted = NoKernel(why="FlashMLA's and FlashAttention 3's sparse MLA are not lifted into this package")
    return (arch, DEFAULT, default, unlifted, HOPPER_EVIDENCE), _invariant(arch, {}, {})


def _consumer(arch: str) -> tuple[Table, ...]:
    """The persistent matmul at its default tile (no tuned table for the family), which every unquantized linear,
    the router's gate and the logits alike, runs under batch invariance; and the Triton experts."""
    persistent = PersistentLinear(dot=HopperBF16WgmmaDot16)
    lifted: dict[Key, Kernel] = {
        ("linear", BF16): persistent, ("router", BF16): persistent, ("logits", BF16): persistent,
        ("routed_experts", BF16): TritonExperts(dot=HopperBF16WgmmaDot16, tiles=TRITON_MOE_TILES)}
    return ((arch, DEFAULT, {}, NoKernel(why=f"no default-mode serving on {arch} is recorded or asserted"), {}),
            _invariant(arch, lifted, CONSUMER_EVIDENCE))


def _invariant(arch: str, lifted: Mapping[Key, Kernel], evidence: Mapping[Key, tuple[Evidence, ...]]) -> Table:
    """Batch-invariant mode: the Triton norms and every all-reduce by NCCL; FlashInfer's fused all-reduce off; no sparse
    MLA; ``lifted`` the architecture's own kernels."""
    given = {**_shared(INVARIANT), ("linear", FP8_BLOCK): NO_FP8_INVARIANT, ("shared_experts", FP8_BLOCK): NO_FP8_INVARIANT,
             ("routed_experts", FP8_BLOCK): NO_FP8_INVARIANT,
             ("routed_experts", BF16): NoKernel(why="the Triton experts' Definitions are recorded on no other card"),
             **lifted, ("all_reduce_rmsnorm", BF16): NoKernel(why="batch invariance turns FlashInfer's fused all-reduce off"),
             **{(op, f): NO_SPARSE_INVARIANT for op in ("norm_rope", "query", "indexer", "sparse_mla") for f in (FP8, KV_BF16)}}
    return arch, INVARIANT, given, UNLIFTED_PERSISTENT, evidence


def _rows(tables: Sequence[Table]) -> tuple[Choice, ...]:
    """A choice for every key any table states, in every table: its own, else its reason; a tensor-core kernel without
    evidence is a gap."""
    keys = dict.fromkeys(key for _, _, given, _, _ in tables for key in given)

    def choice(arch: str, mode: Mode, key: Key, kernel: Kernel | NoKernel, shown: tuple[Evidence, ...]) -> Choice:
        if key[0] in TENSOR_CORE and not isinstance(kernel, NoKernel) and not shown:
            kernel = UNEVIDENCED_STEP
        return Choice(architecture=arch, mode=mode, ops=(key,), kernel=kernel,
                      evidence=() if isinstance(kernel, NoKernel) else shown)
    return tuple(choice(arch, mode, key, given.get(key, rest), evidence.get(key, ()))
                 for arch, mode, given, rest, evidence in tables for key in keys)


CHOICES: tuple[Choice, ...] = _rows((*_blackwell_datacenter("sm_103a"), *_blackwell_datacenter("sm_100a"),
                                     *_hopper("sm_90a"), *_consumer("sm_120a")))
"""Every choice; no two share an architecture, mode and run."""

@dataclass(frozen=True, kw_only=True)
class Dispatch:
    """One configuration's rows by run of keys (its architecture's in its mode), the programs its passes run, its
    drafter (None without drafting) and the walkers of its blocks' regions."""

    configuration: Configuration
    kernels: Mapping[tuple[Key, ...], Kernel | NoKernel]
    programs: Mapping[str, Program]
    drafter: Drafter | None
    walkers: Mapping[str, Walker]

    @classmethod
    def of(cls, configuration: Configuration, model: Model, *, choices: Sequence[Choice],
           programs: Mapping[str, Program], drafters: Mapping[str, Drafter], walkers: Mapping[str, Walker]) -> Dispatch:
        """The registries of an `Extensions` (`Extensions.dispatch`), resolved for ``configuration``. Refused
        ``no-program`` for a drafting method no drafter is, and ``no-kernel``, naming every operation or run without
        a kernel, unless every run of operations the programs give ``model`` has one."""
        arch, mode = configuration.card.arch, configuration.mode
        drafter = None
        if configuration.drafting is not None:
            drafter = drafters.get(configuration.drafting.method)
            if drafter is None:
                raise Refused("no-program", f"drafting by {configuration.drafting.method!r}, which no drafter is")
        d = cls(configuration=configuration, programs=programs, drafter=drafter, walkers=walkers,
                kernels={c.ops: c.kernel for c in choices if (c.architecture, c.mode) == (arch, mode)})
        missing = [k.detail for _, k in d.runs(model) if isinstance(k, Refused)]
        if missing:
            raise Refused("no-kernel", "; ".join(dict.fromkeys(missing)))
        return d

    def runs(self, model: Model) -> Iterator[tuple[Sequence[Op], Kernel | Refused]]:
        """Every run of operations a step can plan on ``model``, seeded sampling aside (the target's pass, its head,
        and with drafting the verifying head and the drafter's passes), with its kernel; an operation that starts no
        run with a kernel, alone with its refusal."""
        at = Pass(programs=self.programs, configuration=self.configuration, layer=None, draft_pass=0, launch_tokens=1,
                  verifies=False, sampling="greedy")
        passes = [at.program("target")(model, at), at.program("head")(model, at)]
        if self.drafter is not None:
            passes += [at.program("head")(model, replace(at, verifies=True)), *self.drafter.passes(model, at)]
        for program in passes:
            i = 0
            while i < len(program):
                try:
                    kernel, n = self.match(program, i)
                except Refused as e:
                    yield program[i:i + 1], e
                    i += 1
                    continue
                yield program[i:i + n], kernel
                i += n

    @property
    def pins(self) -> frozenset[Pin]:
        """Every pin a launch of this configuration's kernels can name, which serving must arm (`recorder.pins.cover`)."""
        return frozenset().union(*(pins(k) for k in self.kernels.values() if not isinstance(k, NoKernel)))

    def kernel(self, *ops: Key) -> Kernel:
        """The kernel of the run ``ops``. Refused ``no-kernel`` where its row holds none, or there is no row."""
        found = self.kernels.get(ops)
        where = " + ".join(" ".join(k) for k in ops)
        where += f" on {self.configuration.card.arch} in mode {self.configuration.mode.value}"
        if found is None:
            raise Refused("no-kernel", f"{where}: no choice")
        if isinstance(found, NoKernel):
            raise Refused("no-kernel", f"{where}: {found.why}")
        return found

    def match(self, program: Sequence[Op], i: int) -> tuple[Kernel, int]:
        """The kernel of the longest run of ``program``'s operations from the ``i``th that a row names, and the run's
        length."""
        keys = [(op.operation, op.format) for op in program[i:]]
        for n in range(min(len(keys), max(map(len, self.kernels), default=1)), 1, -1):
            if tuple(keys[:n]) in self.kernels:
                return self.kernel(*keys[:n]), n
        return self.kernel(keys[0]), 1
