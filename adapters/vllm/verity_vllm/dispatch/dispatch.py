"""Which kernel vLLM runs for an operation on a card, and the Definitions that compute it: one row per (build, arch, operation,
format, mode)."""
from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from verity.circuits.ops import prims

from verity_vllm.dispatch.vllm_build import VLLM

#: the package the variants and rules are named under
OP_CIRCUITS = "op_circuits.registry"


@dataclass(frozen=True)
class Row:
    """``arch`` is the card's ``sm_XY`` (or ``*``); ``mode`` is ``default`` (vLLM's served defaults), ``batch_invariant``, ``*``,
    or a declared engine setting ``name=value``.  ``kernel`` None is a refusal, ``why`` its reason.  Names are
    ``module.attribute`` under `OP_CIRCUITS`: ``calls`` the Definitions one launch runs, in call order; ``variants`` the
    Definitions one of which a launch binds (the target's form first, or the one ``rule`` picks); ``rule`` the function that sets
    launch statics or picks a variant; ``statics`` the kernel's own launch statics (its tile, its step: ``DOT`` names a
    primitive of `verity.circuits.ops.prims`); ``step`` names the `GemmTarget` field holding a variant's DOT; ``scales`` is the layout the kernel stores
    block-FP8 weight scales in; ``pinned`` names the mapping of the statics (heads and widths among them) its Definitions are
    pinned at, the one geometry the row covers."""
    arch: str
    operation: str
    format: str
    mode: str
    kernel: str | None
    variants: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()
    statics: Mapping[str, Any] = field(default_factory=dict, hash=False)
    rule: str | None = None
    why: str | None = None
    step: str | None = None
    scales: str | None = None
    pinned: str | None = None
    build: str = VLLM

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        return self.build, self.arch, self.operation, self.format, self.mode


def _r(arch: str, operation: str, fmt: str, mode: str, kernel: str | None, *variants: str, **kw: Any) -> Row:
    return Row(arch, operation, fmt, mode, kernel, tuple(variants), **kw)


def _rs(archs: tuple[str, ...], operation: str, fmt: str, mode: str, kernel: str | None, *variants: str, **kw: Any) -> tuple[Row, ...]:
    """One row per arch of ``archs``, alike."""
    return tuple(_r(a, operation, fmt, mode, kernel, *variants, **kw) for a in archs)


#: the cards that run Ampere's tensor-core step (mma.sync m16n8k16)
_AMPERE_STEP = ("sm_80", "sm_89")

ROWS: tuple[Row, ...] = (
    # sm_90: H100, H200
    _r("sm_90", "linear", "bf16", "default", "cublas", "cublas_bf16.CublasSplitKGemmWord", "b1.GemmV2",
       rule="bf16_gemm_check.default_cublas_route", step="dot"),
    _r("sm_90", "linear_f32out", "bf16", "default", "cublas", "cublas_bf16.GemmF32OutWord", "cublas_bf16.CublasSplitKGemmF32OutWord",
       rule="bf16_gemm_check.default_cublas_route", step="dot"),
    _r("sm_90", "router_linear", "bf16", "default", "cutedsl_ll_bf16", "ll_bf16.LlBf16DotprodGemmWord", "ll_bf16.LlBf16SplitKGemmWord",
       rule="bf16_gemm_check.dispatch_sm90"),
    _r("sm_90", "linear", "fp8_block128", "default", "flashinfer_deepgemm", "deepgemm.FlashInferFp8Linear", "deepgemm.DeepGemmFp8Linear",
       rule="deepgemm.fp8_linear_branch"),
    _r("sm_90", "attention.sparse_mla", "bf16", "default", "fa3", pinned="sparse_mla.SPARSE_MLA_GLM53"),
    _r("sm_90", "attention.sparse_mla", "fp8_kv", "default", "flashmla", pinned="flashmla_dsv32.FLASHMLA_GLM53"),
    _r("sm_90", "attention.dense_prefill", "bf16", "default", "fa3"),
    _r("sm_90", "moe_experts.tuned_tile", "bf16", "default", "target_dot"),
    _r("sm_90", "moe_experts.tuned_tile", "fp8_block128", "default", "triton_mma_rule", rule="fp8_moe.sm90_dot"),
    _r("sm_90", "indexer.logits", "fp8", "default", "deepgemm_hopper", "dsa.DsaMqaLogitsV3"),
    # sm_103: B300
    # the TRT-LLM-gen kernels' tileSizeKv and UTCHMMA bf16 k16 / UTCQMMA e4m3 k32 steps; FA4's tile
    _r("sm_103", "attention.sparse_mla", "bf16", "default", "trtllm_gen", "sparse_mla_trtllm.SparseMlaTrtllm",
       statics={"BN": 128, "DOT": "HopperBF16WgmmaDot16"}, pinned="sparse_mla_trtllm.SPARSE_MLA_TRTLLM_GLM53"),
    _r("sm_103", "attention.sparse_mla", "fp8_kv", "default", "trtllm_gen", "sparse_mla_trtllm.SparseMlaE4m3Trtllm",
       rule="sparse_mla_trtllm.ctas_kv", statics={"BN": 128, "DOT": "BlackwellE4m3QmmaDot32"},
       pinned="sparse_mla_trtllm.SPARSE_MLA_E4M3_TRTLLM_GLM53"),
    _r("sm_103", "attention.dense_prefill", "bf16", "default", "trtllm_ragged", "ragged_mha_trtllm.RaggedMhaTrtllm",
       "ragged_mha_trtllm.RaggedMhaContextTrtllm", statics={"BN": 128, "DOT": "HopperBF16WgmmaDot16"},
       pinned="ragged_mha_trtllm.RAGGED_MHA_TRTLLM_GLM53"),
    _r("sm_103", "attention.masked_prefill", "bf16", "default", "fa4_masked", "masked_mha_fa4.MaskedMhaFa4",
       "masked_mha_fa4.MaskedMhaContextFa4", statics={"BN": 128, "DOT": "HopperBF16WgmmaDot16"},
       pinned="masked_mha_fa4.MASKED_MHA_FA4_GLM53"),
    _r("sm_103", "linear", "fp8_block128", "default", "deepgemm_mxf8", calls=("deepgemm.Fp8GroupQuantUe8m0Byte", "deepgemm.ScaledMmMxf8Rows"),
       scales="ue8m0_rows"),
    _r("sm_103", "moe_experts.tuned_tile", "fp8_block128", "default", "triton_tcgen05_rule", rule="fp8_moe.tcgen05_dot"),
    _r("sm_103", "indexer.logits", "fp8", "default", "deepgemm_blackwell", "dsa.DsaMqaLogitsBlackwell"),
    # the fp8 latent cache's own launches under FLASHINFER_MLA_SPARSE: its row, the decode query's quantisations, and the dense
    # prefill's context read back and its other rows' query
    _r("sm_103", "attention.latent_cache", "fp8_kv", "default", "fused_norm_rope", calls=("dsa_ds_mla.DsaLatentRowFp8",)),
    _r("sm_103", "attention.query_quant", "fp8_kv", "default", "fused_q_cutedsl", calls=("dsa_e4m3.DsaMqaQCuteDsl",)),
    _r("sm_103", "indexer.query_quant", "fp8", "default", "fused_q_cutedsl", calls=("dsa_e4m3.DsaIndexerQCuteDsl",)),
    _r("sm_103", "attention.decode_quant", "fp8_kv", "default", "static_scaled_fp8_quant", calls=("fp8_static.Fp8StaticQuantCudaRow",)),
    _r("sm_103", "attention.cache_dequant", "fp8_kv", "default", "fp8_kv_dequant", calls=("fp8_static.Fp8KvDequantRow",)),
    _r("sm_103", "linear", "bf16", "default", "cublas", "cublas_bf16.CublasSplitKGemmWord", "b1.GemmV2",
       rule="bf16_gemm_check.default_cublas_route", step="dot"),
    _r("sm_103", "linear_f32out", "bf16", "default", "cublas", "cublas_bf16.GemmF32OutWord", "cublas_bf16.CublasSplitKGemmF32OutWord",
       rule="bf16_gemm_check.default_cublas_route", step="dot"),
    _r("sm_103", "moe_experts", "fp8_block128", "default", "trtllm_moe", "trtllm_moe_routed.MoeFfnTrtllm"),
    _r("sm_103", "moe_experts.input_quant", "fp8_block128", "default", "per_token_group_quant_ue8m0", calls=("deepgemm.Fp8GroupQuantUe8m0",)),
    _r("sm_103", "router_linear", "bf16", "default", "cutedsl_ll_bf16_cc10x", "ll_bf16.LlBf16DotprodGemmWord",
       "ll_bf16.LlBf16SplitKGemmWord", rule="bf16_gemm_check.dispatch_sm100f"),
    # vLLM's batch-invariant Triton GEMM (`matmul_kernel_persistent`); on Ampere's step the first variant is the accepted kind
    *_rs(_AMPERE_STEP, "linear", "bf16", "batch_invariant", "triton_persistent", "b1.Gemm", "b1.GemmV2", step="dot"),
    _r("sm_90", "linear", "bf16", "batch_invariant", "triton_persistent", "b1.GemmV2", step="dot"),
    _r("sm_120", "linear", "bf16", "batch_invariant", "triton_persistent", "b1.GemmV2", step="dot"),
    _r("sm_100", "linear", "bf16", "batch_invariant", None,
       why="vLLM's tuned 'blackwell' table of matmul_kernel_persistent is not pinned and no batch-invariant launch "
                                "on cc 10.0 has a correspondence run"),
    _r("sm_103", "linear", "bf16", "batch_invariant", None,
       why="vLLM has no sparse-MLA backend under batch invariance on cc 10.3 (FLASHINFER_MLA_SPARSE and "
                                "FLASHMLA_SPARSE refuse it), and no batch-invariant launch on cc 10.3 has a correspondence run"),
    # the same launch, then `output + bias` in bf16, as one Call
    *_rs(_AMPERE_STEP, "linear_bias", "bf16", "batch_invariant", "triton_persistent", "gemm_bias.GemmBias"),
    _r("sm_90", "linear_bias", "bf16", "batch_invariant", "triton_persistent", "gemm_bias.GemmBiasV2", step="dot"),
    _r("sm_120", "linear_bias", "bf16", "batch_invariant", "triton_persistent", "gemm_bias.GemmBiasV2", step="dot"),
    # the bf16 `fused_moe_kernel`: the w13 launch, then the w2 launch with the routed weight
    *_rs(_AMPERE_STEP, "moe_experts", "bf16", "*", "triton_fused_moe", calls=("moe.MoeExpertGemm", "moe.MoeExpertGemmW")),
    *_rs(("sm_90", "sm_120"), "moe_experts", "bf16", "*", "triton_fused_moe", calls=("moe.MoeExpertGemmV2", "moe.MoeExpertGemmWV2"),
         step="dot"),
    _r("sm_103", "moe_experts", "bf16", "*", None, why="no capture of the bf16 fused_moe_kernel on cc 10.3 admits a Definition"),
    # `CutlassFp8BlockScaledMMKernel`: the v1 forms hard-code sm_90's step, the v3 forms take the card's (`fp8_vocab.block_gemm`)
    _r("sm_90", "linear", "fp8_block128", "fp8_block_gemm=cutlass", "cutlass_block_fp8", "fp8.ScaledMmFp8BlockSharedScale"),
    _r("sm_120", "linear", "fp8_block128", "fp8_block_gemm=cutlass", "cutlass_block_fp8", "fp8.ScaledMmFp8BlockSharedScaleV3",
       step="fp8_block_dot"),
    # FlashAttention's forward, by the version vLLM selects or the engine declares
    *_rs(_AMPERE_STEP, "attention.mha", "bf16", "*", "fa2", "b1.AttentionV3"),
    _r("sm_90", "attention.mha", "bf16", "*", "fa3", "fa3_check_inf.AttentionV4", "b1.AttentionV2", step="dot"),
    _r("sm_90", "attention.mha", "bf16", "flash_attn_version=2", "fa2", "b1.AttentionV2", step="dot"),
    _r("sm_120", "attention.mha", "bf16", "*", "fa2", "fa2_check_inf.AttentionV5", step="dot"),
    # `_C.rms_norm` and `_C.fused_add_rms_norm`
    _r("*", "rmsnorm", "bf16", "batch_invariant", "triton_rms_norm", "b1.RMSNormTriton"),
    _r("*", "rmsnorm", "bf16", "default", "rms_norm_vec8", "cuda_rmsnorm.RMSNormCudaVector8", rule="cuda_rmsnorm.launch_block"),
    _r("*", "add_rmsnorm", "bf16", "batch_invariant", "fused_add_rms_norm", "b1.RMSNormFusedCuda", "value_inputs.RMSNormFusedCudaV4"),
    _r("*", "add_rmsnorm", "bf16", "default", "fused_add_rms_norm_vec8", "cuda_rmsnorm.RMSNormFusedCudaVector8",
       rule="cuda_rmsnorm.launch_block"),
)

#: the launch names `targets.kernel_of` takes, by (operation, format) at vLLM's served defaults
LAUNCHES: dict[str, tuple[str, str]] = {
    "bf16_linear": ("linear", "bf16"), "bf16_f32out": ("linear_f32out", "bf16"), "router_gemm": ("router_linear", "bf16"),
    "fp8_block_linear": ("linear", "fp8_block128"), "sparse_mla": ("attention.sparse_mla", "bf16"),
    "sparse_mla_fp8": ("attention.sparse_mla", "fp8_kv"), "dense_mha_prefill": ("attention.dense_prefill", "bf16"),
    "masked_mha_prefill": ("attention.masked_prefill", "bf16"), "bf16_moe_tuned_tile": ("moe_experts.tuned_tile", "bf16"),
    "fp8_moe_tuned_tile": ("moe_experts.tuned_tile", "fp8_block128"), "fp8_moe_experts": ("moe_experts", "fp8_block128"),
    "dsa_mqa_logits": ("indexer.logits", "fp8")}

#: the CUDA symbols a record names for a row's ``kernel``, in launch order: FlashAttention's forward, TRT-LLM-gen's ragged MHA
#: and CUTLASS's block-FP8 GEMM
SYMBOLS: dict[str, tuple[str, ...]] = {
    "fa2": ("flash_fwd_splitkv_kernel",), "fa3": ("FlashAttnFwdSm90",), "trtllm_ragged": ("fmhaSm103a",),
    "cutlass_block_fp8": ("cutlass_3x_gemm_fp8_blockwise", "sm90_fp8_blockwise")}

_INDEX: dict[str, Any] = {}


def _index() -> dict[tuple[str, str, str, str, str], Row]:
    if _INDEX.get("rows") is not ROWS:
        _INDEX.update(rows=ROWS, by={r.key: r for r in ROWS})
    return _INDEX["by"]


def dispatch(arch: str, operation: str, fmt: str, mode: str, build: str = VLLM) -> Row:
    """The build's most specific row for the key: an exact arch before ``*``, then an exact mode.  A row whose ``kernel`` is
    None is returned too (a refusal); `LookupError` names the key where no row matches."""
    by = _index()
    for a in (arch, "*"):
        for m in (mode, "*"):
            if (row := by.get((build, a, operation, fmt, m))) is not None:
                return row
    raise LookupError(f"no dispatch row for {operation} {fmt} on {arch} in mode {mode} (vLLM {build})")


def recognize(arch: str, kernel: str, operation: str, fmt: str, build: str = VLLM, mode: str | None = None) -> Row:
    """The row of ``operation`` on ``fmt`` and ``arch`` (in ``mode`` or ``*`` where given) whose kernel is the recorded
    ``kernel``; `LookupError` where none is."""
    for a in (arch, "*"):
        for r in ROWS:
            if (r.build, r.arch, r.operation, r.format, r.kernel) == (build, a, operation, fmt, kernel) \
                    and (mode is None or r.mode in (mode, "*")):
                return r
    raise LookupError(f"no dispatch row runs {kernel} for {operation} {fmt} on {arch} (vLLM {build})")


def kernel(row: Row) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """A row's Definitions (its variants, in order) and kernel statics, ``DOT`` resolved to its primitive."""
    return tuple(resolve(v) for v in row.variants), {k: getattr(prims, v) if k == "DOT" else v for k, v in row.statics.items()}


def pinned(row: Row) -> Mapping[str, Any]:
    """The statics the row's Definitions are pinned at; `LookupError` where the row pins none."""
    if row.pinned is None:
        raise LookupError(f"dispatch row {row.key} pins no geometry")
    return resolve(row.pinned)


def resolve(name: str) -> Any:
    """A variant or rule named ``module.attribute`` under `OP_CIRCUITS`."""
    module, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(f"{OP_CIRCUITS}.{module}"), attr)


__all__ = ["LAUNCHES", "OP_CIRCUITS", "ROWS", "SYMBOLS", "Row", "dispatch", "kernel", "pinned", "recognize", "resolve"]
