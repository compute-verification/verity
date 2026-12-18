"""Target-keyed registered numerical bindings — the Definition variant a GEMM / attention launch binds to on the declared target.

Two facts of the `TargetProfile` decide a launch's Definition, and the two registries
split along them:

* the GEMM *launch geometry* (tiling table / default tiling, the k16 step the Triton kernel lowers to) is `verity_vllm.program.frontend.gemm_targets`:
  `TargetProfile.gemm_target()` -> `GemmTarget{key, vllm_arch_family, tuned_table, dot, kind, evidence}`; `ada` / `ampere` /
  `hopper` / `blackwell_consumer` are registered there, anything else is `UnregisteredGemmTarget` (fail closed).  This module holds NO table copy: it resolves the
  record's `dot` NAME to the registered step primitive (`DOTS`) and binds the Definition;
* the *attention chain* is keyed by the effective FA version (`TargetProfile.effective_flash_attn_version()`: the declared knob, else vLLM's
  selector default for the capability — 3 on cc 9.x, 2 below) and by the target's step:
    FA2 -> `BN = fa2_kblock_n(D)` (128 at D <= 64, else 64; constant per head dim), `INV = Fa2InvSum_v1` (`sum == 0 ? 1 : 1/sum`);
    FA3 -> `BN = fa3_kblock_n(D, seqlen_q, NH // KVH)` (vllm-flash-attn 506341a1 `hopper/tile_size.h::tile_size_fwd_sm90` with
           `heuristics.h::use_one_mma_wg`: at D <= 64 the decode launch (`seqlen_q * (NH/KVH) <= 64`) runs the 64 x 192 tile, prefill
           192 x 128; at D = 128 both run kBlockN 128; at D = 256 every launch runs 128 x 80), `INV = Fa3InvSum_v1`
           (`sum == 0 || sum != sum ? 0 : 1/sum`).
  the card's `attention.mha` dispatch rows say which versions have a registered chain; `check_flash_attn_registered` refuses
  the rest with the reason.

The Definition ids: on an Ampere-family step under FA2 the kinds are the accepted records' (`Gemm_v1{K,N}`, `Attention_v3{T,NH,KVH,D,BN}`:
their Program digests do not move).  Every other combination binds the statics-lifted chains `Gemm_v2{K,N,DOT}` /
`Attention_v2{T,NH,KVH,D,BN,DOT,INV}` (`b1.GemmV2`, `b1.AttentionV2`: the same bodies with the step and the epilogue as declared
statics).  Three consumers read this module for "which registered function does
this launch compute on the declared target": the Bet A builder (`verity_vllm.program.frontend.rules.vllm_bindings`), the eager Match resolver
(`verity_vllm.observe.fold.patterns`) and, through the run header's recorded target, the collector.  The per-target correspondence (the workload's Match
replay on the captured operands) is checked bit for bit, never a tolerance.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from verity.circuits.defs import PrimitiveDefinition, SpecializedDefinition, bind
from verity.circuits.ops.prims import (
    BlackwellE4m3QmmaDot32,
    BlackwellNvf4OmmaDot64,
    HopperBF16WgmmaDot16,
    HopperE4m3MmaV2Dot32,
    HopperE4m3QgmmaDot32,
)

from verity_vllm.definitions.evidence import entry
from verity_vllm.definitions.numerics import fa3_model as FA3
from verity_vllm.definitions.registry import (
    attention_vocab,
    b1,
    fp8,
    fp8_vocab,
    nvfp4,
)
from verity_vllm.definitions.registry import dense as DN
from verity_vllm.definitions.registry import fa2_check_inf as F2
from verity_vllm.definitions.registry import fa2_softcap as F2S
from verity_vllm.definitions.registry import fa3_check_inf as F3
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import value_inputs as VI
from verity_vllm.definitions.registry.hopper import Fa3InvSum
from verity_vllm.program.frontend import dispatch as dp
from verity_vllm.program.frontend.gemm_targets import GemmTarget, UnregisteredGemmTarget

if TYPE_CHECKING:
    from verity_vllm.program.frontend.target_profile import TargetProfile


class UnregisteredTarget(ValueError):
    """The declared target has no registered numerical binding for the requested launch family."""


#: the registered k16 step primitives by the name a `GemmTarget.dot` record carries.
DOTS: dict[str, Any] = {"AmpereBF16TcDot16": P.AmpereBF16TcDot16, "HopperBF16WgmmaDot16": HopperBF16WgmmaDot16}
#: the registered e4m3 k32 step primitives by the name a `GemmTarget.fp8_dot` record carries.
FP8_DOTS: dict[str, Any] = {"HopperE4m3QgmmaDot32": HopperE4m3QgmmaDot32, "HopperE4m3MmaV2Dot32": HopperE4m3MmaV2Dot32,
                            "BlackwellE4m3QmmaDot32": BlackwellE4m3QmmaDot32}
#: the registered NVFP4 k64 block-scaled step primitives by the name a `GemmTarget.fp4_dot` record carries.
FP4_DOTS: dict[str, Any] = {"BlackwellNvf4OmmaDot64": BlackwellNvf4OmmaDot64}

#: attention-chain registration per tensor-core step family (`TargetProfile.tensor_core_family`).
TARGETS: dict[str, dict[str, Any]] = {
    "ampere": {"dot_id": "AmpereBF16TcDot16_v2",
               "instruction": "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (Triton tl.dot on sm_80/sm_89; FA2 CUTLASS)",
               "pipeline": "veritor.core.silicon_total.AMPERE_BF16_DOT16_TOTAL (groups 8+8, width 25, floor -132; A100 + RTX 4090 conform)",
               "evidence": {"attention_fa2": "D=128 (BN=64) and D=64 (BN=128) replays; canaries; an A100 workload's Match replay"}},
    "hopper": {"dot_id": "HopperBF16WgmmaDot16_v1",
               "instruction": "wgmma.mma_async.sync.aligned.m64nNk16.f32.bf16.bf16 (Triton tl.dot on sm_90) / mma.sync.m16n8k16 (FA2 CUTLASS JIT to sm_90)",
               "pipeline": "veritor.core.silicon_total.HOPPER_BF16_WGMMA_K16 (one group of 16, width 26, floor -133) = "
                           "silicon.HOPPER_BF16_M16N8K16 (Hawkeye H100)",
               "evidence": {"attention_fa2": "the forced-FA2 workload `…__h100__…__bi-eager-fa2`'s Match replay (D=64, BN=128, DOT=Hopper, INV=Fa2InvSum)",
                            "moe_expert": "Triton lowers the bf16 fused_moe_kernel's tl.dot to wgmma k16 or to MMA v2's mma.sync m16n8k16, whose "
                                          "HMMA.16816 on cc 9.0 is silicon.HOPPER_BF16_M16N8K16, the wgmma step's parameters and not the Ampere "
                                          "step (silicon.instructions); cc 9.0, 132 SMs, vLLM d9105ea80, served defaults: "
                                          "the compiled Match equals MoeExpertGemm_v2 / MoeExpertGemmW_v2{DOT=HopperBF16WgmmaDot16_v1} "
                                          "on 672 of 672 rows each at the tuned tiles of 1 to 303 rows, where the _v1 binding matched 27 of 1,344; "
                                          "eager under batch invariance, whose launches take the same tuned tiles: the "
                                          "Match folds every expert row of 32 steps to these Definitions, and tier A on its "
                                          "rerun's capture evaluates 1,536 of 1,536 rows "
                                          "exactly at the gates, each launch's 384 rows of decode step 1 and 384 of the prefill",
                            "attention_fa3": "D=128, BN=128, 39 leaves exact, positions 0..526; D=64 (BN 128 prefill / "
                                             "192 decode) — the native FA3 workload's Match replay"}},
    "blackwell_consumer": {"dot_id": "HopperBF16WgmmaDot16_v1",
                           "instruction": "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (cc 12.0 has no wgmma; under VLLM_BATCH_INVARIANT=1 "
                                          "vLLM's linear layers run the Triton matmul_kernel_persistent, then `output + bias` in bf16, at every M; "
                                          "other bf16 matmuls stay on cuBLASLt with split-K disabled, the same chain without a bias)",
                           "pipeline": "verity.circuits.silicon.models.HOPPER_BF16_M16N8K16 (one group of 16, width 26, floor -133; the cc 12.0 mma.sync entry of "
                                       "verity.circuits.silicon.instructions) = HOPPER_BF16_WGMMA_K16's parameters",
                           "fa2_construction": "check-inf-per-iteration",
                           "evidence": {"attention_fa2": "RTX PRO 6000 (cc 12.0, 188 SMs, driver 595.91): property "
                                                         "fa2_target_capture ef4b2584 (art:d342a748): vLLM selects FLASH_ATTN "
                                                         "FA2; _vllm_fa2_C carries cc 8.0 SASS + compute_80 PTX, so the kernel is the driver's JIT; "
                                                         "kBlockM 64, kBlockN fa2_kblock_n(D) at D 64/96/128/256; MUFU ex2/rcp = core's tables on all "
                                                         "2^32 inputs; 19,232 rows (122,228 heads) equal Attention_v2 with this DOT and Fa2InvSum on "
                                                         "every finite head (Attention_v3: 997 differ); fa_tap_exactness 9dee6b6f / 9403e9fe guarded "
                                                         "(art:592bc0ae)",
                                        "gemm_bias": "RTX PRO 6000 (driver 580.173.02), torch 2.13.0+cu129, vLLM d9105ea80 under "
                                                     "VLLM_BATCH_INVARIANT=1: linear_batch_invariant(x, W, b) on a biased qkv linear of the bf16 "
                                                     "sweep (K 896, N 1152) launches matmul_kernel_persistent, then a bf16 add, at M 1, 2, 7 and 256; all "
                                                     "306,432 words equal BiasAdd_v1(Gemm_v2{DOT=HopperBF16WgmmaDot16_v1}), and 80,572 of them "
                                                     "differ from the bias added before the rounding (F.linear's cuBLASLt epilogue)"}},
    "blackwell_ultra": {"dot_id": "HopperBF16WgmmaDot16_v1",
                             "instruction": "tcgen05.mma.cta_group::1.kind::f16 (SASS UTCHMMA), a k16 step into a TMEM accumulator",
                             "pipeline": "HOPPER_BF16_WGMMA_K16's parameters (one group of 16, width 26, floor -133)",
                             "evidence": {"sparse_mla": "glm53_b300_sparse_mla_capture "
                                                        f"({entry('glm53_dsa_capture', (10, 3))['run_record']})"}},
}


def target_family(profile: TargetProfile) -> str:
    fam = profile.tensor_core_family
    if fam not in TARGETS:
        raise UnregisteredTarget(f"compute capability {profile.capability_str}: no registered tensor-core pipeline ({fam})")
    return fam


def gemm_target(profile: TargetProfile, arch_family: Any = ...) -> GemmTarget:
    """The registered GEMM specialization of the target (`gemm_targets.GemmTarget`), re-raised as `UnregisteredTarget` when there is none."""
    try:
        return profile.gemm_target(arch_family)
    except UnregisteredGemmTarget as e:
        raise UnregisteredTarget(str(e)) from e


def _row(profile: TargetProfile, operation: str, fmt: str, mode: str, *, refuse: bool = True) -> dp.Row | None:
    try:
        row, why = dp.dispatch(profile.sm_arch, operation, fmt, mode), None
    except LookupError as e:
        row, why = None, f"numerics_unregistered: {e}"
    if row is not None and row.kernel is None:
        why = f"numerics_unregistered: {operation} {fmt} on cc {profile.capability_str}: {row.why}"
    if why is not None and refuse:
        raise UnregisteredTarget(why)
    return None if why else row


def _fa_row(profile: TargetProfile) -> dp.Row | None:
    try:
        return dp.recognize(profile.sm_arch, f"fa{profile.effective_flash_attn_version()}", "attention.mha", "bf16")
    except LookupError:
        return None


def row_statics(row: dp.Row) -> dict[str, Any]:
    """A row's kernel statics, ``DOT`` resolved to its registered step primitive."""
    return {k: ({**DOTS, **FP8_DOTS}[v] if k == "DOT" else v) for k, v in row.statics.items()}


def served_kernel(profile: TargetProfile, operation: str, fmt: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The Definitions (its row's variants, in order) and `row_statics` of the declared target's row for `operation` on `fmt` at
    vLLM's served defaults."""
    row = _row(profile, operation, fmt, "default")
    return tuple(dp.resolve(v) for v in row.variants), row_statics(row)


def served_row(profile: TargetProfile, launch: str) -> dp.Row:
    """The row of `launch` (`dispatch.LAUNCHES`) at vLLM's served defaults on the declared target, refused where it has none."""
    gt = gemm_target(profile)
    row = _row(profile, *dp.LAUNCHES[launch], "default", refuse=False) if launch in dp.LAUNCHES else None
    if row is None:
        raise UnregisteredTarget(f"numerics_unregistered: no registered {launch} kernel on {gt.key} (cc {profile.capability_str}; "
                                 f"GemmTarget.kernels)")
    return row


def kernel_of(profile: TargetProfile, launch: str) -> str:
    return str(served_row(profile, launch).kernel)


def registered_kernel(profile: TargetProfile, launch: str) -> str | None:
    """`kernel_of`, None where the declared target registers no kernel for `launch`."""
    try:
        return kernel_of(profile, launch)
    except UnregisteredTarget:
        return None


def kernel_refusal(profile: TargetProfile, launch: str, kernel: str | None = None) -> str | None:
    """None when the declared target registers `kernel` (None: any kernel) for `launch` (`kernel_of`), else why not."""
    try:
        got = kernel_of(profile, launch)
    except UnregisteredTarget as e:
        return str(e)
    if kernel is None or got == kernel:
        return None
    return f"numerics_unregistered: {launch} on cc {profile.capability_str} runs {got!r}, not {kernel!r} (GemmTarget.kernels)"


def recognized(profile: TargetProfile, kernel: str, operation: str, fmt: str) -> str | None:
    """None when the `kernel` a record runs for `operation` on `fmt` is the declared target's at vLLM's served defaults, else why not."""
    try:
        gemm_target(profile)
        row = dp.dispatch(profile.sm_arch, operation, fmt, "default")
        if row.kernel is not None and dp.recognize(profile.sm_arch, kernel, operation, fmt) is row:
            return None
    except UnregisteredTarget as e:
        return str(e)
    except LookupError as e:
        return f"numerics_unregistered: {e}"
    return f"numerics_unregistered: {operation} {fmt} on cc {profile.capability_str} runs {row.kernel!r}, not {kernel!r}"


def router_gemm_tier(profile: TargetProfile, M: int, K: int, N: int) -> tuple[str, dict]:
    """The tier vLLM's `GateLinear` runs for a bf16 router GEMM of M tokens over [N, K] on the declared target: ``("dotprod" |
    "splitk" | "cublas", statics)``; `UnregisteredTarget` where the target registers none."""
    row = served_row(profile, "router_gemm")
    if row.rule is None:
        raise UnregisteredTarget(f"router_gemm {row.kernel!r} on cc {profile.capability_str}: no registered dispatch table")
    return dp.resolve(row.rule)(M, K, N)


def fp8_weight_scale_layout(profile: TargetProfile) -> str:
    """The layout the declared target's ``fp8_block_linear`` kernel stores block-FP8 weight scales in (its row's ``scales``;
    ``f32_blocks`` where it registers no such kernel or the row states none)."""
    try:
        return served_row(profile, "fp8_block_linear").scales or "f32_blocks"
    except UnregisteredTarget:
        return "f32_blocks"


def mqa_logits_spec(profile: TargetProfile, N: int, H: int, D: int) -> SpecializedDefinition:
    """The DSA indexer's logits of one query over N keys on the declared target: its ``dsa_mqa_logits`` row's Definition, else
    `DsaMqaLogits_v3`, DeepGEMM's sm_90 one."""
    from verity_vllm.definitions.registry import dsa
    try:
        fn = dp.resolve(served_row(profile, "dsa_mqa_logits").variants[0])
    except UnregisteredTarget:
        fn = dsa.DsaMqaLogitsV3
    return bind(fn, N=int(N), H=int(H), D=int(D))


def tensor_core_dot(profile: TargetProfile) -> PrimitiveDefinition:
    """The registered k16 step primitive of the declared target (the `GemmTarget.dot` record's primitive)."""
    name = gemm_target(profile).dot
    if name not in DOTS:
        raise UnregisteredTarget(f"GEMM target {profile.capability_str}: step {name!r} has no registered primitive")
    return DOTS[name]


def moe_expert_dot(profile: TargetProfile) -> PrimitiveDefinition | None:
    """The k16 step of the fused-MoE expert GEMMs' Definition on the declared target where its bf16 `moe_experts` row's variants take
    one (`_v2{E,K,N,DOT}`), None for the `_v1` ones.  An unregistered target raises `UnregisteredTarget`."""
    target_family(profile)
    row = _row(profile, "moe_experts", "bf16", "*", refuse=False)
    return tensor_core_dot(profile) if row is not None and row.step == "dot" else None


def gemm_bias_dot(profile: TargetProfile) -> PrimitiveDefinition | None:
    """The k16 step of a biased linear's one-Call Definition `GemmBias_v2{K,N,DOT}` on the declared target, or None: the accepted kinds
    bind `GemmBias_v1`, and a card with no `linear_bias` row keeps `Gemm_v2` + `BiasAdd_v1`.  An unregistered target raises."""
    if uses_accepted_kinds(profile):
        return None
    row = _row(profile, "linear_bias", "bf16", "batch_invariant", refuse=False)
    return tensor_core_dot(profile) if row is not None and row.step == "dot" else None


def gemm_bias_spec(profile: TargetProfile, K: int, N: int) -> SpecializedDefinition | None:
    """The registered one-Call Definition of a batch-invariant linear with a bias (the launch, then `output + bias` in bf16) on the
    declared target, or None when the target keeps the pair as two Calls."""
    row = _row(profile, "linear_bias", "bf16", "batch_invariant", refuse=False)
    if uses_accepted_kinds(profile):
        return bind(dp.resolve(row.variants[0]), K=int(K), N=int(N))
    dot = gemm_bias_dot(profile)
    return None if dot is None else bind(dp.resolve(row.variants[0]), K=int(K), N=int(N), DOT=dot)


def moe_expert_gemm_spec(profile: TargetProfile, E: int, K: int, N: int, *, routed: bool) -> SpecializedDefinition:
    """The registered Definition of one (token, slot) pair of a `fused_moe_kernel` launch on the declared target: the w13 launch
    (`routed` False) or the w2 launch with the routed weight."""
    dot = moe_expert_dot(profile)
    fn = dp.resolve(_row(profile, "moe_experts", "bf16", "*").calls[1 if routed else 0])
    return bind(fn, E=int(E), K=int(K), N=int(N)) if dot is None else bind(fn, E=int(E), K=int(K), N=int(N), DOT=dot)


def moe_tuned_tile_refusal(profile: TargetProfile, kb: Any) -> str | None:
    """None when a tuned bf16 `fused_moe_kernel` tile (vLLM's per-device table, which batch invariance does not override) is one the
    Definitions model on the declared target: one whose `dispatch.ROWS` register ``bf16_moe_tuned_tile`` (cc 9.0: every tile's
    `tl.dot` is the k16 step `moe_expert_dot` names, wgmma or MMA v2, both Hopper's, and a row's chain does not depend on the tile),
    and BLOCK_SIZE_K a multiple of that step; else why not.  The Build's rule and the fold's are this one."""
    if (why := kernel_refusal(profile, "bf16_moe_tuned_tile", "target_dot")) is not None:
        return why
    if not isinstance(kb, int) or isinstance(kb, bool) or kb <= 0 or kb % 16:
        return f"numerics_unregistered: BLOCK_SIZE_K={kb!r} is not a multiple of the k16 step"
    return None


def moe_expert_fp8_dot(profile: TargetProfile) -> PrimitiveDefinition:
    """The e4m3 k32 step of the block-FP8 fused-MoE expert GEMMs (`TritonExperts`' `fused_moe_kernel`) on the declared target: the GEMM
    target's `fp8_moe_dot`, its own measurement rather than the per-tensor FP8 linear's (`fp8_dot`) or the blockwise one's
    (`fp8_block_dot`); refused by name where the target records none."""
    gt = gemm_target(profile)
    dot = FP8_DOTS.get(gt.fp8_moe_dot) if gt.fp8_moe_dot else None
    if dot is None:
        raise UnregisteredTarget(f"block-FP8 fused-MoE experts on {gt.key} ({profile.capability_str}): no registered e4m3 step "
                                 f"(GemmTarget.fp8_moe_dot)")
    return dot


def _fp8_moe_tile_rules() -> dict[str, tuple[Any, Any]]:
    """The rules by the kernel name a `dispatch.ROWS` row gives ``fp8_moe_tuned_tile``: (BM, BN, warps, SWAP_AB) -> e4m3 step, and
    (BM, BN) -> the SWAP_AB vLLM's `enable_swap_ab` takes on that target (fused_moe/utils.py:628-633: cc 9.0 only)."""
    from verity_vllm.definitions.registry import fp8_moe
    return {"triton_mma_rule": (fp8_moe.sm90_dot, lambda bm, bn: bm < 64 and bn >= 64),
            "triton_tcgen05_rule": (fp8_moe.tcgen05_dot, lambda bm, bn: False)}


def moe_expert_fp8_launch_dot(profile: TargetProfile, bm: int, bn: int, warps: int, swap: bool) -> PrimitiveDefinition:
    """The registered e4m3 k32 step of one block-FP8 fused-MoE launch.

    A tuned launch on a target whose `dispatch.ROWS` register ``fp8_moe_tuned_tile`` is tile-dependent: its step is that
    kernel's rule (`_fp8_moe_tile_rules`; cc 9.0's is `fp8_moe.sm90_dot`, cc 10.3's `fp8_moe.tcgen05_dot`, Triton 3.7.1's lowering
    rules).  Other registered targets and batch-invariant launches use their target-wide `GemmTarget.fp8_moe_dot`.
    """
    gemm_target(profile)
    rule = registered_kernel(profile, "fp8_moe_tuned_tile")
    if profile.batch_invariant or rule is None:
        return moe_expert_fp8_dot(profile)
    try:
        dot = _fp8_moe_tile_rules()[rule][0](int(bm), int(bn), int(warps), bool(swap))
    except ValueError as e:
        raise UnregisteredTarget(f"block-FP8 fused-MoE tile {bm}x{bn}, {warps} warps, SWAP_AB={swap}: {e}") from e
    if dot not in FP8_DOTS.values():
        raise UnregisteredTarget(f"block-FP8 fused-MoE tile {bm}x{bn}, {warps} warps, SWAP_AB={swap}: "
                                 f"Triton's step {getattr(dot, 'id', dot)!r} has no registered primitive")
    return dot


def moe_fp8_swap_ab(profile: TargetProfile, bm: int, bn: int) -> bool:
    """The SWAP_AB vLLM's `enable_swap_ab` takes for a tuned block-FP8 `fused_moe_kernel` tile on the declared target (its
    ``fp8_moe_tuned_tile`` kernel's rule, `_fp8_moe_tile_rules`); `UnregisteredTarget` where the target registers none."""
    return bool(_fp8_moe_tile_rules()[kernel_of(profile, "fp8_moe_tuned_tile")][1](bm, bn))


def moe_fp8_tuned_tile_refusal(profile: TargetProfile, bm: Any, bn: Any, kb: Any, warps: Any, swap: Any) -> str | None:
    """None when a tuned (not batch-invariant) block-FP8 `fused_moe_kernel` tile is one the Definitions model on the declared target:
    one whose `dispatch.ROWS` register ``fp8_moe_tuned_tile``, SWAP_AB = `enable_swap_ab` on the target (that kernel's rule,
    `_fp8_moe_tile_rules`), BLOCK_SIZE_K a multiple of the k32 step, and a step selected by that kernel's rule
    (`moe_expert_fp8_launch_dot`) with a registered primitive; else why not.  The Build's rule and the fold's are this one."""
    if (why := kernel_refusal(profile, "fp8_moe_tuned_tile")) is not None:
        return why
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (bm, bn, kb, warps)):
        return f"tiling BLOCK_SIZE_M/N/K={bm!r}/{bn!r}/{kb!r}, num_warps={warps!r} are not positive integers"
    want = moe_fp8_swap_ab(profile, bm, bn)
    if swap is not want:
        return (f"numerics_unregistered: SWAP_AB={swap!r} is not enable_swap_ab(BLOCK_SIZE_M={bm}, BLOCK_SIZE_N={bn}) = {want} on cc "
                f"{profile.capability_str}")
    if kb % 32:
        return f"numerics_unregistered: BLOCK_SIZE_K={kb} is not a multiple of the k32 step"
    try:
        moe_expert_fp8_launch_dot(profile, bm, bn, warps, want)
    except UnregisteredTarget as e:
        return f"numerics_unregistered: {e}"
    return None


def moe_expert_fp8_gemm_spec(profile: TargetProfile, E: int, K: int, N: int, G: int, KB: int, SWAP: bool, *, BM: int, BN: int, WARPS: int,
                             routed: bool) -> SpecializedDefinition:
    """The registered Definition of one (token, slot) pair of a block-FP8 `fused_moe_kernel` launch on the declared target:
    `MoeExpertFp8Gemm(W)_v1{E,K,N,G,KB,SWAP,DOT}`, the w13 launch (`routed` False) or the w2 launch with the routed weight."""
    from verity_vllm.definitions.registry import fp8_moe_experts as X
    return bind(X.MoeExpertFp8GemmW if routed else X.MoeExpertFp8Gemm, E=int(E), K=int(K), N=int(N), G=int(G), KB=int(KB),
                SWAP=bool(SWAP), DOT=moe_expert_fp8_launch_dot(profile, BM, BN, WARPS, SWAP))


def check_flash_attn_registered(profile: TargetProfile) -> int:
    """The effective FA version of the target, refused when the target has no registered attention chain for it."""
    fam = target_family(profile)
    v = profile.effective_flash_attn_version()
    if _fa_row(profile) is None:
        raise UnregisteredTarget(f"flash_attn_version {v} on {fam} ({profile.capability_str}): no registered attention chain")
    return v


def fa3_kblock_n(D: int, seqlen_q: int, qh_per_kvh: int) -> int:
    """kBlockN of the FA3 forward vLLM launches (`fa3_model.kblock_n_for`; D = 256 is GLM-5.3's dense MHA prefill), refused at a head
    dim it has no rule for."""
    try:
        return FA3.kblock_n_for(D, seqlen_q, qh_per_kvh)
    except ValueError as e:
        raise UnregisteredTarget(f"FA3 head dim {D}: no registered kBlockN rule") from e


def fa3_tile_m(D: int, seqlen_q: int, qh_per_kvh: int) -> int:
    """kBlockM of the FA3 forward tile (`fa3_model.kblock_m_for`), refused at a head dim it has no rule for."""
    try:
        return FA3.kblock_m_for(D, seqlen_q, qh_per_kvh)
    except ValueError as e:
        raise UnregisteredTarget(f"FA3 head dim {D}: no registered kBlockM rule") from e


def fa3_check_inf(profile: TargetProfile) -> bool:
    """True when the target builds FA3's attention rows with the per-iteration `Check_inf` chain (`Attention_v4`):
    an effective FA3 target whose effective `fa3_construction` is `"check-inf-per-iteration"` (the default)."""
    construction = getattr(profile, "effective_fa3_construction", None)
    return profile.effective_flash_attn_version() == 3 and construction is not None and construction() == "check-inf-per-iteration"


def fa3_masked_from(profile: TargetProfile, T: int, NH: int, KVH: int, D: int, seqlen_q: int, row: int) -> int:
    """`MASKED_FROM` of an `Attention_v4` row: the FA3 tile's `n_block_min_causal_local_mask` for query row `row` of its sequence (its
    index among the sequence's query rows in the launch; `seqlen_q` = the launch's max_seqlen_q, which picks the tile)."""
    g = max(1, int(NH) // max(1, int(KVH)))
    return attention_vocab.fa3_masked_from(T, fa3_kblock_n(D, seqlen_q, g), row, fa3_tile_m(D, seqlen_q, g), g)


def fa2_check_inf(profile: TargetProfile) -> bool:
    """True when the target builds FA2's attention rows with FA2's per-iteration `Check_inf` chain (`Attention_v5`): an effective FA2
    target whose family registers `fa2_construction = "check-inf-per-iteration"`.  The other FA2 families keep the chain their records
    were accepted under (every block guarded)."""
    return (profile.effective_flash_attn_version() == 2
            and TARGETS.get(profile.tensor_core_family, {}).get("fa2_construction") == "check-inf-per-iteration")


def fa2_masked_from(profile: TargetProfile, T: int, D: int, seqlen_q: int, row: int, own_rows: int) -> int:
    """`MASKED_FROM` of an `Attention_v5` row: the lowest key block FA2's kernel guards for query row `row` of its sequence (its index among
    the sequence's `own_rows` query rows in the launch; the sequence's key count is the last row's, `T - 1 - row + own_rows`).  The launch's
    max_seqlen_q (`seqlen_q`) decides causality: `varlen_fwd` runs a launch of one query row per sequence non-causal."""
    return attention_vocab.fa2_masked_from(int(T) - 1 - int(row) + int(own_rows), own_rows, row, b1.fa2_kblock_n(D), int(seqlen_q) > 1)


class LaunchContextConflict(ValueError):
    """The launch context of a request shape is not one value (requests of the same (LP, T) are co-scheduled with
    different batches) and the target's tile rule reads it: the component Program cannot be built for that shape as one Program."""


def parse_launch_context(spec: str | int | list | dict | None) -> dict[str, Any] | None:
    """The LAUNCH CONTEXT a request Program is built under -- a structural input of the construction, like `sampling`.

    FA3's tile (`fa3_kblock_n`) reads the varlen launch's `max_seqlen_q` = the most query rows any ONE sequence of the launch has; the
    request wrapper sees only its own rows (its prompt on step 0, one row per decode step), which IS the launch's value for a batch of one
    (B1: unchanged) and is NOT when the request is co-scheduled with a longer prompt (measured: an 8-token prompt in a B8 prefill
    launch with a 1024-token prompt runs the 192 x 128 tile, BN 128, while its standalone Program said 64 x 192, BN 192).  `spec`:
        None                 -> None (no declared context: every step uses its own rows -- the B1 semantics, digests unchanged)
        int N                -> {0: N}                    the prefill step's launch has a sequence of N query rows (co-arrival, no later arrivals)
        list [n0, n1, ...]   -> {s: n_s}                  per request step s: the launch's max_seqlen_q at that engine step (1 = decode-only step)
        dict {"s": n}        -> same, string or int keys
        dict {"batch": [[[rows, start], ...], ...]}
                             -> per request step s: every sequence the engine step schedules, its query rows and the position of its
                                first row (`batch_by_step`); max_seqlen_q follows from it.  Without batch invariance every
                                token-count-dependent kernel choice reads it (`launch_tokens`, `launch_keys`)
        dict {"batch": ..., "chunks": [n0, n1, ...]}
                             -> the same, for a request whose prefill ran in launches of n0, n1, ... rows in turn (`chunks`; the
                                chunked request wrapper, `vllm_meta.ChunkedGreedyRequest`): its steps are its chunks, then its decodes
        "conflict"           -> {"conflict": True}        requests of this shape have DIFFERENT contexts: refused where the tile rule reads it
        any other str        -> the int, list or dict it spells (a count, or JSON), read as above; a string that spells none is refused
    Returns {"max_seqlen_q_by_step": {int: int}, "conflict": bool, "declared": True} (+ "batch_by_step": {int: [(rows, start), ...]},
    + "chunks": [int, ...])."""
    if spec is None or spec == "":
        return None
    if isinstance(spec, str):
        s = spec.strip()
        if s.lower() == "conflict":
            return {"max_seqlen_q_by_step": {}, "conflict": True, "declared": True}
        try:
            spec = int(s) if s.lstrip("-").isdecimal() else json.loads(s)
        except ValueError as e:
            raise ValueError(f"launch context: {spec!r} is neither a count nor JSON ({e}); it is max_seqlen_q as a count (1024), a JSON "
                             'list of it per step ([1024, 1, 1]), a JSON object ({"0": 1024}, or {"batch": [[[rows, start], ...], ...]} '
                             'for the batch itself) or "conflict"') from e
    if isinstance(spec, bool):
        raise ValueError(f"launch context: {spec!r}")
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError(f"launch context: max_seqlen_q {spec} < 1")
        by = {0: int(spec)}
    elif isinstance(spec, list):
        by = {i: int(v) for i, v in enumerate(spec)}
    elif isinstance(spec, dict):
        if spec.get("conflict"):
            return {"max_seqlen_q_by_step": {}, "conflict": True, "declared": True}
        if "batch" in spec:
            return _launch_batch(spec["batch"], spec.get("chunks"))
        if "chunks" in spec:
            raise ValueError("launch context: prefill chunks without their launch batch (on a batch-invariant target a chunked prefill "
                             "is the request wrapper's Program)")
        src = spec.get("max_seqlen_q_by_step", spec)
        by = {int(k): int(v) for k, v in src.items()}
    else:
        raise ValueError(f"launch context: unsupported spec {type(spec).__name__}")
    if any(v < 1 for v in by.values()) or any(k < 0 for k in by):
        raise ValueError(f"launch context: steps and max_seqlen_q must be >= 0 / >= 1: {by}")
    return {"max_seqlen_q_by_step": by, "conflict": False, "declared": True}


def _launch_batch(steps, chunks=None) -> dict[str, Any]:
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"launch context: batch must be a non-empty list of steps, got {steps!r}")
    batch: dict[int, list[tuple[int, int]]] = {}
    for s, seqs in enumerate(steps):
        seqs = [(int(n), int(p)) for n, p in seqs]
        if not seqs or any(n < 1 or p < 0 for n, p in seqs):
            raise ValueError(f"launch context: step {s} schedules {seqs}: every step holds sequences of >= 1 rows at positions >= 0")
        batch[s] = seqs
    out = {"max_seqlen_q_by_step": {s: max(n for n, _ in seqs) for s, seqs in batch.items()}, "batch_by_step": batch, "conflict": False,
           "declared": True}
    if chunks:
        if not isinstance(chunks, list) or len(chunks) < 2 or len(chunks) > len(steps) or any(int(n) < 1 for n in chunks):
            raise ValueError(f"launch context: chunks must list a prefill's two or more launches of >= 1 rows, one a step of its batch, "
                             f"got {chunks!r} over {len(steps)} steps")
        out["chunks"] = [int(n) for n in chunks]
    return out


class LaunchContextInvalid(ValueError):
    """A DECLARED launch context that cannot be the context of this request: it does not name a
    step the request runs (a truncated declaration would silently fall back to own rows), or it names a
    max_seqlen_q below the request's own rows at that step (the launch contains the request; a smaller value is another shape's context).
    Refused on every target: it is a wrong structural input, not a tile question."""


def launch_seqlen_q(own_rows: int, step: int, launch: dict[str, Any] | None) -> tuple[int, str]:
    """The `seqlen_q` the attention tile rule must read for a request's step: the launch's max over all sequences,
    never less than this request's own rows (the launch contains the request).  Returns (seqlen_q, source):
    ("own rows" when no context is declared; "declared launch context" when one is).  A declared context that does not name the step,
    or names a value below the request's own rows, is refused (`LaunchContextInvalid`) -- never completed or corrected
    (row_pod's `launch_context` always declares every step of the shape, so both are CLI-only misdeclarations)."""
    own = int(own_rows)
    if not launch:
        return own, "own rows"
    if launch.get("conflict"):
        raise LaunchContextConflict("the launch context of this request shape is not one value ('conflict'): requests of the same (LP, T) are "
                                    "co-scheduled with different batches; build one Program per (shape, arrival) or declare the contexts")
    by = launch.get("max_seqlen_q_by_step")
    if not by:
        by = {}
    v = by.get(int(step))
    if v is None:
        raise LaunchContextInvalid(f"the declared launch context names steps {sorted(by)} but the request runs step {int(step)}: declare every "
                                   f"step of the shape (row_pod: verity_vllm.pipeline.launch_context) -- a step without a context would silently "
                                   f"take its own rows ({own}) for a launch that may hold a longer prefill")
    if int(v) < own:
        raise LaunchContextInvalid(f"the declared launch context says max_seqlen_q {int(v)} at step {int(step)} but this request alone has {own} "
                                   f"query rows there: the launch contains the request, so the declaration is another shape's context")
    return int(v), "declared launch context"


def launch_sequences(step: int, launch: dict[str, Any] | None) -> list[tuple[int, int]] | None:
    """The sequences the declared batch schedules at a request step, (rows, start) in its order, or None without a declared batch (a
    batch of one)."""
    if launch and launch.get("conflict"):
        raise LaunchContextConflict("the launch context of this request shape is not one value ('conflict'): requests of the same (LP, T) are "
                                    "co-scheduled with different batches; give each request its own shape")
    batch = (launch or {}).get("batch_by_step")
    if not batch:
        return None
    seqs = batch.get(int(step))
    if seqs is None:
        raise LaunchContextInvalid(f"the declared launch batch names steps 0..{max(batch)} but the request runs step {int(step)}")
    return seqs


def graph_tokens(n: int, capture_sizes: tuple[int, ...] = ()) -> int:
    """The token count a step of `n` tokens runs its captured kernels at under CUDA graphs captured at `capture_sizes`: the least
    capture size of at least n, or n past the largest (vLLM's dispatcher runs that step uncaptured); n without graphs."""
    fits = [s for s in capture_sizes if s >= n]
    return min(fits) if fits else int(n)


def graph_launch(n: int, uniform_decode: bool, capture_sizes: Sequence[int], max_num_seqs: int) -> tuple[str, int]:
    """vLLM d9105ea80's CUDA-graph dispatch of a step of `n` tokens under FULL_AND_PIECEWISE (`CudagraphDispatcher.dispatch`):
    (FULL | PIECEWISE | NONE, the tokens its forward runs at).  Past the largest capture size it runs uncaptured at n; otherwise at
    its `graph_tokens`, as a FULL graph where it is a uniform decode (one row a sequence) padded to at most `max_num_seqs` (the FULL
    decode keys are the capture sizes up to it), else as PIECEWISE graphs.  Both modes pad alike, so no launch's token count reads
    the mode; what does is the attention and DSA indexer, eager breaks on the real batch under PIECEWISE but captured at the padded
    batch under FULL (`gpu_model_runner`'s `pad_attn`), the padding rows without keys."""
    sizes = tuple(int(s) for s in capture_sizes)
    if not sizes or n > max(sizes):
        return "NONE", int(n)
    padded = graph_tokens(n, sizes)
    return ("FULL" if uniform_decode and padded <= max_num_seqs else "PIECEWISE"), padded


def launch_graph(own_rows: int, step: int, launch: dict[str, Any] | None, capture_sizes: Sequence[int], max_num_seqs: int) -> tuple[str, int]:
    """`graph_launch` of the step a request's `own_rows` run in at its request `step` (the declared batch's sequences, or the request
    alone without one): its mode and the tokens its forward runs at (`launch_tokens`)."""
    seqs = launch_sequences(step, launch)
    rows = [int(own_rows)] if seqs is None else [int(r) for r, _ in seqs]
    tokens = launch_tokens(own_rows, step, launch, capture_sizes=tuple(capture_sizes))
    mode, padded = graph_launch(sum(rows), all(r == 1 for r in rows), capture_sizes, max_num_seqs)
    assert padded == tokens, (padded, tokens)
    return mode, padded


def launch_tokens(own_rows: int, step: int, launch: dict[str, Any] | None, *, sampled: bool = False,
                  capture_sizes: tuple[int, ...] = ()) -> int:
    """The rows of the batched launch that a request's `own_rows` run in at its request `step`: the step's token count (every scheduled
    sequence's query rows), or, for the rows after the logits selection (`sampled`), its sequence count (one logits row per scheduled
    sequence: without chunked prefill every one samples).  Without a declared batch, `own_rows` (a batch of one).  A count below
    `own_rows` is refused: the launch contains the request.  Under breakable CUDA graphs captured at `capture_sizes` the forward's
    kernels run at the step's `graph_tokens`; the logits are computed outside the graphs, at the sequences."""
    own, seqs = int(own_rows), launch_sequences(step, launch)
    if seqs is None:
        return own if sampled else graph_tokens(own, capture_sizes)
    n = len(seqs) if sampled else sum(r for r, _ in seqs)
    if n < own:
        raise LaunchContextInvalid(f"the declared launch batch has {n} {'sequences' if sampled else 'rows'} at step {int(step)} but this request "
                                   f"alone has {own} there: the declaration is another request's context")
    return n if sampled else graph_tokens(n, capture_sizes)


def launch_keys(step: int, launch: dict[str, Any] | None) -> list[int] | None:
    """Every query row's key count in the declared batch's step (a row at position p sees p + 1 keys), or None without a declared batch."""
    seqs = launch_sequences(step, launch)
    return None if seqs is None else [p + i + 1 for n, p in seqs for i in range(n)]


def attention_geometry(profile: TargetProfile, D: int, seqlen_q: int, NH: int, KVH: int) -> dict[str, Any]:
    """`{"BN", "INV", "DOT", "fa_version"}` of the attention launch on the declared target for head dim D: the online-softmax block
    (keys per block), the epilogue reciprocal and the k16 step.  `seqlen_q` = the launch's query rows (per request; under varlen the
    batch max), consulted by FA3's tile rule only."""
    v = check_flash_attn_registered(profile)
    dot = tensor_core_dot(profile)
    if v == 2:
        return {"BN": b1.fa2_kblock_n(D), "INV": P.Fa2InvSum, "DOT": dot, "fa_version": 2}
    return {"BN": fa3_kblock_n(D, seqlen_q, max(1, int(NH) // max(1, int(KVH)))), "INV": Fa3InvSum, "DOT": dot, "fa_version": 3}


def uses_accepted_kinds(profile: TargetProfile) -> bool:
    """True when the target binds the accepted records' kinds (`Gemm_v1`, `Attention_v3`): its FlashAttention row's."""
    target_family(profile)
    row = _fa_row(profile)
    return row is not None and row.variants[0] == "b1.AttentionV3"


def gemm_spec(profile: TargetProfile, K: int, N: int) -> SpecializedDefinition:
    """The registered GEMM Definition of a bf16 `[*,K] x W[N,K]^T` batch-invariant launch on the declared target."""
    if uses_accepted_kinds(profile):
        return bind(dp.resolve(_row(profile, "linear", "bf16", "batch_invariant").variants[0]), K=int(K), N=int(N))
    return bind(dp.resolve(_row(profile, "linear", "bf16", "batch_invariant").variants[-1]), K=int(K), N=int(N), DOT=tensor_core_dot(profile))


def scaled_mm_fp8_spec(profile: TargetProfile, K: int, N: int, bias: bool) -> SpecializedDefinition:
    """The registered Definition of the per-tensor FP8 linear (`_C.cutlass_scaled_mm` over the quantised row) on the declared
    target: `ScaledMmFp8NoSwap_v1{K,N,BIAS,DOT}` where the GEMM target records the unswapped epilogue and its e4m3 step
    (`GemmTarget.fp8_scale_order == "no_swap"`, `fp8_dot`); refused by name elsewhere."""
    gt = gemm_target(profile)
    dot = FP8_DOTS.get(gt.fp8_dot) if gt.fp8_dot else None
    if gt.fp8_scale_order == "no_swap" and dot is not None:
        return bind(fp8.ScaledMmFp8NoSwap, K=int(K), N=int(N), BIAS=bool(bias), DOT=dot)
    raise UnregisteredTarget(f"per-tensor FP8 linear on {gt.key} ({profile.capability_str}): no registered binding")


def fp8_block_dot(profile: TargetProfile) -> PrimitiveDefinition | None:
    """The e4m3 k32 step the blockwise FP8 linear (`CutlassFp8BlockScaledMMKernel`) binds on the declared target, as the version 3
    Definitions' `DOT`; None where its row's Definition hard-codes the step (`ScaledMmFp8BlockSharedScale_v1`, Hopper's chain, which the
    recorded Programs bind).  Refused by name where the GEMM target records no blockwise step (`GemmTarget.fp8_block_dot`):
    `_C.cutlass_scaled_mm` reaches another blockwise kernel there under the same op and kernel class."""
    gt = gemm_target(profile)
    row = _row(profile, "linear", "fp8_block128", "fp8_block_gemm=cutlass", refuse=False)
    dot = FP8_DOTS.get(gt.fp8_block_dot) if row is not None and row.step and gt.fp8_block_dot else None
    if row is None or (row.step and dot is None):
        raise UnregisteredTarget(f"blockwise FP8 linear on {gt.key} ({profile.capability_str}): this target's _C.cutlass_scaled_mm "
                                 f"blockwise kernel has no registered Definition")
    return dot


def scaled_mm_fp8_block_spec(profile: TargetProfile, K: int, N: int, G: int, scale: str | None = None) -> SpecializedDefinition:
    """The registered Definition of the blockwise FP8 linear on one token row on the declared target, under the scale construction
    `scale` (default the target's `effective_fp8_scale_construction()`): `ScaledMmFp8BlockSharedScale_v1{K,N,G}` on hopper, its
    version 3 form `{K,N,G,DOT}` over the target's `fp8_block_dot` elsewhere; refused by name where there is none."""
    return fp8_vocab.block_gemm(K, N, G, scale or profile.effective_fp8_scale_construction(), fp8_block_dot(profile))


def _fp4_dot(profile):
    gt = gemm_target(profile)
    dot = FP4_DOTS.get(gt.fp4_dot) if gt.fp4_dot else None
    if dot is None:
        raise UnregisteredTarget(f"NVFP4 linear on {gt.key} ({profile.capability_str}): no registered binding")
    return dot


def nvfp4_quant_spec(profile: TargetProfile, K: int) -> SpecializedDefinition:
    """The registered Definition of the NVFP4 activation quantizer (`cvt_fp16_to_fp4`) on one row: `Nvfp4ActQuant_v1{K}` where the
    GEMM target records the NVFP4 linear (`GemmTarget.fp4_dot`); refused by name elsewhere and for K not a multiple of 16."""
    _fp4_dot(profile)
    if int(K) % nvfp4.BLOCK:
        raise UnregisteredTarget(f"NVFP4 linear: K={K} is not a multiple of {nvfp4.BLOCK}")
    return bind(nvfp4.Nvfp4ActQuant, K=int(K))


def nvfp4_gemm_spec(profile: TargetProfile, K: int, N: int) -> SpecializedDefinition:
    """The registered Definition of the NVFP4 GEMM (`cutlass_scaled_fp4_mm`) on one row: `ScaledMmNvfp4_v1{K,N,DOT}` with the
    target's block-scaled step; refused by name elsewhere and for K not a multiple of 64 (the step)."""
    dot = _fp4_dot(profile)
    if int(K) % nvfp4.STEP_K:
        raise UnregisteredTarget(f"NVFP4 linear: K={K} is not a multiple of {nvfp4.STEP_K}")
    return bind(nvfp4.ScaledMmNvfp4, K=int(K), N=int(N), DOT=dot)


def rmsnorm_spec(profile: TargetProfile, N: int, EPS: float, M: int = 1) -> SpecializedDefinition:
    """The registered Definition of `_C.rms_norm` on one row for a launch of ``M`` rows.

    Batch-invariant serving dispatches the Triton kernel.  Default serving dispatches
    vLLM's width-8 CUDA kernel, whose launch block is selected from the launch's row
    count and hidden size.
    """
    row = _row(profile, "rmsnorm", "bf16", "batch_invariant" if profile.batch_invariant else "default")
    launch = {"BLOCK": dp.resolve(row.rule)(int(M), int(N), fused=False)} if row.rule else {}
    return bind(dp.resolve(row.variants[0]), N=int(N), EPS=EPS, **launch)


def rmsnorm_value_spec(profile: TargetProfile, N: int) -> SpecializedDefinition:
    """The registered-epsilon twin of :func:`rmsnorm_spec`, available on the
    batch-invariant Triton path."""
    if not profile.batch_invariant:
        raise UnregisteredTarget("rms_norm without batch invariance has no registered-epsilon twin of RMSNormCudaVector8_v1")
    return bind(VI.RMSNormTritonV3, N=int(N))


def rmsnorm_fused_spec(profile: TargetProfile, N: int, EPS: float | None = None, eps_input: bool = False, M: int = 1) -> SpecializedDefinition:
    """The registered Definition of `_C.fused_add_rms_norm` on one row on the declared target: under `batch_invariant` the generic
    kernel (`RMSNormFusedCuda_v2{N,EPS}`; with `eps_input` its twin `RMSNormFusedCuda_v4{N}` that reads eps as an input); refused by
    name for a registered epsilon otherwise.  Default serving dispatches the width-8
    kernel at the launch block selected from ``M`` and ``N``."""
    row = _row(profile, "add_rmsnorm", "bf16", "batch_invariant" if profile.batch_invariant else "default")
    if eps_input:
        if len(row.variants) < 2:
            raise UnregisteredTarget("fused_add_rms_norm without batch invariance has no registered-epsilon twin of "
                                     "RMSNormFusedCudaVector8_v3")
        return bind(dp.resolve(row.variants[1]), N=N)
    launch = {"BLOCK": dp.resolve(row.rule)(int(M), int(N), fused=True)} if row.rule else {}
    return bind(dp.resolve(row.variants[0]), N=int(N) if row.rule else N, EPS=EPS, **launch)


_SCALE_INPUT = {"Attention_v3": VI.AttentionV10, "Attention_v2": VI.AttentionV12, "Attention_v4": VI.AttentionV13,
                "Attention_v5": F2.AttentionV11, "AttentionSoftcap_v1": VI.AttentionSoftcapV4, "AttentionSoftcap_v2": VI.AttentionSoftcapV5}


def attention_spec(profile: TargetProfile, T: int, NH: int, KVH: int, D: int, seqlen_q: int, row: int | None = None, own_rows: int | None = None,
                   cap: float | None = None, scale_input: bool = False) -> SpecializedDefinition:
    """The registered attention Definition of one query row with T visible keys on the declared target.  Under a per-iteration `Check_inf`
    construction the row's index among its sequence's query rows in the launch (`row`) selects its tile (FA3, `fa3_check_inf`); FA2
    (`fa2_check_inf`) also reads how many query rows the sequence has there (`own_rows`).  A logit soft cap `cap` selects the softcapped
    chain: `AttentionSoftcap_v1` on the accepted target, `AttentionSoftcap_v2` under FA2's per-iteration `Check_inf`, nothing elsewhere.
    `scale_input`: the constant chain's twin that reads its values as inputs (`_SCALE_INPUT`: the scale `scale_log2`; a softcapped
    chain's `softcap_mul` and `scale_log2`, with no `CAP`)."""
    if scale_input:
        spec = attention_spec(profile, T, NH, KVH, D, seqlen_q, row, own_rows, cap)
        return bind(_SCALE_INPUT[spec.base_id], **{k: v for k, v in spec.bindings.items() if k != "CAP"})
    if cap is not None:
        return softcapped(attention_spec(profile, T, NH, KVH, D, seqlen_q, row, own_rows), cap)
    g = attention_geometry(profile, D, seqlen_q, NH, KVH)
    if uses_accepted_kinds(profile):
        return bind(b1.AttentionV3, T=int(T), NH=int(NH), KVH=int(KVH), D=int(D), BN=g["BN"])
    if fa3_check_inf(profile):
        if row is None:
            raise UnregisteredTarget("fa3_construction check-inf-per-iteration: the row's index among its sequence's query rows is not known")
        return bind(F3.AttentionV4, T=int(T), NH=int(NH), KVH=int(KVH), D=int(D), BN=g["BN"], DOT=g["DOT"], INV=g["INV"],
                    MASKED_FROM=fa3_masked_from(profile, T, NH, KVH, D, seqlen_q, row))
    if fa2_check_inf(profile):
        if row is None or own_rows is None:
            raise UnregisteredTarget("fa2_construction check-inf-per-iteration: the row's index among its sequence's query rows, or their "
                                     "number, is not known")
        return bind(F2.AttentionV5, T=int(T), NH=int(NH), KVH=int(KVH), D=int(D), BN=g["BN"], DOT=g["DOT"], INV=g["INV"],
                    MASKED_FROM=fa2_masked_from(profile, T, D, seqlen_q, row, own_rows))
    return bind(b1.AttentionV2, T=int(T), NH=int(NH), KVH=int(KVH), D=int(D), BN=g["BN"], DOT=g["DOT"], INV=g["INV"])


def softcapped(spec: SpecializedDefinition, cap: float) -> SpecializedDefinition:
    """The softcapped chain of a plain attention row's Definition `spec`, with the same statics and `CAP = cap`: `AttentionSoftcap_v1`
    for `Attention_v3` (the accepted target), `AttentionSoftcap_v2` for `Attention_v5` (FA2's per-iteration `Check_inf`).  No other
    chain has a registered softcapped form (UnregisteredTarget)."""
    body = {"Attention_v3": DN.AttentionSoftcap, "Attention_v5": F2S.AttentionSoftcapV2}.get(spec.base_id)
    if body is None:
        raise UnregisteredTarget(f"{spec.base_id} has no registered softcapped chain: a softcapped row is registered on the accepted target "
                                 f"and under FA2's per-iteration Check_inf")
    return bind(body, **spec.bindings, CAP=float(cap))


def describe(profile: TargetProfile) -> dict[str, Any]:
    """The target's registered bindings as a record (applicability manifests, run headers, reports)."""
    fam = target_family(profile)
    t = TARGETS[fam]
    gt = gemm_target(profile)
    v = profile.effective_flash_attn_version()
    return {"tensor_core_family": fam, "dot": t["dot_id"], "instruction": t["instruction"], "pipeline": t["pipeline"],
            "flash_attn_version_effective": v, "flash_attn_registered": _fa_row(profile) is not None,
            "gemm_target": gt.key, "tuned_gemm_arch_family": gt.vllm_arch_family, "tuned_gemm_keys": sorted(f"{n},{k}" for n, k in gt.tuned_table),
            "gemm_kind": "Gemm_v1{K,N}" if uses_accepted_kinds(profile) else f"Gemm_v2{{K,N,DOT={t['dot_id']}}}",
            "attention_kind": "Attention_v3{T,NH,KVH,D,BN=fa2_kblock_n(D)}" if uses_accepted_kinds(profile)
            else f"Attention_v4{{T,NH,KVH,D,BN=fa3_kblock_n(D,seqlen_q,NH/KVH),DOT={t['dot_id']},INV=Fa3InvSum_v1,MASKED_FROM}}"
            if v == 3 and fa3_check_inf(profile)
            else f"Attention_v5{{T,NH,KVH,D,BN=fa2_kblock_n(D),DOT={t['dot_id']},INV=Fa2InvSum_v1,MASKED_FROM}}" if fa2_check_inf(profile)
            else f"Attention_v2{{T,NH,KVH,D,BN={'fa2_kblock_n(D)' if v == 2 else 'fa3_kblock_n(D,seqlen_q,NH/KVH)'},DOT={t['dot_id']},"
                 f"INV={'Fa2InvSum_v1' if v == 2 else 'Fa3InvSum_v1'}}}",
            "evidence": {"gemm": list(gt.evidence), **t["evidence"]}}


__all__ = ["TARGETS", "DOTS", "FP8_DOTS", "FP4_DOTS", "UnregisteredTarget", "target_family", "gemm_target", "served_row", "kernel_of", "recognized",
           "kernel_refusal", "router_gemm_tier", "tensor_core_dot",
           "moe_expert_dot", "moe_expert_gemm_spec", "moe_tuned_tile_refusal", "moe_expert_fp8_dot", "moe_expert_fp8_launch_dot",
           "moe_expert_fp8_gemm_spec", "gemm_bias_dot", "gemm_bias_spec",
           "check_flash_attn_registered", "fa3_kblock_n", "fa3_tile_m", "fa3_check_inf", "fa3_masked_from", "fa2_check_inf", "fa2_masked_from", "attention_geometry", "uses_accepted_kinds", "gemm_spec",
           "scaled_mm_fp8_spec", "fp8_block_dot", "scaled_mm_fp8_block_spec", "nvfp4_quant_spec", "nvfp4_gemm_spec", "rmsnorm_spec", "rmsnorm_value_spec", "rmsnorm_fused_spec", "attention_spec", "describe",
           "LaunchContextConflict", "LaunchContextInvalid", "parse_launch_context", "launch_seqlen_q", "launch_sequences", "launch_tokens", "launch_keys",
           "moe_fp8_swap_ab", "moe_fp8_tuned_tile_refusal", "graph_launch", "launch_graph", "softcapped"]
