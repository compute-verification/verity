"""Registered GEMM *target specializations* of vLLM's batch-invariant `matmul_kernel_persistent` (pinned vLLM d9105ea80).

One record per registered target arch family, read by every consumer through the `TargetProfile`
(`TargetProfile.gemm_target()`): Bet A's construction (`verity_vllm.program.frontend.rules.vllm_bindings.gemm_pins_for` — the launch a
GEMM node must show), the eager Match resolver (`verity_vllm.observe.fold.patterns.GemmLaunch` / `gen_llama_patterns.GemmLaunchTuned` —
the launch a captured GEMM must show), and the applicability manifest (`cb_a.derive_step.applicability_conditions` — the
target facts the artifact requires).  There is no second table anywhere: the profiles / rules hold no tiling literal of
their own any more.

What a record says
------------------
* `vllm_arch_family` — what vLLM's own `batch_invariant_configs._get_tuned_matmul_arch_family(cc)` answers for the
  target's capability.  With a family vLLM's `_get_matmul_config(M, N, K)` takes the M-bucket row of its tuned table for a
  tabled `(N, K)`; without one (Ampere: the function returns None) every shape launches the default tiling
  `128/128/64, 8 warps, 3 stages`.  The construction host reads the family back from vLLM under the target shim and refuses
  when it differs from the record (`export_compat.read_back_applied`); the capture host records it in the run header
  (`verity_vllm.engine.engine_profile.gpu_info`).
* `tuned_table` — the pinned copy of vLLM's tuned table for that family (identity = `table_sha256()`, an applicability
  condition), `{}` for a family without one.  `launch_config(M, N, K)` mirrors `_get_matmul_config` on that table.
* `dot` — the k16 tensor-core step the registered Definition binds: `Gemm_v1{K,N}` (`verity_vllm.definitions.registry.b1.GemmV2` with
  `DOT = AmpereBF16TcDot16`, `mma.sync.m16n8k16` bf16 -> f32) — per output coordinate one f32 accumulator advanced over the
  K/16 k16 steps in ascending k order from zero, RNE to bf16.  The tile constants and the pipeline depth decide which output
  coordinates a CTA owns and how the k tiles are staged, NOT the per-coordinate arithmetic — but that is a claim per
  target, established by `evidence`, never assumed from the kernel source being the same.
* `evidence` — the correspondence runs (`verity_vllm/program/gemm_target_correspondence.py`: the served
  launch on the model's GEMM shapes incl. M tails, bit-exact against `cpu_model.gemm_model` under the single ascending
  chain of the target's own instruction model) that admitted the record.

Registered: `ada` (cc 8.9, vLLM family "ada": the tuned sm_89 table — Tier A on the RTX 4090 / L40S captures),
`ampere` (cc 8.0, vLLM family None: default tiling for every shape — the correspondence run on the A100) and `hopper` (cc 9.0, vLLM
family "hopper": the tuned sm_90 table; on sm_90 Triton lowers `tl.dot` to `wgmma`, a DIFFERENT k16 step (`HopperBF16WgmmaDot16`),
so the Definition is `Gemm_v2{K,N,DOT}`) and `blackwell_consumer` (cc 12.0, the RTX PRO 6000: vLLM family None, so a
Triton launch takes the default tiling; vLLM's linear layers run that launch at every M (`linear_batch_invariant`), while other bf16
matmuls stay on cuBLASLt with split-K disabled; the k16 step is `mma.sync.m16n8k16`, whose sm_120 model is Hopper's, so the Definition is `Gemm_v2{K,N,DOT=HopperBF16WgmmaDot16_v1}`).
`blackwell` (cc 10.0, the B200) is registered for served Builds only (`batch_invariant_refusal`): its k16 steps, cuBLAS's
`tcgen05.mma kind::f16` and FA2's `mma.sync.m16n8k16`, are Hopper's, but vLLM's tuned "blackwell" table of the batch-invariant
kernel is not pinned, so `gemm_target_for` refuses it to every batch-invariant consumer and only `acquire.served_device` reads it.
`blackwell_ultra` (cc 10.3, the B300) is served-only too, and its `kernels` hold only the launches a B300 capture admitted.
Anything else (cc 10.x other than 10.0 and 10.3; cc 8.6/8.7 and 12.1 with no run yet) is
`UnregisteredGemmTarget`: construction refuses (`numerics_unregistered`), the resolver answers Unsupported, and the
applicability check fails — a launch that happens to show a registered tiling on an unregistered target is still refused.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from verity.circuits.codec import canonical_json

from verity_vllm.definitions.evidence import entry

#: vLLM's default tiling of `matmul_persistent` for bf16 (`batch_invariant.py::matmul_persistent`, `configs[torch.bfloat16]`).
DEFAULT_TILING: dict[str, int] = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3}
#: the constexprs a `Gemm_v1` launch fixes besides the tiling (no fused bias epilogue, 32-bit indexing).
FIXED_CONSTEXPRS: dict[str, Any] = {"GROUP_SIZE_M": 8, "A_LARGE": False, "B_LARGE": False, "C_LARGE": False, "HAS_BIAS": False}

#: `(BLOCK_SIZE_M, BLOCK_SIZE_N, num_warps, num_stages)` per M-bucket upper bound, ascending; M above the last bucket takes
#: the last (the table's own rule).  VERBATIM `_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["ada"]` of the pinned vLLM d9105ea80
#: (`batch_invariant_configs.py` sha256 72ea0d4df0ab5ae288abb7df5c203d2ad5f1709c7295d87ec72da775fddc1b7a), ALL FIVE keys.
#: The (2048, 2048) row is the one LLAMA32_1B exercises (M=32 -> the 32 bucket, M=1 -> the 1 bucket); the
#: other four are the Qwen3-class dense shapes (hidden 2048, vocab 151936), which vLLM launches TUNED on sm_89, so without
#: them a Program for such a model is refused at its first tabled launch (`constexpr BLOCK_SIZE_M=16 differs from the
#: profile pin 128`); the (2048, 6144) row has BLOCK_SIZE_K 128.  Read from vLLM on
#: an L40S; `tests/program/test_gemm_targets.py` checks the copy against vLLM's table wherever vLLM imports.
#: (`verity_vllm.observe.fold.profiles.gen_llama_patterns.ADA_TUNED_GEMM` re-exports it.)
#: APPLICABILITY IDENTITY: `REGISTERED["ada"].table_sha256()` is the `tuned_gemm_table_sha256` derive_step writes into
#: every L40S/4090 component's applicability, and GP-01 refuses a workload whose components disagree on it.  The one-key table of
#: r14-rc3 hashed to ADA_TABLE_SHA256_RC3 below (the value in every L40S artifact Built before the release that carries this file);
#: the five-key table hashes to a different value, so a pre-/post-change component pair is a NAMED Build refusal, never composed.
ADA_TABLE_SHA256_RC3 = "44775a8b9d5f734ec0c5527520e46fbf451ee634b7422a2b9e4781c0bd1ad323"
ADA_TUNED_GEMM: dict[tuple[int, int], dict[str, Any]] = {
    (2048, 2048): {"BLOCK_SIZE_K": 64, "m_buckets": ((1, (32, 128, 8, 5)), (4, (16, 256, 8, 3)), (8, (32, 128, 8, 3)), (16, (32, 128, 8, 3)),
                                                     (32, (16, 128, 8, 5)), (64, (16, 256, 4, 3)), (256, (64, 128, 8, 4)), (512, (64, 64, 4, 5)),
                                                     (1024, (64, 64, 4, 5)), (2048, (64, 64, 4, 5)))},
    (2048, 6144): {"BLOCK_SIZE_K": 128, "m_buckets": ((1, (16, 64, 4, 4)), (4, (16, 64, 8, 4)), (8, (16, 32, 8, 4)), (16, (16, 32, 8, 4)),
                                                      (32, (16, 64, 8, 3)), (64, (32, 64, 4, 4)), (256, (32, 64, 4, 4)), (512, (64, 64, 4, 3)),
                                                      (1024, (64, 64, 4, 3)), (2048, (64, 64, 4, 3)))},
    (4096, 2048): {"BLOCK_SIZE_K": 64, "m_buckets": ((1, (16, 256, 8, 3)), (4, (16, 64, 4, 3)), (8, (16, 128, 8, 2)), (16, (16, 32, 4, 5)),
                                                     (32, (16, 64, 4, 4)), (64, (64, 64, 8, 3)), (256, (64, 64, 4, 5)), (512, (64, 64, 4, 5)),
                                                     (1024, (128, 64, 4, 4)), (2048, (128, 64, 8, 4)))},
    (12288, 2048): {"BLOCK_SIZE_K": 64, "m_buckets": ((1, (16, 128, 8, 2)), (4, (16, 64, 8, 5)), (8, (16, 128, 8, 4)), (16, (16, 128, 4, 5)),
                                                      (32, (32, 128, 4, 5)), (64, (32, 256, 4, 3)), (256, (128, 128, 8, 3)), (512, (128, 64, 4, 4)),
                                                      (1024, (128, 128, 8, 3)), (2048, (128, 128, 4, 3)))},
    (151936, 2048): {"BLOCK_SIZE_K": 64, "m_buckets": ((1, (16, 32, 8, 5)), (4, (16, 32, 8, 5)), (8, (16, 32, 8, 5)), (16, (16, 32, 4, 4)),
                                                       (32, (16, 64, 4, 4)), (64, (32, 64, 4, 4)), (256, (128, 128, 4, 3)), (512, (128, 128, 4, 3)),
                                                       (1024, (128, 128, 4, 3)), (2048, (128, 128, 4, 3)))},
}

#: vLLM's sm_90 table, VERBATIM `_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["hopper"]` of the pinned vLLM (`batch_invariant_configs.py`
#: sha256 72ea0d4df0ab5ae288abb7df5c203d2ad5f1709c7295d87ec72da775fddc1b7a), all five keys (every row `BLOCK_SIZE_K` 128, M<=1..16 buckets
#: `BLOCK_SIZE_M` 16).  Llama-3.2-1B hits (2048, 2048) (o_proj) only; Qwen3-class shapes (K 2048; V 151936) hit the rest.
HOPPER_TUNED_GEMM: dict[tuple[int, int], dict[str, Any]] = {
    (12288, 2048): {"BLOCK_SIZE_K": 128, "m_buckets": ((1, (16, 256, 4, 3)), (4, (16, 256, 4, 4)), (8, (16, 64, 4, 4)), (16, (16, 64, 4, 4)),
                                                      (32, (32, 64, 8, 5)), (64, (64, 64, 4, 4)), (256, (64, 128, 4, 3)), (512, (128, 128, 8, 3)),
                                                      (1024, (128, 256, 8, 2)), (2048, (128, 256, 8, 2)))},
    (2048, 6144): {"BLOCK_SIZE_K": 128, "m_buckets": ((1, (16, 32, 4, 4)), (4, (16, 64, 4, 4)), (8, (16, 64, 4, 4)), (16, (16, 32, 4, 3)),
                                                     (32, (32, 32, 8, 3)), (64, (64, 32, 4, 5)), (256, (64, 128, 4, 3)), (512, (128, 128, 4, 3)),
                                                     (1024, (64, 64, 4, 5)), (2048, (64, 128, 4, 4)))},
    (4096, 2048): {"BLOCK_SIZE_K": 128, "m_buckets": ((1, (16, 64, 8, 5)), (4, (16, 64, 4, 5)), (8, (16, 128, 4, 3)), (16, (16, 64, 4, 5)),
                                                     (32, (16, 64, 4, 4)), (64, (64, 32, 4, 3)), (256, (64, 256, 4, 2)), (512, (64, 64, 4, 3)),
                                                     (1024, (64, 128, 4, 3)), (2048, (64, 64, 4, 4)))},
    (151936, 2048): {"BLOCK_SIZE_K": 128, "m_buckets": ((1, (16, 256, 4, 4)), (4, (16, 256, 4, 4)), (8, (16, 256, 4, 3)), (16, (16, 256, 4, 3)),
                                                       (32, (32, 256, 8, 3)), (64, (64, 128, 4, 3)), (256, (64, 128, 4, 3)), (512, (128, 128, 8, 3)),
                                                       (1024, (128, 256, 8, 2)), (2048, (128, 256, 8, 2)))},
    (2048, 2048): {"BLOCK_SIZE_K": 128, "m_buckets": ((1, (16, 64, 4, 5)), (4, (16, 128, 8, 3)), (8, (16, 32, 4, 3)), (16, (32, 64, 8, 5)),
                                                     (32, (16, 128, 4, 5)), (64, (32, 64, 4, 2)), (256, (128, 64, 4, 4)), (512, (64, 256, 4, 2)),
                                                     (1024, (64, 64, 4, 3)), (2048, (64, 128, 4, 3)))},
}


class UnregisteredGemmTarget(LookupError):
    """The target has no registered GEMM specialization: fail closed (message starts with `numerics_unregistered:`)."""


@dataclass(frozen=True)
class GemmTarget:
    key: str
    compute_capabilities: tuple[tuple[int, int], ...]
    vllm_arch_family: str | None
    dot: str
    tuned_table: Mapping[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    evidence: tuple[str, ...] = ()
    kind: str = "Gemm_v1{K,N}"
    #: the per-tensor FP8 linear (`_C.cutlass_scaled_mm`), as measured (`evidence`): `fp8_dot` names its e4m3 k32 step (`targets.FP8_DOTS`)
    #: and `fp8_scale_order` its epilogue, "no_swap" = bf16(s_x * (s_w * acc)) with ScaleA = s_x.  None = not a target fact: cc 9.0's
    #: batch-invariant dispatch swaps (ScaleA = s_w) for the B1 shapes, and its FP8 program binds ScaledMmFp8_v1 in its own composites.
    fp8_dot: str | None = None
    fp8_scale_order: str | None = None
    #: the blockwise FP8 linear (`CutlassFp8BlockScaledMMKernel`: `_C.cutlass_scaled_mm` over [.., K/G] x [K/G, cdiv(N, G)] scales), as
    #: measured: its e4m3 k32 step (`targets.FP8_DOTS`; `targets.scaled_mm_fp8_block_spec` binds the GEMM over it).  hopper's is the step
    #: `ScaledMmFp8Block_v1` and its shared-scale form hard-code, pinned on the H100 (their conformance, `registry.fp8`); blackwell_consumer's
    #: is measured by property blackwell_fp8_capture (`evidence`); None = that kernel has no registered Definition on this target, and the
    #: blockwise FP8 linear is refused by name.
    fp8_block_dot: str | None = None
    #: the block-FP8 fused-MoE experts (`TritonExperts`: `fused_moe_kernel` with `use_fp8_w8a8` over [M, K/G] x [E, cdiv(N, G), K/G]
    #: scales), as measured: the e4m3 k32 step of its `tl.dot` (`targets.FP8_DOTS`; `targets.moe_expert_fp8_gemm_spec` binds each
    #: (token, slot) pair over it); blackwell_consumer's is measured by property blackwell_fp8_capture (`evidence`); hopper's is the
    #: wgmma k32 step its blockwise FP8 linear runs (`fp8_block_dot`), the step the `MoeExpertFp8BlockCoordinate(W)_v1` forms hard-code, whose
    #: composition in `fused_moe_kernel` property glm53_block_fp8_capture checks on the H200.  None = that kernel has no registered
    #: Definition on this target, and the block-FP8 experts are refused by name.
    fp8_moe_dot: str | None = None
    #: the NVFP4 (W4A4) linear (`CutlassNvFp4LinearKernel`: `cvt_fp16_to_fp4` then the block-scaled GEMM), as measured (`evidence`):
    #: its k64 block-scaled step (`targets.FP4_DOTS`); None = not recorded on this target.
    fp4_dot: str | None = None
    #: why the record vouches for no batch-invariant launch (vLLM's `matmul_kernel_persistent` at the family's tuned table, the bf16
    #: matmuls cuBLASLt runs under VLLM_BATCH_INVARIANT=1), when it vouches for none: `gemm_target_for` refuses the target to every
    #: batch-invariant consumer, and only a served Build (`acquire.served_device`: cuBLAS at vLLM's defaults) reads its `dot`.
    batch_invariant_refusal: str | None = None
    #: the launches besides the batch-invariant GEMM whose Definitions are registered on this target, each by the kernel vLLM runs
    #: for it there (`targets.kernel_of`, which resolves a name to its rule and refuses a launch not listed by name).  The launches:
    #: ``bf16_linear`` and ``bf16_f32out`` (a served bf16 linear and an f32-output ``torch.mm``, on the device pin's cuBLAS routes),
    #: ``router_gemm`` (`GateLinear`'s tiers), ``fp8_block_linear`` (the dynamic block-FP8 linear), ``sparse_mla`` and
    #: ``sparse_mla_fp8`` (the DSA decode over a bf16 and an fp8 cache: ``fp8_ds_mla`` on cc 9.0, vLLM's standard fp8 on cc 10.x),
    #: ``dense_mha_prefill`` and ``masked_mha_prefill`` (the DSA prefill by dense MHA, and past TOPK keys by masked MHA:
    #: `vllm_dsa_dense.prefill_route`),
    #: ``bf16_moe_tuned_tile`` and ``fp8_moe_tuned_tile`` (the fused-MoE experts at vLLM's tuned tiles, or its default tiles where the
    #: device has no table), ``dsa_mqa_logits`` (DeepGEMM's fp8 MQA logits of the DSA indexer).
    kernels: Mapping[str, str] = field(default_factory=dict)
    #: the tensor-core step family (`TargetProfile.tensor_core_family`, the key of `targets.TARGETS`); None = the target's attention,
    #: bias and expert chains are registered on no family
    family: str | None = None
    #: the FlashAttention version vLLM's selector takes on this target when none is declared (`effective_flash_attn_version`)
    flash_attn_default: int = 2
    #: the layout the ``fp8_block_linear`` kernel stores block-FP8 weight scales in (`model.FP8_WEIGHT_SCALE_LAYOUTS`)
    fp8_weight_scales: str = "f32_blocks"

    def launch_config(self, M: int, N: int, K: int) -> tuple[dict[str, Any], int, int, str]:
        """vLLM `_get_matmul_config(M, N, K, bf16, default)` on this target: `(constexprs, num_warps, num_stages, source)`;
        `source` names the table row + bucket or `default`."""
        row = self.tuned_table.get((N, K))
        if row is None:
            t = DEFAULT_TILING
            consts = {"BLOCK_SIZE_M": t["BLOCK_SIZE_M"], "BLOCK_SIZE_N": t["BLOCK_SIZE_N"], "BLOCK_SIZE_K": t["BLOCK_SIZE_K"], **FIXED_CONSTEXPRS}
            return consts, t["num_warps"], t["num_stages"], f"default[{self.key}]"
        bm, bn, warps, stages = row["m_buckets"][-1][1]
        bucket = row["m_buckets"][-1][0]
        for max_m, cfg in row["m_buckets"]:
            if max_m >= M:
                bm, bn, warps, stages = cfg
                bucket = max_m
                break
        consts = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": row["BLOCK_SIZE_K"], **FIXED_CONSTEXPRS}
        return consts, warps, stages, f"tuned_{self.key}[(N={N},K={K})] bucket M<={bucket}"

    def table_sha256(self) -> str | None:
        """Identity of the pinned tuned table this target consults (an applicability condition); None for a table-less target."""
        if not self.tuned_table:
            return None
        return hashlib.sha256(canonical_json({f"{k[0]},{k[1]}": v for k, v in self.tuned_table.items()})).hexdigest()

    def describe(self) -> dict:
        return {"key": self.key, "compute_capabilities": [list(c) for c in self.compute_capabilities], "vllm_arch_family": self.vllm_arch_family,
                "kind": self.kind, "dot": self.dot, "tuned_table_keys": [f"N={n},K={k}" for (n, k) in self.tuned_table],
                "tuned_table_sha256": self.table_sha256(), "evidence": list(self.evidence)}


REGISTERED: dict[str, GemmTarget] = {
    "ada": GemmTarget(
        key="ada", family="ampere", compute_capabilities=((8, 9),), vllm_arch_family="ada", dot="AmpereBF16TcDot16", tuned_table=ADA_TUNED_GEMM,
        evidence=(("Tier A: LLAMA32_1B / SMOLLM2 / QWEN05 eager captures on the RTX 4090 and L40S (sm_89), every GEMM launch "
                  "(default tiling and the (2048,2048) table buckets M<=1 / M<=32) bit-exact against Gemm_v1{K,N} — tests/engine/test_gen_llama.py, "
                  "mma.AMPERE_BF16 (Ada's bf16 mma.sync is parameter-identical to Ampere's, verity.circuits.silicon.models.ADA_BF16_M16N8K16)"),
                  ("Measured by verity_vllm/program/gemm_target_correspondence.py --model ada-tuned-table on an L40S (cc 8.9, 142 SMs, "
                  "vLLM d9105ea80 family 'ada'): ALL five tuned (N,K) rows x M in {1,2,4,5,8,9,16,17,32,33,64,65,256,257,512,513,1024,1033,2048,2049} "
                  "(+ stress families at M 1/17/257 on (2048,6144)/(4096,2048)) = 124 cases, 30 distinct launch configs (every tabled bm 16/32/64/128 "
                  "bucket incl. (151936,2048) M<=4 bm16 and the block_k-128 row (2048,6144)), 152,105,216 coordinates bit-exact against Gemm_v1{K,N}, "
                  "GPU re-run deterministic"),)),
    "ampere": GemmTarget(
        key="ampere", family="ampere", compute_capabilities=((8, 0),), vllm_arch_family=None, dot="AmpereBF16TcDot16", tuned_table={},
        evidence=(("Measured by verity_vllm/program/gemm_target_correspondence.py on an A100-SXM4-80GB (cc 8.0, 108 SMs): "
                  "all 5 Llama-3.2-1B GEMM shapes x M in {1,2,7,13,32,128,129,515,1024} (+ stress families at M 1/7/129) launched with the default "
                  "128/128/64 8w/3s tiling (vLLM family None), Triton PTX sm_80 mma.sync.m16n8k16 bf16 only, bit-exact against the single ascending "
                  "k16 chain of mma.AMPERE_BF16"),)),
    # sm_90: Triton lowers `tl.dot` to `wgmma.mma_async` — a different k16 step (`HopperBF16WgmmaDot16`: one group of 16 products,
    # 26-bit adder, floor -133; the wgmma re-measurement = Hawkeye's H100 `mma.sync.m16n8k16` model), so the Definition is the
    # statics-lifted `Gemm_v2{K,N,DOT}` (`verity_vllm.program.frontend.targets.gemm_spec`), not `Gemm_v1`.  vLLM family "hopper": the tuned table above.
    "hopper": GemmTarget(
        key="hopper", family="hopper", flash_attn_default=3, compute_capabilities=((9, 0),), vllm_arch_family="hopper", dot="HopperBF16WgmmaDot16", tuned_table=HOPPER_TUNED_GEMM,
        kind="Gemm_v2{K,N,DOT=HopperBF16WgmmaDot16_v1}", fp8_block_dot="HopperE4m3QgmmaDot32", fp8_moe_dot="HopperE4m3QgmmaDot32",
        kernels={"bf16_linear": "cublas", "bf16_f32out": "cublas", "router_gemm": "cutedsl_ll_bf16",
                 "fp8_block_linear": "flashinfer_deepgemm", "sparse_mla": "fa3", "sparse_mla_fp8": "flashmla", "dense_mha_prefill": "fa3",
                 "bf16_moe_tuned_tile": "target_dot", "fp8_moe_tuned_tile": "triton_mma_rule", "dsa_mqa_logits": "deepgemm_hopper"},
        evidence=(("Qwen2.5-1.5B on an H100: GemmHopper = Gemm with DOT=HopperBF16WgmmaDot16 exact on every GEMM leaf; "
                  "verity_vllm/program/gemm_target_correspondence.py on an H100 (cc 9.0, 132 SMs, family 'hopper': the "
                  "(2048,2048) tuned rows BLOCK_SIZE_M 16 / BLOCK_SIZE_K 128 at M<=16 and the default tiling elsewhere, Triton PTX sm_90 wgmma); "
                  "the workload llama32-1b__bf16__h100__…__bi-eager-fa2's Match replay (o_proj M=1 tuned row + "
                  "the default-tiled GEMMs bit-exact against Gemm_v2{K,N,DOT=Hopper})"),)),
    # The pinned vLLM installs the aten override on cc 8.x only, but its linear layers call `linear_batch_invariant` (the Triton
    # `matmul_kernel_persistent`, then `output + bias` in bf16) on every CUDA target; the other bf16 matmuls stay on cuBLASLt with
    # split-K disabled (VLLM_BATCH_INVARIANT=1).  Both equal the ascending chain of the target's k16 step without a bias.  sm_120
    # has no wgmma: that step is `mma.sync.m16n8k16`, whose pinned model on sm_120 (core `verity.circuits.silicon.instructions`, measured on an RTX
    # 5090) is HOPPER_BF16_M16N8K16, not the Ampere/Ada pipeline.  `HopperBF16WgmmaDot16_v1` evaluates HOPPER_BF16_WGMMA_K16, the same
    # parameters.  vLLM family None: a Triton launch would take the default tiling for every shape.
    "blackwell_consumer": GemmTarget(
        key="blackwell_consumer", family="blackwell_consumer", compute_capabilities=((12, 0),), vllm_arch_family=None, dot="HopperBF16WgmmaDot16", tuned_table={},
        kind="Gemm_v2{K,N,DOT=HopperBF16WgmmaDot16_v1}", fp8_dot="BlackwellE4m3QmmaDot32", fp8_scale_order="no_swap",
        fp8_block_dot="BlackwellE4m3QmmaDot32", fp8_moe_dot="BlackwellE4m3QmmaDot32", fp4_dot="BlackwellNvf4OmmaDot64",
        evidence=(("core verity.circuits.silicon.instructions: the cc 12.0 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 entry is pinned to "
                  "HOPPER_BF16_M16N8K16 (one group of 16, width 26, floor -133; dossier art:b87e5a5b4dfaa5e4cfc501fa834df2c968e5ce3d53839660e37a42a2525218d2: "
                  "204,800/204,800 elements, the Ampere/Ada pipeline fails 48,569 of them)"),
                  ("Measured by verity_vllm/program/gemm_target_correspondence.py on an RTX PRO 6000 (188 SMs, driver "
                  "595.91.07, torch 2.13.0+cu129, vLLM d9105ea80 under VLLM_BATCH_INVARIANT=1: cuBLASLt with split-K disabled): "
                  "every linear (K, N) of the 14 bf16 HF configs of engine/profiles/hf_configs at TP1 and TP2 x M in "
                  "{1..8,12,13,16,17,31,32,33,64,65,127,128,129,255,256,257,512,515,1024,1033,2048,2049,4096,8192} (+ four stress families at M "
                  "1/7/129/1033): 4,794 cases over about 30 cuBLASLt kernels (CUTLASS s16816 and wmma s161616 tilings, chosen by M). Every linear "
                  "without a bias is bit-exact against the ascending HopperBF16WgmmaDot16_v1 chain (181M sampled coordinates, both tile tails kept; "
                  "the step cross-checked against the registered primitive on 1.2M), and every GPU rerun is bit-identical. A linear with a bias is "
                  "bit-exact at M >= 2 with the bias added in FP32 before the rounding (cuBLASLt's epilogue, not GemmBias_v1's bf16 add after it); "
                  "at M = 1 cuBLAS runs a gemv kernel that is not this chain (20 of 24 cases off in 1 to 3 of 1,024 coordinates)"),
                  ("the per-tensor FP8 linear: vLLM's cc 12.0 CUTLASS FP8 dispatch (d9105ea80) has no swap_ab, so ScaleA = the activation "
                  "scale: bf16(s_x * (s_w * acc)) over the ascending BlackwellE4m3QmmaDot32_v1 chain, 15,728,640 coordinates exact on an "
                  "RTX PRO 6000 without a bias; with a bias bf16(fma(s_x, s_w * acc, b)) (ScaledEpilogueBias), "
                  "786,432 coordinates exact; "
                  "the swapped order misses 89 of its 125 discriminating coordinates; the step is pinned (trust dossier "
                  "art:b3074aba4c9ddeef7f87454bfc23e73a5a3c5f73f1676260545115fe8589cc89)"),
                  ("the NVFP4 linear: both checkpoint formats run CutlassNvFp4LinearKernel, whose only MMA is OMMA.SF.16864.F32.E2M1.E2M1."
                  "UE4M3.4X, the pinned block-scaled step (art:3bc1b2c4)"),
                  ("the blockwise FP8 linear: property blackwell_fp8_capture on "
                  "an RTX PRO 6000 (cc 12.0, 188 SMs, driver 580.173.02), run r20261003-220018-3f6a, record 0d346c79c642a0a1: its cutlass/* cases, CutlassFp8BlockScaledMMKernel's _C.cutlass_scaled_mm at G 128 on one TP8 rank of the "
                  "235B-A22B FP8 checkpoint, qkv_proj (K 4096, N 1280) and o_proj (K 1024, N 4096) x M in {1, 2, 64, 65, 256, 257, 300} (cc 12.0's "
                  "swap-AB, pingpong and cooperative dispatch, three kernels): 5,080,320 words, every one equal to K/128 tiles of 4 chained "
                  "BlackwellE4m3QmmaDot32_v1 steps from +0, acc = fma(d, s_x * s_w, acc), RN to bf16 (ScaledMmFp8Block_v3{DOT="
                  "BlackwellE4m3QmmaDot32_v1}); Hopper's step misses 30,354 words, the Triton scale orders 13,159 and 13,278, an unfused mul + "
                  "add 13,222; the activation quant it reads, quant/K4096/G128 and quant/K1024/G128, exact against Fp8GroupQuant_v1"),
                  ("the block-FP8 fused-MoE experts: property blackwell_fp8_capture's run r20261003-220018-3f6a (record 0d346c79c642a0a1), "
                  "its moe/* cases, fused_experts (E 128, top 8, hidden 4096, I 192) under TritonExperts at block [64, 64], every "
                  "fused_moe_kernel launch at 64x64x32 without swap-AB: moe/decode, moe/small, "
                  "moe/block and moe/prefill (1, 8, 64 and 256 tokens) 35,840 + 286,720 + 2,293,760 + 9,175,040 = 11,791,360 words of w13 "
                  "and w2, every one equal to K/32 tiles of one BlackwellE4m3QmmaDot32_v1 step from +0, acc = fma(d * s_x, s_w, acc), the routed "
                  "weight's mul on w2, RN to bf16 (MoeExpertFp8BlockGemm(W)_v3{G=64,KB=32,SWAP=False,DOT=BlackwellE4m3QmmaDot32_v1}); Hopper's "
                  "step misses 3,942 words, the swapped scale order 577, CUTLASS's 568, an unfused mul + add 575; the expert inputs' quant, "
                  "quant/K4096/G64 and quant/K192/G64 (300 rows each), exact against Fp8GroupQuant_v1{G=64}; the run's 21,952,000 words, "
                  "0 mismatched"))),
    # cc 10.0 (the B200): served Builds only.  cuBLAS's bf16 kernels there issue `tcgen05.mma.cta_group::1.kind::f16` (UTCHMMA), a k16
    # step into a TMEM accumulator, and FA2 (the driver's JIT of vllm-flash-attn's compute_80 PTX) issues `mma.sync.m16n8k16`.  vLLM's
    # family "blackwell" launches the batch-invariant Triton GEMM at a tuned table nothing here pins, so every batch-invariant
    # consumer is refused (`batch_invariant_refusal`).
    "blackwell": GemmTarget(
        key="blackwell", compute_capabilities=((10, 0),), vllm_arch_family="blackwell", dot="HopperBF16WgmmaDot16", tuned_table={},
        kind="Gemm_v2{K,N,DOT=HopperBF16WgmmaDot16_v1}",
        batch_invariant_refusal="vLLM's tuned 'blackwell' table of matmul_kernel_persistent is not pinned and no batch-invariant launch "
                                "on cc 10.0 has a correspondence run",
        evidence=(("core verity.circuits.silicon.instructions: the cc 10.0 tcgen05.mma kind::f16 entry (SASS 1x UTCHMMA) is pinned to "
                  "HOPPER_BF16_WGMMA_K16's total step (tc_probe: 42,418,176 swept + 5,688,320 chained elements and, "
                  "with enable_input_d = 0, 17,842,176 + 3,703,808, every word; dossier "
                  "art:8a14058ec2dc4f080af1523d55326e11484123feaf0726200473644de51f4765), and the cc 10.0 mma.sync.m16n8k16 entry "
                  "(HMMA.16816.F32.BF16) to HOPPER_BF16_M16N8K16 (tc_probe: 25,833,472 asserted elements, its "
                  "specials the total step's; dossier art:9f8188ab6585d976056623b31baa21dcfdbb3a9c7842aa28a5cd341bc0ba0626)"),
                  ("the compiled served Builds at vLLM's defaults with FLASH_ATTN FA2 on cc 10.0 (148 SMs): the 1B "
                  "dense workload, served Match PASS (all 702 Gemm_v2, 208 CublasSplitKGemm_v1 and 224 attention launches of 14 steps exact) "
                  "and Commit PASS (2562/2562 values exact in both pairs); the 8B q/k-norm workload, Match PASS (764 "
                  "Gemm_v2, 1266 CublasSplitKGemm_v1, 504 attention) and Commit PASS (5642/5642 in both pairs)"))),
    # cc 10.3 (the B300): served Builds only, a record of its own.  A launch is in `kernels` only where a B300 capture of GLM-5.3's
    # served kernel admitted its Definition; every other launch is refused by name (`targets.kernel_of`).
    "blackwell_ultra": GemmTarget(
        key="blackwell_ultra", family="blackwell_ultra", fp8_weight_scales="ue8m0_rows", compute_capabilities=((10, 3),),
        vllm_arch_family="blackwell", dot="HopperBF16WgmmaDot16", tuned_table={},
        kind="Gemm_v2{K,N,DOT=HopperBF16WgmmaDot16_v1}",
        batch_invariant_refusal="vLLM has no sparse-MLA backend under batch invariance on cc 10.3 (FLASHINFER_MLA_SPARSE and "
                                "FLASHMLA_SPARSE refuse it), and no batch-invariant launch on cc 10.3 has a correspondence run",
        kernels={"sparse_mla": "trtllm_gen", "sparse_mla_fp8": "trtllm_gen", "dense_mha_prefill": "trtllm_ragged",
                 "masked_mha_prefill": "fa4_masked", "fp8_block_linear": "deepgemm_mxf8", "fp8_moe_tuned_tile": "triton_tcgen05_rule",
                 "dsa_mqa_logits": "deepgemm_blackwell", "bf16_linear": "cublas", "bf16_f32out": "cublas", "fp8_moe_experts": "trtllm_moe",
                 "router_gemm": "cutedsl_ll_bf16_cc10x"},
        evidence=((f"glm53_b300_sparse_mla_capture ({entry('glm53_dsa_capture', (10, 3))['run_record']}): the TRT-LLM-gen "
                   "sparse MLA decode's bf16 tcgen05 kind::f16 steps equal HopperBF16WgmmaDot16_v1 in SparseMlaTrtllm_v1 (`sparse_mla`)"),
                  (f"glm53_block_fp8_capture/v4 on the B300 ({entry('glm53_block_fp8_capture', (10, 3), 'v4')['run_record']}): DeepGEMM's cc 10.x fp8 linear equals "
                   "DeepGemmFp8LinearMxf8_v1 at M 1 to 1024 (`fp8_block_linear`), and TritonExperts' fused_moe_kernel at vLLM's default "
                   "tiles equals MoeExpertFp8Gemm(W)_v1 with the step `fp8_moe.tcgen05_dot` picks (`fp8_moe_tuned_tile`)"),
                  (f"glm53_b300_mqa_logits_capture ({entry('glm53_dsa_capture', (10, 3), 'mqa_logits')['run_record']}): DeepGEMM's cc 10.x fp8 "
                   "MQA logits equal DsaMqaLogitsBlackwell_v1 (`dsa_mqa_logits`)"),
                  (f"glm53_b300_fp8_decode_capture ({entry('glm53_fp8_decode_dump', (10, 3))['run_record']}): the TRT-LLM-gen sparse "
                   "MLA decode on vLLM's standard fp8 KV cache equals SparseMlaE4m3Trtllm_v1 at SCALE = bmm1 and OSCALE = bmm2 "
                   "(`sparse_mla_fp8`)"),
                  (f"glm53_b300_prefill_capture ({entry('glm53_b300_prefill_capture', (10, 3))['run_record']}): the prefill of at most TOPK "
                   "keys, TRT-LLM-gen's ragged MHA, equals RaggedMhaTrtllm_v1 and RaggedMhaContextTrtllm_v1 "
                   "(`dense_mha_prefill`), and past TOPK FA4's masked MHA equals MaskedMhaFa4_v1 and MaskedMhaContextFa4_v1 "
                   "(`masked_mha_prefill`)"),
                  (f"glm53_bf16_gemm_capture on the B300 ({entry('glm53_bf16_gemm_capture', (10, 3))['run_record']}, "
                   f"{entry('glm53_bf16_gemm_capture', (10, 3), 'f32')['run_record']}, {entry('glm53_bf16_gemm_capture', (10, 3), 'm256')['run_record']}, "
                   f"{entry('glm53_bf16_gemm_capture', (10, 3), 'f32_m256')['run_record']}, {entry('glm53_bf16_gemm_capture', (10, 3), 'm176_m512')['run_record']}, "
                   f"{entry('glm53_bf16_gemm_capture', (10, 3), 'm88')['run_record']}): cuBLAS's bf16-output and f32-output "
                   "routes on the B300 at GLM-5.3's linear and router shapes, each the one candidate whose twin computes every word of the "
                   "route probe (`acquire.served.probe_routes`), pinned in device_pins/NVIDIA_B300_SXM6_AC.json (`bf16_linear`, "
                   "`bf16_f32out`); a shape the pin lacks is refused"),
                  (f"glm53_trtllm_moe_capture ({entry('glm53_trtllm_moe_capture', (10, 3))['run_record']}): FlashInfer's TRT-LLM fused FP8 "
                   "block-scale MoE on the B300 equals the trtllm_moe Definitions (MoeRouterSigmoidBiasTrtllm_v1, MoeExpertFp8BlockGemmQuantTrtllm_v1, "
                   "SiluMulFp8BlockQuantTrtllm_v1, MoeExpertFp8BlockGemmTrtllm_v1, MoeSumCoordinateWTrtllm_v1), which MoeFfnTrtllm_v1 composes "
                   "(`fp8_moe_experts`)"),
                  (f"glm53_bf16_gemm_capture's router on the B300 ({entry('glm53_bf16_gemm_capture', (10, 3), 'router')['run_record']}): GLM-5.3's gate on the B300 at "
                   "M 1 to 16 runs the cuteDSL ll_bf16 kernel vLLM's cc 10.x table names (`router_gemm_tier`), read off that table "
                   f"and its dispatch at every M 1 to 16 ({entry('glm53_bf16_gemm_capture', (10, 3), 'router_dispatch')['run_record']}), and every word equals LlBf16DotprodGemm_v1 at FMA 1 "
                   "or LlBf16SplitKGemm_v1 (`router_gemm`); past 16 rows the gate is the pin's f32-output cuBLAS route"))),
}


def vllm_tuned_gemm_arch_family(compute_capability: tuple[int, int]) -> str | None:
    """vLLM's `_get_tuned_matmul_arch_family` for a capability: the pinned vLLM's own function when it is importable (construction and
    capture hosts), else its rule at the pinned revision d9105ea80 verbatim (`major 10 -> blackwell; 9 -> hopper; (8, 9) -> ada; else None`)
    for torch-free hosts (the fold).  `tests/program/test_gemm_targets.py` checks the two agree wherever vLLM is importable."""
    major, minor = int(compute_capability[0]), int(compute_capability[1])
    try:
        from vllm.model_executor.determinism.batch_invariant_configs import (
            _get_tuned_matmul_arch_family,
        )
        from vllm.platforms.interface import DeviceCapability
        return _get_tuned_matmul_arch_family(DeviceCapability(major, minor))
    except Exception:  # noqa: BLE001  (vLLM absent or another revision's module layout: the pinned rule)
        pass
    if major == 10:
        return "blackwell"
    if major == 9:
        return "hopper"
    if major == 8 and minor == 9:
        return "ada"
    return None


def registered_target(compute_capability) -> GemmTarget | None:
    """The record whose `compute_capabilities` hold the capability, None where none does; no arch-family or batch-invariance check."""
    cc = (int(compute_capability[0]), int(compute_capability[1]))
    return next((t for t in REGISTERED.values() if cc in t.compute_capabilities), None)


def gemm_target_for(compute_capability, arch_family: Any = ..., *, batch_invariant: bool = True) -> GemmTarget:
    """The registered specialization for a target capability (and, when given, the arch family the host actually reported — it
    must be the record's; a differing host answer is a refusal, not a re-selection).  `batch_invariant=False` is a served Build's
    question (its cuBLAS GEMMs' k16 step), which a record with a `batch_invariant_refusal` answers.  Raises `UnregisteredGemmTarget`."""
    cc = (int(compute_capability[0]), int(compute_capability[1]))
    fam = vllm_tuned_gemm_arch_family(cc) if arch_family is ... else arch_family
    for t in REGISTERED.values():
        if cc in t.compute_capabilities:
            if fam != t.vllm_arch_family:
                raise UnregisteredGemmTarget(f"numerics_unregistered: GEMM target cc {cc[0]}.{cc[1]} reports tuned_gemm_arch_family={fam!r}, the registered "
                                             f"'{t.key}' specialization requires {t.vllm_arch_family!r} (vLLM's table selection changed: not this Definition)")
            if batch_invariant and t.batch_invariant_refusal:
                raise UnregisteredGemmTarget(f"numerics_unregistered: no registered GEMM specialization for target cc {cc[0]}.{cc[1]} "
                                             f"(tuned_gemm_arch_family={fam!r}) for a batch-invariant launch: '{t.key}' is registered for "
                                             f"served Builds only ({t.batch_invariant_refusal})")
            return t
    known = ", ".join(f"{t.key} (cc {'/'.join(f'{a}.{b}' for a, b in t.compute_capabilities)}, family {t.vllm_arch_family!r})" for t in REGISTERED.values())
    raise UnregisteredGemmTarget(f"numerics_unregistered: no registered GEMM specialization for target cc {cc[0]}.{cc[1]} "
                                 f"(tuned_gemm_arch_family={fam!r}); registered: {known}. A launch showing a registered tiling on this target is still "
                                 f"refused — register the target with its own correspondence evidence (verity_vllm/program/frontend/gemm_targets.py)")


def try_gemm_target_for(compute_capability, arch_family=...) -> tuple[GemmTarget | None, str | None]:
    """`(target, None)` or `(None, refusal message)`."""
    try:
        return gemm_target_for(compute_capability, arch_family), None
    except UnregisteredGemmTarget as e:
        return None, str(e)


__all__ = ["ADA_TUNED_GEMM", "UnregisteredGemmTarget", "GemmTarget", "vllm_tuned_gemm_arch_family", "gemm_target_for",
           "try_gemm_target_for"]
