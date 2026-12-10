"""One record for every property, and the citation a run carries.

A property harness writes one document under its own `schema`: the evidence, `ok` (the property held over that evidence)
and `digest`, the sha256 of the canonical JSON of every other field.  `seal` adds the last two.  `REGISTRY` names every
property by the schema of its document; a run cites a record by `(name, digest)`, and a citation is trusted only after
`PropertyRecord.problems` recomputes the digest.  Records a run cites live in `<run>/properties/*.json`.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verity.circuits.codec import canonical_json

__all__ = ["PropertyRecord", "REGISTRY", "citations", "digest_of", "seal"]

DIR = "properties"


@dataclass(frozen=True)
class Property:
    name: str
    schema: str
    claim: str


REGISTRY: dict[str, Property] = {p.name: p for p in (
    Property("fa_tap_exactness", "verity-vllm/fa-tap-exactness/v1",
             "The FA tap build computes exactly the installed FA kernel's output, writes exactly the declared stream words, "
             "and skips a launch whose declared tile is not the kernel's."),
    Property("fa2_target_capture", "verity-vllm/fa2-target-capture/v1",
             "On the capture's GPU, vLLM selects FA2, the installed kernel launches kBlockM 64 and kBlockN fa2_kblock_n(D), MUFU ex2 / rcp "
             "are core's tables on every input, and every checked output row equals the Hopper-step Attention_v2 wherever its operands "
             "are finite and FA2's own Check_inf placement, the registered Attention_v5, on every row, which the target binds."),
    Property("fa2_softcap_capture", "verity-vllm/fa2-softcap-capture/v1",
             "On the capture's GPU, the installed FA2 softcap kernel launches kBlockM 64 and kBlockN fa2_kblock_n(D), MUFU ex2 / rcp are "
             "core's tables and MUFU.TANH is MufuTanh_v1 on every input, and every checked output row equals the registered "
             "AttentionSoftcap_v2, which the target binds, on every head."),
    Property("glm53_block_fp8_capture", "verity-vllm/glm53-block-fp8-capture/v4",
             "On the capture's Hopper GPU at vLLM's defaults (DeepGEMM and its ue8m0 scales on, not batch invariant, vLLM's tuned "
             "configs, as vLLM read its switches), vLLM serves GLM-5.3's experts with FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular, "
             "TritonExperts), every compiled expert kernel runs its dot as the step fp8_moe gives its tile (k32 e4m3 wgmma, or f16 "
             "mma.sync m16n8k16 on widened e4m3), and at GLM-5.3's shapes every link of the served chain equals its Definition bit for "
             "bit on what the previous link wrote: the input's quant Fp8GroupQuantUe8m0_v1, the w13 and w2 launches "
             "MoeExpertFp8BlockGemm(W)_v3 at the launch's statics with that step as DOT, the activation SiluMul_v2, the activation's "
             "quant Fp8GroupQuantUe8m0_v1 and moe_sum MoeSum_v1; on planted operands the decode tiles' words refute each competing "
             "model of HopperE4m3MmaV2Dot32_v1 and moe_sum's each competing sum."),
    Property("deepgemm_capture", "verity-vllm/deepgemm-capture/v2",
             "On the capture's cc 9.0, 132-SM GPU, vLLM selects FlashInferFp8DeepGEMMDynamicBlockScaledKernel for both served "
             "models' FP8 linears, M < 32 takes FlashInfer's branch and M >= 32 DeepGEMM's, DeepGEMM JIT-builds only the 1d2d "
             "GEMM (Normal and Batched, bf16, identity epilogue) at exactly the launch configurations kernels.deepgemm_schedule "
             "predicts for the swept batches up to 1024, and at the models' TP8 shapes every compared output word equals "
             "FlashInferFp8Linear_v1, DeepGemmFp8Linear_v1 or, for the o-projection einsum (wo_a), ScaledMmFp8BlockGrouped_v1, "
             "every DeepGEMM activation quant Fp8GroupQuantUe8m0_v1, and every processed weight block outside requant_band its "
             "twin's, bit for bit."),
    Property("glm53_tp8_allreduce_capture", "verity-vllm/glm53-tp8-allreduce-capture/v3",
             "On the capture's 8 Hopper GPUs at the record's served setting (served.setting: vLLM's defaults, or its custom "
             "all-reduce off), each set of rank processes holding that setting's communicators, GLM-5.3's fused_allreduce_rms_norm "
             "runs FlashInfer's MNNVL all-reduce + residual add + RMS norm up to 42 tokens at the strategy mnnvl_shot names, every "
             "normed and residual word equals AllReduceRmsNormMnnvl_v1 at the shot's decided FMA, and every "
             "tensor_model_parallel_all_reduce to 42 tokens runs FlashInfer's MNNVL all-reduce and equals AllReduceMnnvl_v1; past "
             "it, prefill's route is either served (torch's multimem_all_reduce_, whose pair probes name one add tree per owner rank, "
             "the same in every probe and in two sets of rank processes, with FTZ decided, and every word equals "
             "AllReduceMultimem_v1 at those trees and FTZ) or switch (under VLLM_ALLREDUCE_USE_SYMM_MEM=0 with the custom all-reduce "
             "on, every all-reduce to 682 tokens runs vLLM's custom all-reduce at custom_stage and equals AllReduceCustom_v1), bit "
             "for bit, on every rank.  Apart from that verdict, h7168.ok says the same at vLLM's defaults of 7168-wide "
             "tensor_model_parallel_all_reduce (the hidden-7168 pass): FlashInfer's to 36 tokens, multimem past it at its own probe's "
             "trees and FTZ."),
    Property("tp4_nccl_tree_capture", "verity-vllm/tp4-nccl-tree-capture/v1",
             "In a TP4 capture on 4 RTX PRO 6000s under vLLM's batch invariance with NCCL_P2P_DISABLE=1 (its recorded NCCL pins "
             "checked), every recorded all-reduce is on the route tp_allreduce.covered names at world 4 on that device over SHM, "
             "every tensor matches the sha256 its row records, and every received word on every rank equals that route's "
             "AllReduceNcclTree_v2 (its coordinate on every element), AllReduceNcclTree_v1 and tp_allreduce_check.nccl_tree_rows, "
             "bit for bit."),
    Property("glm53_bf16_gemm_capture", "verity-vllm/glm53-bf16-gemm-capture/v6",
             "On the capture's Hopper GPU at vLLM's defaults (read back before and after the launches: not batch invariant, no cuBLAS "
             "workspace variable, torch's reduced-precision reductions at their default, cuBLAS the BLAS), the two served workloads' "
             "MoE gates (GateLinear) run cuteDSL ll_bf16_gemm on the "
             "kernel's registered dispatch at M <= 16 and cuBLAS past it, and under vLLM's default cuBLAS route every f32 gate word "
             "equals LlBf16DotprodGemm_v1 at the decided FMA, LlBf16SplitKGemm_v1, GemmF32Out_v1 or "
             "CublasSplitKGemmF32Out_v1 at the captured split count, every recorded compressor word the selected f32-output "
             "form, every lm_head-shard and indexer-projection word the selected core or split-K bf16-output form, and every "
             "GLM-5.3 q_nope / v absorb word BatchedGemm_v1, bit for bit; past M 256 the same holds at the first decode batch of "
             "each model the scan of 256 to 1024 reads out of cuBLAS's words (a fitted split count or the serial chain, every "
             "regime one of them) and at 1024."),
    Property("glm53_dsa_capture", "verity-vllm/glm53-dsa-capture/v3",
             "On the capture's Hopper GPU at vLLM's defaults (read back: not batch invariant, DeepGEMM on), with a served engine's "
             "toolchain, vLLM selects FLASH_ATTN_MLA_SPARSE and the bf16 _fused_q_kernel for GLM-5.3's sparse MLA, "
             "and at GLM-5.3's TP8 statics every indexer-cache slot equals DsaIndexerKRow_v1, every index query and weight "
             "DsaIndexerQ_v1, every compared prefill and paged logit DsaMqaLogit_v3, every top-k row of at most 2048 keys "
             "DsaTopKShortRow_v1, and every compared FA3 sparse output SparseMlaHead_v1 at its row's valid count, bit for bit; "
             "where FA3 splits a row's keys, SparseMlaHeadSplit_v1 at its split count in the launch (launch_num_splits) in its place; "
             "the k_pe and q_pe RoPE words are each one named contraction."),
    Property("glm53_ds_mla_write_capture", "verity-vllm/glm53-ds-mla-write-capture/v1",
             "On the capture's Hopper GPU, vLLM's fused_norm_rope writes GLM-5.3's MLA cache under fp8_ds_mla (656 bytes a token), "
             "with the indexer and without, deterministically and at the slotted rows alone, from the pinned PTX, and every "
             "written row equals DsaLatentRowDsMla_v1{KVL=512,R=64,TILE=128,EPS=1e-05} in all 656 bytes, its kv_c_out and k_pe_out "
             "DsaRMSNorm_v1{N=512} and RoPEHeadGptJ_v2{D=64}, bit for bit, on served and planted rows that reach every corner; "
             "under the fp8 layout, DsaLatentRowFp8_v1 in all 576 bytes at each k_scale."),
    Property("glm53_flashmla_fp8_capture", "verity-vllm/glm53-flashmla-fp8-capture/v1",
             "On the capture's cc 9.0, 132-SM GPU, FlashMLA's sparse FP8 decode at its V32 instance, as vLLM's "
             "FlashMLASparseImpl._forward_fp8_kv_mixed_batch calls it on one TP8 rank of GLM-5.3 over an fp8_ds_mla cache written "
             "by vLLM's own write, writes every output word deterministically, its planner's metadata equals "
             "flashmla_twin.sched_meta, and every output word of every token equals flashmla_dsv32_twin.decode at the step's "
             "SPLITS, the sampled tokens' real heads FlashMlaV32Decode_v1 at GLM-5.3's statics, bit for bit."),
    Property("dsv4_flashmla_capture", "verity-vllm/dsv4-flashmla-capture/v1",
             "On the capture's cc 9.0, 132-SM GPU, vLLM selects its V4 FlashMLA attention layer on its vendored FlashMLA interface, and "
             "at the V4 checkpoint's TP8 statics (16 heads padded to 64, the 128-token window over an fp8_ds_mla cache, compress "
             "ratios 4 and 128, the sink) the sparse decode and its combine write every word deterministically, the planner's "
             "metadata equals flashmla_twin.sched_meta, every decode output word flashmla_twin.decode at the token's SPLITS, every "
             "word of the K-cache gather's workspace and of flash_mla_sparse_fwd's prefill output the prefill twin's, and the "
             "sampled tokens' real heads FlashMlaDecode_v1, FlashMlaGatherRow_v1 and FlashMlaPrefill_v1, bit for bit."),
    Property("glm53_fa3_prefill_capture", "verity-vllm/glm53-fa3-prefill-capture/v3",
             "On the capture's Hopper GPU, vLLM selects FA3 for GLM-5.3's dense MHA prefill at head dim 256 and its "
             "FlashAttnPrefillBackend runs FA3 with v unpadded at scale 256^-0.5, MUFU ex2 / rcp are core's tables, every launch runs "
             "FlashAttnFwdSm90 at TileShape 128x80x256 with the Split mainloop and FlashAttnFwdCombine exactly where "
             "fa3_model.split_plan splits it, the backend's run_prefill_new_tokens writes the served launch's words, every output "
             "row of a launch at num_splits 1, and of every served sequence the plan runs as one split, equals "
             "Attention_v4{T,NH=8,KVH=8,D=256,BN=80,...}, which the target binds, and every output row of a served sequence the plan "
             "runs as NS > 1 splits equals AttentionSplit_v1{T,NH=8,KVH=8,D=256,BN=80,...,PER} at its tile's PER, which the "
             "vocabulary binds there, bit for bit."),
    Property("glm53_b300_prefill_capture", "verity-vllm/glm53-b300-prefill-capture/v1",
             "On the capture's cc 10.x GPU, at GLM-5.3's TP8 statics, every output and lse word TRTLLM_RAGGED's "
             "TRT-LLM-gen ragged context attention (FlashInfer's two context cubins) writes over the served dense prefill shapes "
             "equals RaggedMhaHeadTrtllm_v1's, every output and lse word FA4's masked MHA writes over the shapes _use_masked_mha "
             "admits at 8192-token chunks equals MaskedMhaHeadFa4_v1's on the row's top-k bits, and every merged word "
             "MergeAttnStates_v1's, each by the kernel's twin with the Definitions on sampled rows and context tokens, bit for bit; "
             "each kernel's words refute the other's model, and the route sends the shapes past the masked ranges to sparse MQA."),
    Property("glm53_fused_rmsnorm_capture", "verity-vllm/glm53-fused-rmsnorm-capture/v2",
             "On the capture's Hopper GPU at vLLM's defaults (read back as glm53_dsa_capture reads them: not batch invariant, DeepGEMM "
             "on), vLLM runs one specialisation of _fused_norm_rope_kernel, its code the PTX DsaRMSNorm_v1 was "
             "read from, and every q_c and kv_c word of GLM-5.3's MLA RMSNorms (N 2048 and 512, eps 1e-5) on served and on probe rows "
             "equals DsaRMSNorm_v1{N,EPS=1e-05}, bit for bit, the MLA cache holding the kv_c words, while each competing model "
             "(RMSNormTriton_v1's reduction and epilogue among them) is refuted."),
    Property("glm53_index_share_capture", "verity-vllm/glm53-index-share-capture/v1",
             "On the capture's Hopper GPU at vLLM's defaults (read back as glm53_dsa_capture reads them), with FLASH_ATTN_MLA_SPARSE "
             "and the bf16 query selected, GLM-5.3's layers without an indexer (the IndexShare layers and the MTP draft's later "
             "steps) run one specialisation each of _fused_norm_rope_kernel and _fused_q_kernel at has_indexer=False, and on served "
             "and probe rows every q_c and kv_c word equals DsaRMSNorm_v1{N,EPS=1e-05} at N 2048 and 512, each competing model "
             "refuted, every k_pe and q_pe word is RoPEHeadGptJ_v2{D=64}'s contraction, bit for bit, each written MLA cache row "
             "holds [kv_c | k_pe], and the top-k buffer is left as it was."),
    Property("glm53_cuda_rmsnorm_capture", "verity-vllm/glm53-cuda-rmsnorm-capture/v2",
             "On the capture's cc 9.0 or cc 10.3 GPU at vLLM's defaults (read back: not batch invariant, Oink off), vLLM's default "
             "non-batch-invariant BF16 rms_norm and fused_add_rms_norm launch their pinned "
             "width-8 paths and block sizes (from the profiler, or where it has no launch events from the words, every other "
             "block's model refuted) at hidden sizes 6144 and 7168, and every output and residual word equals the "
             "registered CUDA vector-8 Definitions, including planted finite, subnormal, infinity and NaN rows."),
    Property("glm53_b300_glue_capture", "verity-vllm/glm53-b300-glue-capture/v1",
             "On the capture's cc 10.3 GPU, GLM-5.3's glue at TP 8 with the FP8 checkpoint equals its Definitions on every compared "
             "word: the compiled shared plus routed experts' add Bf16AddRow_v1 on every bf16 word with its add unfused, the decode "
             "query's quantisation (compiled forward_native, div.full reciprocal) Fp8StaticQuantRow_v1 and the fp8 context "
             "read-back Fp8KvDequantRow_v1 at each scale on every word and byte, the top-k index conversion's compacted slots and counts, and the lm_head shard "
             "GEMM's words its probed cuBLAS route's twin at every probed token count."),
    Property("blackwell_fp8_capture", "verity-vllm/blackwell-fp8-capture/v1",
             "On the capture's cc 12.0 GPU, vLLM selects CutlassFp8BlockScaledMMKernel (and TritonFp8BlockScaledMMKernel under "
             "--linear-backend triton) for the 235B FP8 TP8 row's linears and TritonExperts at block [64, 64] for its experts, the "
             "three M classes run three CUTLASS kernels, and at those shapes every output word equals the k32 BlackwellE4m3QmmaDot32 "
             "block model of its kernel (CUTLASS's FFMA(d, FMUL(sx, sw), acc), Triton's FFMA(FMUL(d, sx), sw, acc)) and every "
             "activation quant Fp8GroupQuant_v1 at G 64 or 128, bit for bit, while each competing model is refuted."),
    Property("router_tap_exactness", "verity-vllm/router-tap-exactness/v1",
             "The tapped topk_softmax computes exactly the installed op's outputs, writes every word of every row's softmax, and each word "
             "is the ordered router's committed value in the circuit bit for bit (ties, NaN, +-inf and +-0 included), in vLLM's own MoE layers too."),
    Property("sigmoid_router_capture", "verity-vllm/sigmoid-router-capture/v2",
             "On the capture's GPU at vLLM's defaults (not batch invariant, the fused grouped top-k on, as vLLM read its switches), "
             "MUFU ex2 / rcp are core's tables on every input, and vLLM's fused sigmoid noaux_tc router "
             "(_moe_C.grouped_topk, 256 experts, top-8, renormalized, x2.5) returns through its block and its warp kernel exactly the "
             "ids and weights of MoeRouterSigmoidBias_v1 for that kernel on every captured row and every logit whose sigmoid reads MUFU."),
    Property("glm53_fa3_split_capture", "verity-vllm/glm53-fa3-split-capture/v2",
             "On the capture's Hopper GPU at vLLM's defaults (read back: not batch invariant), at GLM-5.3's TP8 statics, every "
             "compared output word of vLLM's FA3 sparse MLA decode "
             "(FLASH_ATTN_MLA_SPARSE without num_splits, as vLLM calls it, and with an explicit one) equals SparseMlaHeadSplit_v1 at "
             "the token's valid count and the split count launch_num_splits derives from the batch and the SM count, bit for bit; "
             "lg2.approx.ftz.f32 equals MufuLg2Ftz_v1 on every word of the compared exponents and the sweep but the powers of two "
             "below 1, and ex2 / rcp.approx.ftz.f32 are core's tables on every input."),
    Property("glm53_mtp_eh_norm_capture", "verity-vllm/glm53-mtp-eh-norm-capture/v1",
             "On the capture's Hopper GPU at vLLM's defaults, GLM-5.3's MTP draft layer's fused_eh_norm runs one Triton "
             "specialisation of _fused_eh_norm_kernel, whose PTX is the code MtpEhNorm_v1 was read from and whose SASS takes rsqrt "
             "of FFMA sum, rcp(6144), eps, and at the served statics (H 6144, a tile of 8192 on 4 warps, eps 1e-05) every output "
             "word of every token equals MtpEhNorm_v1: each half TritonBlockRMSNorm_v1 at those statics, the embedding row +0 "
             "exactly where the token's int64 position is 0, on served-scale, special and probe rows, bit for bit; the probe's "
             "words refute each other reduction order of the tile and each other position test."),
    Property("glm53_mtp_eh_proj_capture", "verity-vllm/glm53-mtp-eh-proj-capture/v1",
             "On the capture's Hopper GPU at vLLM's served cuBLAS configuration, GLM-5.3's MTP draft layer's eh_proj (F.linear, K "
             "12288, N 6144, bf16) takes at every token count from 1 to 8192 the route the record's route runs give (one serial "
             "chain, or split-K at the fitted count, the profiler's reduce kernel present exactly on a split run), and every "
             "compared output word equals Gemm_v2{K=12288, N=6144, DOT=HopperBF16WgmmaDot16_v1} on a serial run and "
             "CublasSplitKGemm_v1 at the run's split on a split run, bit for bit, the crafted probe's words fitting only the "
             "contiguous split with f32 partials reduced forward."),
    Property("glm53_b300_eh_proj_capture", "verity-vllm/glm53-b300-eh-proj-capture/v1",
             "On the capture's B300 (cc 10.3) at vLLM's served defaults, GLM-5.3's MTP draft layer's eh_proj (K 12288, N 6144, "
             "bf16), called as the draft layer calls it (run_glm52_plan, then the nn.Linear), takes the CuTe skinny GEMM at 1, 2 and "
             "3 tokens at the plan's config, whose every output word equals SkinnyGemm_v1 at that config with FMA 1 and whose "
             "SASS fuses every product into an f32-accumulating FMA (FFMA or FHFMA) without FTZ, and cuBLAS from 4 tokens on, whose words equal the route the served probe "
             "reads at each compared token count; under the checkpoint's FP8 config the plan swaps neither the draft's nor the "
             "target's qkv_a and q_b projections."),
    Property("glm53_mtp_indexer_logits_capture", "verity-vllm/glm53-mtp-indexer-logits-capture/v1",
             "On the capture's Hopper GPU at vLLM's defaults (DeepGEMM on, not batch invariant), the indexer flattens a decode "
             "step that carries 1 + 5 tokens a request (native next_n is 1, 2 or 4 there) into six query rows a request, each "
             "with the context length max(L - 5 + j, 0) and the request's block-table row, and DeepGEMM's "
             "fp8_fp4_paged_mqa_logits, at next_n 1 over those rows, writes DsaMqaLogit_v3{H=32, D=128} at every compared (row, "
             "key) entry, bit for bit."),
    Property("vocab_range_exactness", "verity-vllm/vocab-range-exactness/v1",
             "The vocabulary-range values a TP rank commits equal the circuit's EmbeddingShard_v1 values on every token, and the fused "
             "embedding kernel's output agrees with them (zero rows exactly where the rank does not own the token, else the shard row)."),
    Property("noninterference", "verity-vllm/noninterference/v2",
             "At the record's tensor-parallel world, the observed engine generated the bare engine's tokens for every request (and, "
             "where boundary hashes were taken, every compared boundary value is bit-identical)."),
    Property("census", "verity-capture/census-reconciliation/v2",
             "Every device kernel the bare engine launched is claimed by a kernel the Match resolution declares or by the frozen "
             "kernel allowlist, at every step, and every declared kernel launched exactly as many times as the step has events "
             "declaring it, unless the frozen launch-count allowlist exempts it with its reason."),
    Property("golden", "verity-gen/golden-check/v1",
             "Every golden log still resolves to its recorded attribution under the current patterns."),
    Property("holdout", "verity-gen/holdouts/v1",
             "Every holdout run passed each of its invariants."),
    Property("difftest", "verity-gen/difftest/v1",
             "The quarantined Definition evaluates every produced case to the adapter's bytes."),
    Property("quarantine_lint", "verity-gen/quarantine-lint/v1",
             "Every quarantined Definition module keeps to the quarantine rules, with no duplicate names."),
    Property("protected", "verity-gen/provenance/v1",
             "The candidate diff touches no protected path."),
)}
BY_SCHEMA = {p.schema: p for p in REGISTRY.values()}


def digest_of(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json({k: v for k, v in doc.items() if k != "digest"})).hexdigest()


def seal(doc: Mapping[str, Any], ok: bool) -> dict[str, Any]:
    """`doc` with `ok` and its `digest`; `doc["schema"]` must be a registered property's."""
    if doc.get("schema") not in BY_SCHEMA:
        raise ValueError(f"schema {doc.get('schema')!r} is not a registered property's")
    body = {k: v for k, v in doc.items() if k != "digest"}
    body["ok"] = bool(ok)
    return {**body, "digest": digest_of(body)}


@dataclass(frozen=True)
class PropertyRecord:
    doc: Mapping[str, Any]
    source: str | None = None

    @property
    def name(self) -> str | None:
        p = BY_SCHEMA.get(self.doc.get("schema", ""))
        return p.name if p else None

    @property
    def ok(self) -> bool:
        return self.doc.get("ok") is True

    @property
    def digest(self) -> str | None:
        return self.doc.get("digest")

    def problems(self) -> list[str]:
        out = [] if self.name else [f"schema {self.doc.get('schema')!r} is not a registered property's"]
        if not isinstance(self.doc.get("ok"), bool):
            out.append("no boolean ok")
        if self.digest != digest_of(self.doc):
            out.append("digest does not match the record")
        return out

    def citation(self) -> dict[str, Any]:
        return {"name": self.name, "schema": self.doc.get("schema"), "digest": self.digest, "ok": self.ok, "source": self.source,
                "problems": self.problems()}

    def write(self, run_dir: str | Path) -> Path:
        p = Path(run_dir) / DIR / f"{self.name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.doc, indent=1) + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> PropertyRecord:
        """An unreadable file loads as an empty document, so its citation names the problems instead of dropping the file."""
        p = Path(path)
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            doc = {}
        return cls(doc if isinstance(doc, dict) else {}, str(p.relative_to(root)) if root else str(p))


def records_of(run_dir: str | Path) -> list[PropertyRecord]:
    """The property records a run cites: every `<run_dir>/properties/*.json`, by file name."""
    d = Path(run_dir)
    return [PropertyRecord.load(p, d) for p in sorted((d / DIR).glob("*.json"))]


def citations(run_dir: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """The citation of every record of the run, and a note for each record that does not hold or whose digest does not recompute."""
    cites = [r.citation() for r in records_of(run_dir)]
    notes = [f"property {c['name'] or c['schema']} ({c['source']}): {'; '.join(c['problems']) or 'does not hold'}"
             for c in cites if c["problems"] or not c["ok"]]
    return cites, notes
