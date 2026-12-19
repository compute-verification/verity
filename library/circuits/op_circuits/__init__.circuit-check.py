"""circuit-check's sidecar of `op_circuits` itself (`circuit_check.sidecars`): it registers the package, since circuit-check
names no distribution and finds the sidecars under a package that has this file.  And it binds every Definition a served
Program calls (`_vocabulary_bindings`), so circuit-check knows the word Call families, which it holds to the partition's size
class, with no adapter on its path."""
from __future__ import annotations

from typing import Any


def _served() -> list[tuple[str, Any]]:
    """(label, a thunk binding it) for each Definition a serving adapter's kernel calls, at a binding its module's sidecar
    already checks where one does, so most add no task."""
    from verity.circuits.defs import bind
    from verity.circuits.ops.prims import HopperBF16WgmmaDot16 as HOP
    from verity.circuits.ops.prims import HopperE4m3MmaV2Dot32

    from op_circuits.registry import act, b1, b1_tp2, boolean_rope, cublas_bf16, cuda_rmsnorm, deepgemm, dsa, dsa_ds_mla, dsa_e4m3
    from op_circuits.registry import dsa_norm, dsa_topk_mask, fp8_moe_experts, fp8_static, ll_bf16, moe, mtp_draft
    from op_circuits.registry import ragged_mha_trtllm, spec, sparse_mla_trtllm, tp_allreduce, tp_allreduce_trtllm
    from op_circuits.registry import token_select_nan_first, trtllm_moe_routed

    router = {"E": 8, "TOPK": 2, "VPT": 8}
    moe_fp8 = {"E": 256, "G": 128, "KB": 128, "SWAP": False, "DOT": HopperE4m3MmaV2Dot32}
    rows = [
        (b1.GemmV2, {"K": 32, "N": 3, "DOT": HOP}),
        (cublas_bf16.GemmF32OutWord, {"K": 6144, "N": 2, "DOT": HOP}),
        (cublas_bf16.CublasSplitKGemmWord, {"K": 64, "N": 3, "SPLIT_K": 4, "DOT": HOP}),
        (cublas_bf16.CublasSplitKGemmF32OutWord, {"K": 64, "N": 3, "SPLIT_K": 4, "DOT": HOP}),
        (cublas_bf16.BatchedGemmWord, {"B": 2, "K": 32, "N": 3, "DOT": HOP}),
        (ll_bf16.LlBf16DotprodGemmWord, {"N": 2, "K": 256, "BS": 64, "VEC": 2, "FMA": 1}),
        (ll_bf16.LlBf16SplitKGemmWord, {"N": 2, "K": 128, "SPLIT_K": 2, "TILE_K": 32, "WARPS": 2, "DOT": HOP}),
        (deepgemm.DeepGemmFp8Linear, {"K": 256, "N": 256}),
        (deepgemm.FlashInferFp8Linear, {"K": 256, "N": 256}),
        (deepgemm.ScaledMmMxf8Rows, {"K": 256, "N": 3}),
        (deepgemm.Fp8GroupQuantUe8m0, {"K": 256, "G": 128}),
        (deepgemm.Fp8GroupQuantUe8m0Byte, {"K": 256}),
        (fp8_static.Fp8KvDequantRow, {"N": 8}),
        (b1.RMSNormFusedCuda, {"N": 16, "EPS": 1e-6}),
        (b1.RMSNormTriton, {"N": 16, "EPS": 1e-6}),
        (cuda_rmsnorm.RMSNormCudaVector8, {"N": 6144, "EPS": 1e-5, "BLOCK": 256}),
        (cuda_rmsnorm.RMSNormFusedCudaVector8, {"N": 6144, "EPS": 1e-5, "BLOCK": 256}),
        (dsa_norm.DsaRMSNorm, {"N": 512, "EPS": 1e-5}),
        (dsa_norm.TritonBlockRMSNorm, {"N": 256, "BLOCK": 256, "WARPS": 4, "EPS": 1e-5}),
        (mtp_draft.MtpEhNorm, {"H": 256, "BLOCK": 512, "WARPS": 1, "EPS": 1e-5}),
        (b1.ResidualAdd, {"N": 16}),
        (act.SiluMul, {"I": 8}),
        (boolean_rope.RoPE, {"NHEADS": 2, "D": 8}),
        (boolean_rope.RoPEHeadGptJV2, {"D": 64}),
        (b1.Embedding, {"V": 5, "H": 4}),
        (b1_tp2.EmbeddingShard, {"VS": 16, "H": 16, "START": 16}),
        (dsa.DsaIndexerKRow, {"D": 128, "ROPE": 64, "EPS": 1e-6}),
        (dsa_e4m3.DsaIndexerQCuteDsl, {"H": 32, "D": 128, "ROPE": 64}),
        (dsa_e4m3.DsaMqaQCuteDsl, {"NH": 8, "NOPE": 512, "R": 64, "SCALE": 1.0}),
        (dsa_ds_mla.DsaLatentRowFp8, {"KVL": 256, "R": 8, "EPS": 1e-5}),
        (dsa.DsaMqaLogitsBlackwell, {"N": 4, "H": 32, "D": 128}),
        (dsa.DsaTopKShortRow, {"TOPK": 2048}),
        (dsa_topk_mask.DsaTopKRow, {"N": 20, "TOPK": 16}),
        (dsa_topk_mask.DsaTopKMask, {"N": 20, "TOPK": 16}),
        (dsa_topk_mask.DsaButterflySettings, {"N": 9, "K": 8}),
        (dsa_topk_mask.DsaButterflyRows, {"N": 9, "K": 8, "W": 3, "E": 16}),
        (dsa_topk_mask.DsaButterflyRowsPad, {"T": 6, "N": 9, "K": 8, "W": 3, "E": 16}),
        (dsa_topk_mask.DsaTopKMaskCounted, {"N": 20, "TOPK": 16}),
        (sparse_mla_trtllm.SparseMlaE4m3Trtllm, {"T": 129, "NS": 8, **sparse_mla_trtllm.SPARSE_MLA_E4M3_TRTLLM_GLM53}),
        (ragged_mha_trtllm.RaggedMhaTrtllm, {"T": 129, "LSE": False, **ragged_mha_trtllm.RAGGED_MHA_TRTLLM_GLM53}),
        (ragged_mha_trtllm.RaggedMhaPartsTrtllm, {"T": 129, "LSE": False, **ragged_mha_trtllm.RAGGED_MHA_TRTLLM_GLM53}),
        (ragged_mha_trtllm.RaggedMhaContextTrtllm, {"C": 129, "T": 129, **ragged_mha_trtllm.RAGGED_MHA_TRTLLM_GLM53}),
        (moe.MoeRouterSigmoidBias, {"E": 256, "TOPK": 8, "SCALE": 2.5, "KERNEL": moe.ROUTER_KERNELS[0]}),
        (moe.MoeRouterTopKOrdered, router),
        (moe.MoeRouterTopKOrderedNorm, router),
        (moe.MoeExpertGemmV2, {"E": 2, "K": 32, "N": 3, "DOT": HOP}),
        (moe.MoeExpertGemmWV2, {"E": 2, "K": 32, "N": 3, "DOT": HOP}),
        (fp8_moe_experts.MoeExpertFp8Gemm, {"K": 6144, "N": 512, **moe_fp8}),
        (fp8_moe_experts.MoeExpertFp8GemmW, {"K": 256, "N": 6144, **moe_fp8}),
        (trtllm_moe_routed.MoeFfnTrtllm, {"E": 2, "TOPK": 1, "SCALE": 2.5, "H": 128, "I": 128}),
        (moe.MoeSum, {"TOPK": 2, "H": 8}),
        (tp_allreduce.AllReduceRmsNormMnnvl, {"WORLD": 8, "N": 512, "SHOT": 1, "CLUSTER": 2, "EPS": 1e-5, "FMA": False}),
        (tp_allreduce_trtllm.AllReduceRmsNormTrtllm, {"WORLD": 8, "N": 512, "SHOT": 2, "CLUSTER": 2, "EPS": 1e-5, "FMA": True}),
        (b1.TokenSelect, {"V": 16}),
        (token_select_nan_first.TokenSelectNanFirst, {"V": 200}),
        (spec.Accept, {"K": 5}),
    ]
    out: list[tuple[str, Any]] = [(d.id, lambda d=d, s=s: bind(d, **s)) for d, s in rows]
    # the collectives, by the functions the kernels bind them through: a world of two has its own Definitions
    out += [(f"{name}/world-{w}", lambda f=f, w=w: f(w, 8)) for name, f in (("all_reduce", b1_tp2.all_reduce),
                                                                              ("all_gather", b1_tp2.all_gather)) for w in (2, 4)]
    return out


def _vocabulary_bindings() -> list[tuple[str, Any]]:
    """(label, the bound Definition, or the error) for each Definition `_served` names."""
    out: list[tuple[str, Any]] = []
    for label, make in _served():
        try:
            out.append((label, make()))
        except (KeyError, ValueError, AssertionError, TypeError) as e:  # named, so circuit-check refuses the Call families
            out.append((label, f"{type(e).__name__}: {str(e)[:160]}"))
    return out


def _vocabulary_roots() -> list[Any]:
    """The served Definitions that bind; circuit-check makes this binding's roots from `_vocabulary_bindings`, beside it, and
    names each that doesn't bind."""
    return [fn for _label, fn in _vocabulary_bindings() if not isinstance(fn, str)]
