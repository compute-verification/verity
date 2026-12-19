"""circuit-check's sidecar of `operations` itself: it registers the package, so circuit-check finds the sidecars under it.
And it binds every Definition a serving adapter's kernel calls (`_vocabulary_bindings`), so circuit-check knows the Call
families, which it holds to the partition's size class, with no adapter on its path."""
from __future__ import annotations

from typing import Any


def _served() -> list[tuple[str, Any]]:
    """(label, a thunk binding it) for each Definition a serving adapter's kernel calls, at a binding its module's sidecar
    already checks where one does, so most add no task."""
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from operations import embedding, pointwise
    from operations.activation import gated
    from operations.attention import indexer, mha_prefill, sparse_mla
    from operations.collective import all_reduce
    from operations.linear import matmul, scaled_matmul
    from operations.moe import combine, experts, ffn, router
    from operations.norm import rmsnorm
    from operations.position import rope
    from operations.quant import quantize
    from operations.sample import argmax, speculative
    from operations.select import gather, topk

    hop = BG.HopperBF16WgmmaDot16
    none = dict(scale_order=None, bias=False)
    mla = dict(rope_width=16, latent_width=16, scale=0.0625)
    mha = dict(nope_width=192, rope_width=64, value_width=256, tile=128, step=hop, scale=0.0625)
    rows = [
        (all_reduce.AllGather, dict(world=2, width=2, tail=None)),
        (all_reduce.AllReduce, dict(world=4, width=8, reduction="bf16", order=((8, all_reduce.nested((0, 1, 2, 3))),),
                                    flush_to_zero=False, shot=None, fusion=None)),
        (argmax.ArgmaxIndex, dict(width=50, format="bf16", nan="skipped", reduction="tree")),
        (combine.ExpertCombine, dict(k=8, width=8, routine="vllm")),
        (embedding.DraftEmbeddingNorm, dict(width=64, block=64, warps=1)),
        (embedding.TokenEmbedding, dict(rows=64, width=16, start=None)),
        (experts.ExpertMatmul, dict(routine="triton", quantization=None, experts=2, depth=16, width=2, routed_weight=False,
                                    format="bf16", step=hop, group_size=None, depth_tile=None, scale_order=None)),
        (ffn.ExpertFfn, dict(experts=2, k=1, scale=2.5, depth=128, width=128, routine="trtllm")),
        (gated.GatedActivation, dict(width=8, activation="silu", routine="cuda_expf", gated=True, quantization=None)),
        (gather.GatherRows, dict(rows=9, size=9, k=8, width=3, word_bits=16, network="butterfly")),
        (gather.GatherSettings, dict(size=9, k=8)),
        (indexer.IndexerKey, dict(width=32, rope_width=16, epsilon=1e-6)),
        (indexer.IndexerLogits, dict(keys=2, heads=8, width=32, routine="deepgemm_tcgen05")),
        (indexer.IndexerQuery, dict(heads=2, width=32, rope_width=16, routine="cute_dsl")),
        (indexer.LatentCacheRow, dict(latent_width=256, rope_width=8, epsilon=1e-5, format="e4m3", group_size=None)),
        (matmul.Matmul, dict(depth=32, width=3, batch=None, step=hop, routine="tiled", output="f32", bias=False)),
        (mha_prefill.MultiHeadAttentionPrefill, dict(routine="trtllm", context=None, keys=129, heads=1, lse=False,
                                                     rope_layout="separate", **mha)),
        (pointwise.Pointwise, dict(width=4, operation="add", format="bf16", operand="vector", output="bf16")),
        (quantize.Quantize, dict(width=32, group_size=32, format="e4m3", scaling="power_of_two", routine="per_group",
                                 scale_format="f32")),
        (rmsnorm.RmsNorm, dict(width=16, routine="cuda_vector", block=2, warps=None, residual=None)),
        (rope.RotaryEmbedding, dict(heads=2, width=8, pairing="halves", routine="vllm", norm=None)),
        (router.ExpertRouter, dict(experts=8, k=2, score="softmax", renormalize=True, scale=None, routine="vllm",
                                   values_per_thread=4)),
        (scaled_matmul.ScaledLinear, dict(depth=128, width=2, format="e4m3", group_size=128, scales="block", step=hop,
                                          quantization="flashinfer", **none)),
        (scaled_matmul.ScaledMatmul, dict(depth=128, width=2, format="mxf8", group_size=128, scales="block",
                                          step=BG.E4m3Mxf8Dot32, groups=None, **none)),
        (sparse_mla.SparseMlaAttention, dict(keys=5, heads=2, tile=32, step=hop, split=1, output_scale=None,
                                             routine="trtllm", format="bf16", **mla)),
        (sparse_mla.SparseMlaAttentionQuery, dict(heads=2, latent_width=64, rope_width=8, query_scale=0.5)),
        (speculative.SpeculativeAccept, dict(draft_count=1, mode="greedy", width=None)),
        (topk.TopK, dict(keys=20, k=16, output="row", counted=False)),
    ]
    return [(d.id, lambda d=d, s=s: bind(d, **s)) for d, s in rows]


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
