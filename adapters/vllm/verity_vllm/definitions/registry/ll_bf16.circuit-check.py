"""circuit-check's bindings of `verity_vllm.definitions.registry.ll_bf16`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """The word Definitions at GLM-5.3's gate (K 6144): the dotprod at BS 128, VEC 8 with and without contraction, the split-K at
    SPLIT_K 6 and 8 (TILE_K 256, WARPS 4); at DeepSeek-V4-Pro's (K 7168): the dotprod at BS 256 (a tail tile past its main
    tiles) and the split-K at SPLIT_K 7 (28 tiles over 7 ranks); the rows at small statics; and the skinny GEMM at GLM-5.3's MTP
    eh_proj (K 12288, N 6144) at each config the cc 10.3 plan runs (BS 256, VEC 4 at 1 token; BS 64, VEC 8 at 2 and 3), whole and
    at the N = 1 slice a served row is cut into."""
    from verity.circuits.boolean.trace import word_of
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from verity_vllm.definitions.registry import ll_bf16 as LL

    HOP = word_of(BG.HopperBF16WgmmaDot16)
    return [
        ("LlBf16DotprodDot_v1", lambda: bind(LL.LlBf16DotprodDotWord, K=6144, BS=128, VEC=8, FMA=1)),
        ("LlBf16DotprodDot_v1:FMA=0", lambda: bind(LL.LlBf16DotprodDotWord, K=6144, BS=128, VEC=8, FMA=0)),
        ("LlBf16SplitKDot_v1", lambda: bind(LL.LlBf16SplitKDotWord, K=6144, SPLIT_K=6, TILE_K=256, WARPS=4, DOT=HOP)),
        ("LlBf16SplitKDot_v1:SPLIT_K=8", lambda: bind(LL.LlBf16SplitKDotWord, K=6144, SPLIT_K=8, TILE_K=256, WARPS=4, DOT=HOP)),
        ("LlBf16DotprodDot_v1:K=7168", lambda: bind(LL.LlBf16DotprodDotWord, K=7168, BS=256, VEC=8, FMA=1)),
        ("LlBf16SplitKDot_v1:K=7168", lambda: bind(LL.LlBf16SplitKDotWord, K=7168, SPLIT_K=7, TILE_K=256, WARPS=4, DOT=HOP)),
        ("LlBf16DotprodGemm_v1", lambda: bind(LL.LlBf16DotprodGemmWord, N=2, K=256, BS=64, VEC=2, FMA=1)),
        ("LlBf16SplitKGemm_v1", lambda: bind(LL.LlBf16SplitKGemmWord, N=2, K=128, SPLIT_K=2, TILE_K=32, WARPS=2, DOT=HOP)),
        ("SkinnyGemm_v1/glm53-mtp-eh-proj-bs256", lambda: bind(LL.SkinnyGemmWord, N=6144, K=12288, BS=256, VEC=4, FMA=1)),
        ("SkinnyGemm_v1/glm53-mtp-eh-proj-bs256-slice", lambda: bind(LL.SkinnyGemmWord, N=1, K=12288, BS=256, VEC=4, FMA=1)),
        ("SkinnyGemm_v1/glm53-mtp-eh-proj-bs64", lambda: bind(LL.SkinnyGemmWord, N=6144, K=12288, BS=64, VEC=8, FMA=1)),
        ("SkinnyGemm_v1/glm53-mtp-eh-proj-bs64-slice", lambda: bind(LL.SkinnyGemmWord, N=1, K=12288, BS=64, VEC=8, FMA=1)),
    ]


def _boolean_roots() -> list[Any]:
    """On bits: the dotprod over two tiles of two warps' lanes, two elements per vector load, with and without contraction, and
    over one tile, a tail tile and a ragged round of one warp; the split-K over two ranks of two warps, two tiles each; their
    rows at two W rows; and the skinny GEMM at two W rows of two tiles."""
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from verity_vllm.definitions.registry import ll_bf16 as LL

    HOP = BG.HopperBF16WgmmaDot16
    return [
        bind(LL.LlBf16DotprodDot, K=256, BS=64, VEC=2, FMA=1),
        bind(LL.LlBf16DotprodDot, K=256, BS=64, VEC=2, FMA=0),
        bind(LL.LlBf16DotprodDot, K=101, BS=32, VEC=2, FMA=1),
        bind(LL.LlBf16SplitKDot, K=128, SPLIT_K=2, TILE_K=32, WARPS=2, DOT=HOP),
        bind(LL.LlBf16DotprodGemm, N=2, K=128, BS=64, VEC=2, FMA=1),
        bind(LL.LlBf16SplitKGemm, N=2, K=128, SPLIT_K=2, TILE_K=32, WARPS=2, DOT=HOP),
        bind(LL.SkinnyGemm, N=2, K=128, BS=32, VEC=2, FMA=1),
    ]
