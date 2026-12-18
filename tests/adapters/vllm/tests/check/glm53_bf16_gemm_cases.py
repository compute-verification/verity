"""The shapes and token counts at which the bf16 GEMM evaluators' provenance records were captured on a GPU."""
from __future__ import annotations

from typing import NamedTuple

#: GLM-5.3's MLA at one TP8 rank: heads, the nope and rope query widths, the latent rank and the value width
NHL, QK_NOPE, QK_ROPE, KV_LORA, V_HEAD = 8, 192, 64, 512, 256
#: (name, K, N), NHL heads each
BMM = (("q_nope_absorb", QK_NOPE, KV_LORA), ("v_absorb", KV_LORA, V_HEAD))


class Model(NamedTuple):
    """One model's GEMMs at one TP8 rank: the gate's K (hidden) and N (routed experts), the router's M (every kernel its
    `dispatch_sm90` names, and past 16), and the (name, K, N) of its bf16-out linears, its f32-out GEMMs and its absorbs."""
    hidden: int
    experts: int
    router_m: tuple[int, ...]
    quick_router_m: tuple[int, ...]
    linear: tuple[tuple[str, int, int], ...]
    f32out: tuple[tuple[str, int, int], ...]
    bmm: tuple[tuple[str, int, int], ...]


#: GLM-5.3 (vocab 154880 / 8; the indexer's wk 128 + weights 32) and DeepSeek-V4-Pro (vocab 129280 / 8; the indexer's 64 heads; the
#: compressors' fused kv and score rows, 2 * coff * head dim: 2 * 2 * 512 at ratio 4, 2 * 512 at ratio 128, 2 * 2 * 128 the indexer's)
MODELS = {
    "glm53": Model(6144, 256, (1, 2, 3, 4, 5, 8, 9, 11, 12, 16, 17, 32, 128, 256), (1, 4, 5, 9, 17),
                   (("lm_head.shard", 6144, 154880 // 8), ("indexer.wk_weights_proj", 6144, 128 + 32)), (), BMM),
    "dsv4-pro": Model(7168, 384, (1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 16, 17, 32, 128, 256), (1, 3, 5, 6, 7, 17),
                      (("lm_head.shard", 7168, 129280 // 8), ("indexer.weights_proj", 7168, 64)),
                      (("compressor.kv_score.c4", 7168, 4 * 512), ("compressor.kv_score.c128", 7168, 2 * 512),
                       ("indexer.compressor.kv_score", 7168, 4 * 128)), ()),
}
LINEAR_M = (1, 4, 16, 128, 256)
