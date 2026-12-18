"""DeepSeek sparse attention as vLLM d9105ea80 launches it: the sparse MLA kernels' geometry, the decode threshold, the
indexer's logits budget and a long row's key class, which the compiler, replay and the tracer read alike."""
from __future__ import annotations

from op_circuits.numerics import flashmla_twin

from verity_vllm.dispatch.dispatch import dispatch, pinned

#: vLLM's sparse_mla_top_k: the keys a sparse MLA row reads, the indexer's top-k (the page table's width)
TOPK = 2048

#: the pinned statics of FA3's sparse MLA, FlashMLA's sparse fp8 decode and TRT-LLM-gen's sparse MLA on the bf16 and the fp8 cache
SPARSE_MLA_FA3 = pinned(dispatch("sm_90", "attention.sparse_mla", "bf16", "default"))
SPARSE_MLA_FLASHMLA = pinned(dispatch("sm_90", "attention.sparse_mla", "fp8_kv", "default"))
SPARSE_MLA_TRTLLM = pinned(dispatch("sm_103", "attention.sparse_mla", "bf16", "default"))
SPARSE_MLA_TRTLLM_FP8 = pinned(dispatch("sm_103", "attention.sparse_mla", "fp8_kv", "default"))
#: the pinned statics of TRT-LLM-gen's ragged MHA, the dense prefill
DENSE_PREFILL_TRTLLM = pinned(dispatch("sm_103", "attention.dense_prefill", "bf16", "default"))

#: FA3's sparse MLA launch geometry by (rope, latent) width: kBlockN and the epilogue at hdim 64 / hdimv 512 (`registry.sparse_mla`)
FA3_SPARSE_GEOMETRY = {(SPARSE_MLA_FA3["DR"], SPARSE_MLA_FA3["DV"]): {k: SPARSE_MLA_FA3[k] for k in ("BN", "DOT", "INV")}}

#: `FlashAttnMLASparseMetadataBuilder`'s decode threshold by query heads per rank, and its default (vLLM d9105ea80
#: flashattn_mla_sparse.py:149; a speculative config only raises it): a call of more query rows is a prefill
DECODE_THRESHOLD, DECODE_THRESHOLD_DEFAULT = {16: 128, 32: 128, 64: 256, 128: 256}, 256

#: the score of a key past a long row's own (`long_row_keys`): its `dsa_topk.topk_key` is 0, the least, and a real key it ties
#: with has the lower index, so every real key precedes it and the top-TOPK set of a row of at least TOPK keys never holds one
PAD_SCORE = 0xFFFFFFFF


def long_row_keys(n: int, topk: int) -> int:
    """The class a row of n > topk keys is selected over: n rounded up to a multiple of topk, so a request's rows past TOPK share
    one specialization of the mask form per class (each of its Definitions' bodies grows with its N) at under TOPK keys more a
    row.  The keys past n score `PAD_SCORE` and their history rows are zero: no output of the concentrator reads one."""
    return -(-int(n) // int(topk)) * int(topk)


#: vLLM's indexer logits budget in f32 words: `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (envs.py:60, 512 by default) MiB, which
#: `split_indexer_prefill_chunks` (indexer.py:180) holds each launch's rows × keys to
MAX_LOGITS_MB = 512
MAX_LOGITS = MAX_LOGITS_MB * 1024 * 1024 // 4

#: the NoPE values one f32 scale of its row quantizes (kernels.py `_fused_norm_rope_kernel`: four tiles of the 512)
DS_MLA_TILE = 128
#: flashmla_sparse.py: below this many query heads a rank the cache takes every sparse row of a step in one mixed batch (from it
#: on a prefill upconverts the cache to bf16), its query padded to the decode kernel's 64 heads, the planner's h_q
MIN_HEADS_FOR_BF16_PREFILL, FP8_PADDED_HEADS = 32, 64

#: FlashMLA's sparse fp8 decode by (rope, latent) width: the NoPE values a scale, the rows a block and its k16 step
FLASHMLA_FP8_GEOMETRY = {(SPARSE_MLA_FLASHMLA["DR"], SPARSE_MLA_FLASHMLA["DN"]): {k: SPARSE_MLA_FLASHMLA[k] for k in ("QT", "BN", "DOT")}}


def decode_splits(tokens: int, topk: int, num_sms: int, block: int) -> tuple[int, ...]:
    """SPLITS of each row of a FlashMLA fp8 call of `tokens` sparse rows (`_forward_fp8_kv_mixed_batch`): the planner cuts one
    request of `topk` cache rows over num_sms / tokens / (FP8_PADDED_HEADS / 64) partitions (`get_mla_metadata` with
    `num_q_tokens_per_head_k = tokens * FP8_PADDED_HEADS`), in blocks of `block` rows."""
    metas, ns = flashmla_twin.sched_meta([topk], topk=topk, parts=flashmla_twin.num_sm_parts(FP8_PADDED_HEADS, s_q=tokens,
                                                                                         num_sms=num_sms), block_size_n=block)
    return flashmla_twin.request_splits(metas, ns, 0, topk // block)
