"""`mha_prefill.MultiHeadAttentionPrefill`'s reference on words in numpy, at the kernels' tile of 128 keys: each head's row from
the CPU model of the two kernels (`op_circuits.numerics.blackwell_mha_model`), its lse, and with context vLLM's merge of the two partials."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops.fp32 import f32_mul_bits

LN2, NEG_INF = 0x3F317218, 0xFF800000
#: the kernels' key tile, the one the CPU model runs
BN = 128


def _head(routine: str, q, k, v, mask, scale: float, tables) -> tuple[np.ndarray, int]:
    from op_circuits.numerics import blackwell_mha_model as BM

    if routine == "trtllm":
        out, st = BM.trt_rows(q[None], k, v, [k.shape[0]], scale, tables)
        return out[0], f32_mul_bits(int(BM.trt_lse(st)[0]), LN2)
    out, st = BM.fa4_rows(q[None], k, v, [np.flatnonzero(mask)], scale, tables)
    return out[0], int(BM.fa4_lse(st, scale)[0])


def _heads(routine, q, k, v, mask, scale, tables):
    rows = [_head(routine, q[h], k[:, h], v[:, h], mask, scale, tables) for h in range(q.shape[0])]
    return np.stack([r[0] for r in rows]).astype(np.uint16), np.array([r[1] for r in rows], np.uint32)


def _merge(pre, pre_lse, suf, suf_lse) -> np.ndarray:
    from op_circuits.registry.merge_attn_states import MergeAttnStatesHead
    from verity.circuits.defs import bind
    from verity.circuits.evaluation.reference import evaluate

    merge = bind(MergeAttnStatesHead, D=pre.shape[1])
    return np.array([evaluate(merge, [int(x) for x in p], int(pl), [int(x) for x in s], int(sl))
                     for p, pl, s, sl in zip(pre, pre_lse, suf, suf_lse)], np.uint16)


def mha_prefill(routine: str, q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float, mask: np.ndarray | None = None,
                kc: np.ndarray | None = None, vc: np.ndarray | None = None, context: bool = False):
    """One query token, its rope parts joined: q [heads, D], k [keys, heads, D], v [keys, heads, value] bf16 words, ``mask``
    [context + keys] bits (flash_attention_4). Without context, (out [heads, value] bf16, lse [heads] f32 words in natural-log
    units); with ``context`` (``kc``, ``vc`` [c, heads, *], c >= 0), the merge of the heads over the context with those over
    the new keys, out alone."""
    from op_circuits.numerics.fa2_relation import tables

    t = tables()
    C = 0 if kc is None else kc.shape[0]
    m = None if mask is None else np.asarray(mask, bool)
    suf = _heads(routine, q, k, v, None if m is None else m[C:], scale, t)
    if not context:
        return suf
    if C:
        pre = _heads(routine, q, kc, vc, None if m is None else m[:C], scale, t)
    else:
        pre = (np.zeros_like(suf[0]), np.full(q.shape[0], NEG_INF, np.uint32))
    return _merge(*pre, *suf)
