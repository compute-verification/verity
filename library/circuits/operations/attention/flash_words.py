"""FlashAttention's forward on words, one query row against its keys: the online softmax over blocks of ``BN`` keys visited
last to first, each block's scores a chain of k16 steps, its probabilities' lane sums and its P V product; then
``out = bf16(o * inverse(sum))``.

    AttnBlock_v1{D, NVIS, FIRST}                  one block at BN = 64 on the Ampere step
    AttnBlock_v3{D, NVIS, FIRST, BN}              the same at a block of BN keys
    AttnBlock_v2{D, NVIS, FIRST, BN, DOT}         on the k16 step DOT
    AttnBlock_v5{D, NVIS, FIRST, BN, DOT, CHECK}  CHECK: the rescale reads the guarded running max (the kernel's Check_inf)
    AttentionHead_v1{T, D} / _v3{.., BN} / _v2{.., BN, DOT, INV}      a row over T keys, its blocks Calls of the block
    AttentionHead_v18{T, D, BN, DOT, INV, MASKED_FROM}                the first visited block written out and padded only
                                                                      where read; blocks from MASKED_FROM run Check_inf
    Attention_v1 / _v3 / _v2 / _v18{.., NH, KVH}  grouped-query heads: head h reads key-value head h // (NH / KVH)

``NVIS`` is a block's visible keys; a masked key adds nothing. ``INV`` is the epilogue's inverse of the row sum (`Fa2InvSum`,
`Fa3InvSum`).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.ops import gemm
from verity.circuits.ops.fp32 import (
    F32AddFtz,
    F32FmaFtz,
    F32FmaSubFtz,
    F32Max,
    F32MulFtz,
    F32SubFtz,
    GuardNegInfZero,
    bits_of,
    f32_is_nan,
)
from verity.circuits.ops.mufu import Fa2InvSum, MufuEx2Ftz, MufuRcpFtz
from verity.circuits.ops.prims import ZERO32, AmpereBF16TcDot16, F2fpBf16, const
from verity.circuits.refs import Affine, Coll, Explicit, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.linear.matmul_words import DotBf16
from operations.math.words import BF16, F32
from operations.unregistered import composite, primitive

__all__ = ["BN", "KBLOCK_M", "Attention", "AttentionHead", "AttentionHeadV2", "AttentionHeadV3", "AttentionHeadV18", "AttentionV2",
           "AttentionV3", "AttentionV18", "AttnBlock", "AttnBlockV2", "AttnBlockV3", "AttnBlockV5", "Fa3InvSum", "fa2_kblock_n",
           "fa2_masked_from", "scale_log2_bits"]

#: FA2's kBlockN at head dim 128, and its tile's query rows at every head dim
BN, KBLOCK_M = 64, 64
ZERO16 = const(16, 0)
A16 = Array(16, BF16)


def fa2_kblock_n(D: int) -> int:
    """kBlockN of the FA2 kernel vLLM launches at head dim ``D`` (`run_mha_fwd_splitkv_align`)."""
    return 128 if D <= 64 else 64


def fa2_masked_from(seqlen_k: int, seqlen_q: int, row: int, BN: int, causal: bool) -> int:
    """The lowest key block FA2's splitkv kernel runs with Check_inf for query row ``row`` of ``seqlen_q`` rows over
    ``seqlen_k`` keys, `AttentionHead_v18`'s ``MASKED_FROM``: a causal launch masks from its tile's last block,
    ``min(blocks, ceil((the tile's end + seqlen_k - seqlen_q) / BN))``, back over the tile's masking steps; a non-causal
    launch guards its first visited block only."""
    if not 0 <= row < seqlen_q <= seqlen_k or BN < 1:
        raise ValueError(f"FA2 row {row} of {seqlen_q} query rows over {seqlen_k} keys (BN {BN})")
    blocks = -(-seqlen_k // BN)
    if not causal:
        if seqlen_q != 1:
            raise ValueError(f"FA2: a non-causal launch has one query row per sequence, not {seqlen_q}")
        return blocks - 1
    last = min(blocks, -(-((row // KBLOCK_M + 1) * KBLOCK_M + seqlen_k - seqlen_q) // BN))
    return max(0, last - (-(-KBLOCK_M // BN) + 1))


def scale_log2_bits(D: int) -> int:
    """``float(D^-1/2) * M_LOG2E`` in double, narrowed to f32."""
    return bits_of(np.float32(float(np.float32(D ** -0.5)) * 1.4426950408889634))


@primitive("Fa3InvSum", 1, [("sum", F32)], F32, conformance="exact-model-tested", tables=(("rcp", "library"),))
def Fa3InvSum(s: int) -> int:
    """FA3's ``(sum == 0 || sum != sum) ? 0 : 1 / sum`` under fast math: 0, or MUFU.RCP of the sum."""
    return 0 if s & 0x7FFFFFFF == 0 or f32_is_nan(s) else MufuRcpFtz.evaluate(s)


def _block(B, S, q, k, v, m_prev, l_prev, o_prev, dot, step, check=True, read_pads_only=False) -> Coll:
    D, NVIS, FIRST, keys = S.D, S.NVIS, S.FIRST, S.BN
    s = [B.call(dot, q, k[c]) for c in range(NVIS)]
    bmax = s[0]
    for c in range(1, NVIS):
        bmax = B.call(F32Max, bmax, s[c])
    m_new = bmax if FIRST else B.call(F32Max, m_prev, bmax)
    m_use = B.call(GuardNegInfZero, m_new)
    scale_log2 = B.call(const(32, scale_log2_bits(D)))
    if not FIRST:
        scores_scale = B.call(MufuEx2Ftz, B.call(F32MulFtz, B.call(F32SubFtz, m_prev, m_use if check else m_new), scale_log2))
    max_scaled = B.call(F32MulFtz, m_use, scale_log2)
    p = [B.call(MufuEx2Ftz, B.call(F32FmaSubFtz, s[c], scale_log2, max_scaled)) for c in range(NVIS)]
    lanes = []
    for lane in range(4):
        cols = [c for c in range(NVIS) if (c % 8) // 2 == lane]
        acc = p[cols[0]] if cols else B.call(ZERO32)
        if not FIRST:  # the block's first add is contracted with the rescale
            acc = B.call(F32FmaFtz, scores_scale, l_prev[lane], acc)
        for c in cols[1:]:
            acc = B.call(F32AddFtz, acc, p[c])
        lanes.append(acc)
    pb = [B.call(F2fpBf16, x) for x in p]
    zero16 = B.call(ZERO16) if (NVIS % 16 if read_pads_only else NVIS < keys) else None
    o = [B.call(ZERO32) for _ in range(D)] if FIRST else [B.call(F32MulFtz, o_prev[d], scores_scale) for d in range(D)]
    for k0 in range(0, min(NVIS, keys), 16):
        prow = Coll(A16, concat([(pb[k0 + j] if k0 + j < NVIS else zero16).refs for j in range(16)]))
        vblk = v[k0:k0 + 16]
        columns = strided_view(vblk, 0, 16, 1, D, 16 * D) if isinstance(vblk.refs, Affine) else \
            Explicit(tuple(vblk.refs[j * D + d] for d in range(D) for j in range(16)))
        o = list(B.batch(step, array_of(o), prow, Coll(Array(D, A16), columns), axes=(0, None, 0)))
    return tuple_of(m_new, array_of(lanes), array_of(o))


def _block_signature(S, keys=None):
    rows = Array(keys or S.BN, Array(S.D, BF16))
    return ((("q", Array(S.D, BF16)), ("k", rows), ("v", rows), ("m_prev", F32), ("l_prev", Array(4, F32)),
             ("o_prev", Array(S.D, F32))), Tuple(F32, Array(4, F32), Array(S.D, F32)))


def _with_keys(S, keys: int) -> SimpleNamespace:
    return SimpleNamespace(D=S.D, NVIS=S.NVIS, FIRST=S.FIRST, BN=keys)


@composite("AttnBlock", 1, ["D", "NVIS", "FIRST"], lambda S: _block_signature(S, BN), conformance="exact-model-tested")
def AttnBlock(B, S, q, k, v, m_prev, l_prev, o_prev):
    return _block(B, _with_keys(S, BN), q, k, v, m_prev, l_prev, o_prev, bind(DotBf16, K=S.D), AmpereBF16TcDot16)


@composite("AttnBlock", 3, ["D", "NVIS", "FIRST", "BN"], _block_signature, conformance="exact-model-tested")
def AttnBlockV3(B, S, q, k, v, m_prev, l_prev, o_prev):
    if S.BN % 16 or not 1 <= S.NVIS <= S.BN:
        raise ValueError(f"AttnBlock_v3: BN={S.BN} must be a multiple of 16 and 1 <= NVIS={S.NVIS} <= BN")
    return _block(B, S, q, k, v, m_prev, l_prev, o_prev, bind(DotBf16, K=S.D), AmpereBF16TcDot16)


@composite("AttnBlock", 2, ["D", "NVIS", "FIRST", "BN", "DOT"], _block_signature, conformance="exact-model-tested")
def AttnBlockV2(B, S, q, k, v, m_prev, l_prev, o_prev):
    return _block(B, S, q, k, v, m_prev, l_prev, o_prev, bind(gemm.DotBf16, K=S.D, DOT=S.DOT), S.DOT)


@composite("AttnBlock", 5, ["D", "NVIS", "FIRST", "BN", "DOT", "CHECK"], _block_signature)
def AttnBlockV5(B, S, q, k, v, m_prev, l_prev, o_prev):
    if S.FIRST and not S.CHECK:
        raise ValueError("AttnBlock_v5: the first iteration runs Check_inf (FIRST needs CHECK)")
    return _block(B, S, q, k, v, m_prev, l_prev, o_prev, bind(gemm.DotBf16, K=S.D, DOT=S.DOT), S.DOT, S.CHECK)


def _zero_row(B, D: int) -> Coll:
    return Coll(Array(D, BF16), concat([B.call(ZERO16).refs] * D))


def _epilogue(B, state, inverse) -> Coll:
    lanes, o = state[1], state[2]
    total = B.call(F32AddFtz, B.call(F32AddFtz, lanes[0], lanes[2]), B.call(F32AddFtz, lanes[1], lanes[3]))
    return B.batch(F2fpBf16, B.batch(F32MulFtz, o, B.call(inverse, total), axes=(0, None)), axes=(0,))


def _head(B, S, q, k, v, keys: int, block, inverse) -> Coll:
    """Each block a Call of ``block(visible, first)``; a short block's rows padded with zero rows to ``keys``."""
    T, D = S.T, S.D
    blocks = -(-T // keys)
    state = zero_row = None
    for b in reversed(range(blocks)):
        lo, hi = b * keys, min(T, (b + 1) * keys)
        kb, vb = k[lo:hi], v[lo:hi]
        if hi - lo < keys:
            zero_row = zero_row or _zero_row(B, D)
            pad = [zero_row.refs] * (keys - (hi - lo))
            kb = Coll(Array(keys, Array(D, BF16)), concat([kb.refs, *pad]))
            vb = Coll(Array(keys, Array(D, BF16)), concat([vb.refs, *pad]))
        if b == blocks - 1:
            z = B.call(ZERO32)
            state = (z, Coll(Array(4, F32), concat([z.refs] * 4)), Coll(Array(D, F32), concat([z.refs] * D)))
        state = B.call(block(hi - lo, b == blocks - 1), q, kb, vb, state[0], state[1], state[2])
    return _epilogue(B, state, inverse)


def _head_signature(S):
    rows = Array(S.T, Array(S.D, BF16))
    return (("q", Array(S.D, BF16)), ("k", rows), ("v", rows)), Array(S.D, BF16)


@composite("AttentionHead", 1, ["T", "D"], _head_signature, conformance="exact-model-tested")
def AttentionHead(B, S, q, k, v):
    return _head(B, S, q, k, v, BN, lambda visible, first: bind(AttnBlock, D=S.D, NVIS=visible, FIRST=first), Fa2InvSum)


@composite("AttentionHead", 3, ["T", "D", "BN"], _head_signature, conformance="exact-model-tested")
def AttentionHeadV3(B, S, q, k, v):
    return _head(B, S, q, k, v, S.BN,
                 lambda visible, first: bind(AttnBlockV3, D=S.D, NVIS=visible, FIRST=first, BN=S.BN), Fa2InvSum)


@composite("AttentionHead", 2, ["T", "D", "BN", "DOT", "INV"], _head_signature, conformance="exact-model-tested")
def AttentionHeadV2(B, S, q, k, v):
    return _head(B, S, q, k, v, S.BN,
                 lambda visible, first: bind(AttnBlockV2, D=S.D, NVIS=visible, FIRST=first, BN=S.BN, DOT=S.DOT), S.INV)


@composite("AttentionHead", 18, ["T", "D", "BN", "DOT", "INV", "MASKED_FROM"], _head_signature)
def AttentionHeadV18(B, S, q, k, v):
    T, D, keys = S.T, S.D, S.BN
    blocks = -(-T // keys)
    if not 0 <= S.MASKED_FROM <= blocks - 1:
        raise ValueError(f"AttentionHead_v18: MASKED_FROM {S.MASKED_FROM} outside blocks 0..{blocks - 1}")
    dot = bind(gemm.DotBf16, K=D, DOT=S.DOT)
    state = None
    for b in reversed(range(blocks)):
        lo, hi = b * keys, min(T, (b + 1) * keys)
        kb, vb = k[lo:hi], v[lo:hi]
        visible = hi - lo
        if visible % 16:  # the last k16 step's rows past the visible keys meet P's zero words
            vb = Coll(Array(visible + -visible % 16, Array(D, BF16)), concat([vb.refs] + [_zero_row(B, D).refs] * (-visible % 16)))
        if b == blocks - 1:  # a Call would pass a first block a state it ignores, so its steps are written here
            first = SimpleNamespace(D=D, NVIS=visible, FIRST=True, BN=keys)
            state = _block(B, first, q, kb, vb, None, None, None, dot, S.DOT, read_pads_only=True)
        else:
            block = bind(AttnBlockV5, D=D, NVIS=visible, FIRST=False, BN=keys, DOT=S.DOT, CHECK=b >= S.MASKED_FROM)
            state = B.call(block, q, kb, vb, state[0], state[1], state[2])
    return _epilogue(B, state, S.INV)


def _grouped(B, S, q, kc, vc, head) -> Coll:
    T, NH, KVH, D = S.T, S.NH, S.KVH, S.D
    group = NH // KVH
    outs = []
    for g in range(KVH):
        kg = Coll(Array(T, Array(D, BF16)), strided_view(kc, g * D, D, KVH * D, 1, T * D))
        vg = Coll(Array(T, Array(D, BF16)), strided_view(vc, g * D, D, KVH * D, 1, T * D))
        outs.append(B.batch(head, q[g * group:(g + 1) * group], kg, vg, axes=(0, None, None)))
    return Coll(Array(NH, Array(D, BF16)), concat([o.refs for o in outs]))


def _signature(S):
    cache = Array(S.T, Array(S.KVH, Array(S.D, BF16)))
    heads = Array(S.NH, Array(S.D, BF16))
    return (("q", heads), ("kc", cache), ("vc", cache)), heads


@composite("Attention", 1, ["T", "NH", "KVH", "D"], _signature, conformance="exact-model-tested")
def Attention(B, S, q, kc, vc):
    return _grouped(B, S, q, kc, vc, bind(AttentionHead, T=S.T, D=S.D))


@composite("Attention", 3, ["T", "NH", "KVH", "D", "BN"], _signature, conformance="exact-model-tested")
def AttentionV3(B, S, q, kc, vc):
    return _grouped(B, S, q, kc, vc, bind(AttentionHeadV3, T=S.T, D=S.D, BN=S.BN))


@composite("Attention", 2, ["T", "NH", "KVH", "D", "BN", "DOT", "INV"], _signature, conformance="exact-model-tested")
def AttentionV2(B, S, q, kc, vc):
    return _grouped(B, S, q, kc, vc, bind(AttentionHeadV2, T=S.T, D=S.D, BN=S.BN, DOT=S.DOT, INV=S.INV))


@composite("Attention", 18, ["T", "NH", "KVH", "D", "BN", "DOT", "INV", "MASKED_FROM"], _signature)
def AttentionV18(B, S, q, kc, vc):
    return _grouped(B, S, q, kc, vc, bind(AttentionHeadV18, T=S.T, D=S.D, BN=S.BN, DOT=S.DOT, INV=S.INV,
                                         MASKED_FROM=S.MASKED_FROM))
