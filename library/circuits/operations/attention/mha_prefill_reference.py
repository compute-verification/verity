"""`mha_prefill.MultiHeadAttentionPrefill`'s reference on words: each kernel's steps over the scalar word functions of its f32
operations, as `mha_prefill`'s module docstring describes them, and with context vLLM's merge of the two partials
(`flash_reference.merge_attention_states`)."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.mufu import MufuEx2Ftz, MufuRcpFtz
from verity.circuits.ops.prims import F2fpBf16, HopperBF16WgmmaDot16
from verity.circuits.ops.scalar import F32Fmaxf

from operations.attention.flash_reference import math_routine, merge_attention_states
from operations.attention.mha_prefill import ACCS, FRAG, FTZ_KEYS, HALF, LN2, LOG2E, NEG_INF, NEG_MAX, ONE, emulated, scale_log2_bits
from operations.math import float_reference, libdevice_reference

#: the kernels' key tile
BN = 128

add, mul, fma, div = W.F32AddV2.evaluate, W.F32MulV2.evaluate, W.F32FmaV2.evaluate, W.F32DivV2.evaluate
add_ftz, sub_ftz, mul_ftz, fma_ftz = (W.F32AddFtzV2.evaluate, W.F32SubFtzV2.evaluate, W.F32MulFtzV2.evaluate,
                                      W.F32FmaFtzV2.evaluate)
fmnmx, fmaxf, ex2, rcp, bf16 = W.F32Max.evaluate, F32Fmaxf.evaluate, MufuEx2Ftz.evaluate, MufuRcpFtz.evaluate, F2fpBf16.evaluate
step = HopperBF16WgmmaDot16.evaluate
_lg2 = math_routine(libdevice_reference, "SpecialFunctionLog2F32")
_ex2_polynomial = math_routine(libdevice_reference, "Exp2F32", routine="polynomial")
_subtract = math_routine(float_reference, "SubtractF32", nan="gpu")


def _halves(acc: list[list]) -> list[int]:
    """Each half's ((a0 + a1) + (a2 + a3)) over the accumulators, an empty one +0."""
    return [add(add(x[0], x[1]), add(x[2], x[3])) for x in ([a[h] or 0 for a in acc] for h in range(2))]


def _accumulate(acc: list[list], p: list[int], accumulator) -> list[list]:
    for c, x in enumerate(p):
        a, h = acc[accumulator(c)], c % 2
        a[h] = x if a[h] is None else add(a[h], x)
    return acc


def _trtllm_tile(s: list[int], first: bool, m_prev: int, l_prev: int, sc: int):
    """(max, sum, P, the correction of O) after a tile's scores ``s``."""
    m = s[0]
    for x in s[1:]:
        m = fmnmx(m, x)
    if first or len(s) < BN:
        m = fmnmx(m, NEG_MAX)
    if not first:
        m = fmnmx(m_prev, m)
    minus = mul_ftz(m, sc ^ 0x80000000)
    p = [ex2((fma_ftz if c < FTZ_KEYS else fma)(x, sc, minus)) for c, x in enumerate(s)]
    lo, hi = _halves(_accumulate([[None, None] for _ in range(ACCS)], p, lambda c: (c // 2) % ACCS))
    total = add_ftz(0, add_ftz(lo, hi))
    if first:
        return m, total, p, None
    corr = ex2(mul_ftz(sub_ftz(m_prev, m), sc))
    return m, fma_ftz(corr, l_prev, total), p, corr


def _fa4_tile(s: list[int], mask, first: bool, m_prev: int, l_prev: int, sc: int):
    s = [x if bit else NEG_INF for x, bit in zip(s, mask)]
    m = NEG_INF if first else m_prev
    for x in s:
        m = fmaxf(m, x)
    safe = 0 if m == NEG_INF else m
    minus = mul(_subtract([0], [safe])[0], sc)
    p = [fma(x, sc, minus) for x in s]
    p = [_ex2_polynomial([x])[0] if emulated(c, BN) else ex2(x) for c, x in enumerate(p)]
    corr = None if first else ex2(mul(sc, _subtract([m_prev], [safe])[0]))
    seed = None if first else mul(l_prev, mul(corr, HALF))
    lo, hi = _halves(_accumulate([[seed, seed]] + [[None, None] for _ in range(ACCS - 1)], p, lambda c: c // FRAG))
    return m, add(lo, hi), p, corr


def _head(routine: str, q, k, v, mask, scale: float) -> tuple[list[int], int]:
    """One head's row over its keys: its output words and its lse."""
    sc = scale_log2_bits(scale)
    DV = len(v[0])
    m = l = o = None
    for lo in range(0, len(k), BN):
        keys, first = range(lo, min(len(k), lo + BN)), lo == 0
        s = []
        for j in keys:
            acc = 0
            for t in range(0, len(q), 16):
                acc = step(acc, *q[t:t + 16], *k[j][t:t + 16])
            s.append(acc)
        if routine == "trtllm":
            m, l, p, corr = _trtllm_tile(s, first, m, l, sc)
        else:
            m, l, p, corr = _fa4_tile(s, mask[lo:lo + BN], first, m, l, sc)
        pb = [bf16(x) for x in p] + [0] * (BN - len(keys))
        o = [0] * DV if first else [mul(x, corr) for x in o]
        for k0 in range(0, BN, 16):
            rows = [v[lo + k0 + j] if k0 + j < len(keys) else [0] * DV for j in range(16)]
            o = [step(o[d], *pb[k0:k0 + 16], *(r[d] for r in rows)) for d in range(DV)]
    if routine == "trtllm":
        inverse = rcp(l)
        scale_ln = W.f32_mul_bits(sc & 0x80000000 if sc & 0x7F800000 == 0 else sc, LN2)
        lse = mul(fma_ftz(LOG2E, mul_ftz(m, scale_ln), _lg2([add_ftz(l, 0)])[0]), LN2)
    else:
        bad = l & 0x7FFFFFFF == 0 or W.f32_is_nan(l)
        inverse = 0 if bad else div(ONE, l)
        lse = NEG_INF if bad else fma(int(np.float32(scale).view(np.uint32)), m, mul(_lg2([l])[0], LN2))
    return [bf16(mul(x, inverse)) for x in o], lse


def _heads(routine, q, k, v, mask, scale):
    rows = [_head(routine, q[h].tolist(), k[:, h].tolist(), v[:, h].tolist(), mask, scale) for h in range(q.shape[0])]
    return np.array([r[0] for r in rows], np.uint16), np.array([r[1] for r in rows], np.uint32)


def mha_prefill(routine: str, q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float, mask: np.ndarray | None = None,
                kc: np.ndarray | None = None, vc: np.ndarray | None = None, context: bool = False):
    """One query token, its rope parts joined: q [heads, D], k [keys, heads, D], v [keys, heads, value] bf16 words, ``mask``
    [context + keys] bits (flash_attention_4). Without context, (out [heads, value] bf16, lse [heads] f32 words in natural-log
    units); with ``context`` (``kc``, ``vc`` [c, heads, *], c >= 0), the merge of the heads over the context with those over
    the new keys, out alone."""
    C = 0 if kc is None else kc.shape[0]
    m = None if mask is None else np.asarray(mask, bool)
    suf = _heads(routine, q, k, v, None if m is None else m[C:], scale)
    if not context:
        return suf
    if C:
        pre = _heads(routine, q, kc, vc, None if m is None else m[:C], scale)
    else:
        pre = (np.zeros_like(suf[0]), np.full(q.shape[0], NEG_INF, np.uint32))
    return merge_attention_states(*pre, *suf)
