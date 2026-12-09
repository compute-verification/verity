"""A model of the TRT-LLM-gen sparse MLA decode kernel (flashinfer-cubin 0.6.18's fmhaSm100f HQk576 HV512 generation kernels) as
its threads run it, written from its SASS apart from `registry.sparse_mla_trtllm`: every key of every tile a CTA visits (masked
keys and tiles past the row included) and the merge's pads.  ``order`` is the scores' k order: the kernel's ``nope_rope``, or
``rope_nope`` (FA3's), a hypothesis the B300's words refute.  ``e4m3``: the QkvE4m3OBfloat16 kernels on the FP8 cache, words e4m3."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops.fp32 import f32_add_bits, f32_fma_bits, f32_mul_bits, ftz_bits
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32 as DOT8
from verity.circuits.ops.prims import F32ToE4m3Sat
from verity.circuits.ops.prims import HopperBF16WgmmaDot16 as DOT

from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import sparse_mla as M

SIGN, NEG_MAX, ONE = 1 << 31, 0xFF7FFFFF, 0x3F800000
#: 448.0 and log2(448) rounded to f32 (the SASS's FSEL immediates)
E4M3_MAX, LOG2_E4M3_MAX = 0x43E00000, 0x410CEAED


def _fmax_ftz(a: int, b: int) -> int:
    a, b = ftz_bits(a), ftz_bits(b)
    return a if P.f32_of(a) > P.f32_of(b) else b


def _fma_ftz(a: int, b: int, c: int) -> int:
    return ftz_bits(f32_fma_bits(ftz_bits(a), ftz_bits(b), ftz_bits(c)))


def _bf16(w: int) -> int:
    return P.f32_to_bf16_rn_bits(w, P.BF16_NAN_F2FP)


def _dot(acc: int, a: list[int], b: list[int], e4m3: bool = False) -> int:
    k, step = (32, DOT8) if e4m3 else (16, DOT)
    for j in range(0, len(a), k):
        acc = step.evaluate(acc, *a[j:j + k], *b[j:j + k])
    return acc


def _cta(q, kv, n: int, t0: int, t1: int, scale: int, DV: int, BN: int, order: str, e4m3: bool = False):
    """One CTA's tiles [t0, t1): (m, l, o) at its end, l the sum of its BN / 4 lanes."""
    m, lanes, o = NEG_MAX, [0] * (BN // 4), [0] * DV
    neg = scale ^ SIGN
    for t in range(t0, t1):
        s = []
        for k in range(t * BN, (t + 1) * BN):
            if k >= n:
                s.append(NEG_MAX)
                continue
            row = kv[k] if order == "nope_rope" else kv[k][DV:] + kv[k][:DV]
            s.append(_dot(0, row, q, e4m3))
        m_new = m
        for x in s:
            m_new = _fmax_ftz(m_new, x)
        m_use = 0 if m_new == NEG_MAX else m_new
        neg_ms = f32_fma_bits(m_use, neg, LOG2_E4M3_MAX) if e4m3 else f32_mul_bits(m_use, neg)
        p = [P.MufuEx2Ftz.evaluate((_fma_ftz if j % 32 < 8 else f32_fma_bits)(x, scale, neg_ms)) for j, x in enumerate(s)]
        corr = P.MufuEx2Ftz.evaluate(f32_mul_bits(f32_add_bits(m, ftz_bits(m_new) ^ SIGN), scale))
        for w in range(BN // 32):
            for r in range(8):
                acc = f32_fma_bits(corr, lanes[8 * w + r], p[32 * w + r])
                for j in (1, 2, 3):
                    acc = f32_add_bits(acc, p[32 * w + 8 * j + r])
                lanes[8 * w + r] = acc
        o = [f32_mul_bits(x, corr) for x in o]
        pb = [F32ToE4m3Sat.evaluate(x) if e4m3 else _bf16(x) for x in p]
        k, step = (32, DOT8) if e4m3 else (16, DOT)
        for k0 in range(0, BN, k):
            for d in range(DV):
                col = [kv[t * BN + k0 + j][d] if t * BN + k0 + j < n else 0 for j in range(k)]
                o[d] = step.evaluate(o[d], *pb[k0:k0 + k], *col)
        m = m_new
    tot = None
    for w in range(BN // 32):
        v = lanes[8 * w:8 * w + 8]
        a = f32_add_bits
        x = a(a(a(v[0], v[4]), a(v[2], v[6])), a(a(v[1], v[5]), a(v[3], v[7])))
        tot = x if tot is None else a(tot, x)
    return m, tot, o


def kernel_model(qn: list[int], qr: list[int], kv: list[list[int]], NS: int, scale_f: float = 0.0625, BN: int = 128,
                 order: str = "nope_rope", e4m3: bool = False, oscale_f: float = 1.0) -> list[int]:
    """The kernel's output words for one head over its row's n = len(kv) keys (rows [kv_c | k_pe]) under a launch's CTA bound NS;
    ``scale_f`` is bmm1 and ``oscale_f`` bmm2 (the e4m3 kernels' outputScale)."""
    DV, n = len(qn), len(kv)
    q = list(qn) + list(qr) if order == "nope_rope" else list(qr) + list(qn)
    scale = M.scale_log2_bits(scale_f)
    tiles = -(-n // BN)
    nctas = min(tiles, NS)
    per = -(-n // (BN * nctas))
    oscale = P.bits_of(np.float32(oscale_f))
    if NS == 1:
        _, l, o = _cta(q, kv, n, 0, tiles, scale, DV, BN, order, e4m3)
        inv = ftz_bits(P.MufuRcpFtz.evaluate(ftz_bits(l)))
        if e4m3:
            inv = ftz_bits(f32_mul_bits(inv, oscale))
        return [_bf16(f32_mul_bits(x, inv)) for x in o]
    parts = [_cta(q, kv, n, c * per, (c + 1) * per, scale, DV, BN, order, e4m3) for c in range(nctas)]
    f = ftz_bits(f32_mul_bits(P.MufuRcpFtz.evaluate(E4M3_MAX), oscale)) if e4m3 else ONE
    parts = [(m, l, [_bf16(f32_mul_bits(x, f) if e4m3 else x) for x in o]) for m, l, o in parts]
    m, l, acc = NEG_MAX, 0, [0] * DV
    for i in range(-(-nctas // 4) * 4):
        mi, li, oi = parts[min(i, nctas - 1)]
        if i < nctas:
            m_new = _fmax_ftz(mi, m)
            a = P.MufuEx2Ftz.evaluate(ftz_bits(f32_mul_bits(ftz_bits(f32_add_bits(m, ftz_bits(m_new) ^ SIGN)), scale)))
            b = P.MufuEx2Ftz.evaluate(ftz_bits(f32_mul_bits(ftz_bits(f32_add_bits(mi, ftz_bits(m_new) ^ SIGN)), scale)))
        else:
            m_new, a, b = m, ONE, 0
        l = _fma_ftz(a, l, ftz_bits(f32_mul_bits(li, b)))
        acc = [f32_fma_bits(x << 16, b, f32_mul_bits(y, a)) for x, y in zip(oi, acc)]
        m = m_new
    inv = P.MufuRcpFtz.evaluate(l)
    if e4m3:
        inv = ftz_bits(f32_mul_bits(inv, E4M3_MAX))
    return [_bf16(f32_mul_bits(x, inv)) for x in acc]
