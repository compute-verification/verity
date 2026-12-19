"""f32 and bf16 arithmetic on numpy arrays of words, for the references.

Two NaN conventions: the ``*_rn`` functions give the host's NaN words (`fma_rn` 0x7FC00000), the plain ones (`add`, `mul`, `div`,
`fma`) the GPU's 0x7FFFFFFF for every NaN result. The MUFU functions read the library's tables (`verity.circuits.ops.mufu.table`)."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import mufu
from verity.circuits.ops.fp32 import F32_NAN


U32 = np.uint32
GPU_NAN = 0x7FFFFFFF


def as_u32(x: np.ndarray) -> np.ndarray:
    """f32 array -> u32 encodings (bitcast)."""
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def as_f32(u: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(u, dtype=np.uint32).view(np.float32)


def bf16_to_f32_words(w: np.ndarray) -> np.ndarray:
    """bf16 words -> f32 words (exact widening, `Bf16ToF32_v1`)."""
    return np.asarray(w, dtype=np.uint16).astype(np.uint32) << 16


def f2fp_bf16(u: np.ndarray) -> np.ndarray:
    """`F2fpBf16_v1` on f32 words: RNE, canonical NaN 0x7FFF."""
    u = np.asarray(u, dtype=np.uint32)
    nan = ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    r[nan] = 0x7FFF
    return r


def ftz(u: np.ndarray) -> np.ndarray:
    """Flush subnormal f32 encodings to signed zero."""
    u = np.asarray(u, dtype=np.uint32)
    sub = ((u & 0x7F800000) == 0) & ((u & 0x007FFFFF) != 0)
    return np.where(sub, u & 0x80000000, u)


def _f32_binop(a: np.ndarray, b: np.ndarray, op) -> np.ndarray:
    return as_u32(op(as_f32(a), as_f32(b)))


def add_rn(a, b):
    return _f32_binop(a, b, np.add)


def mul_rn(a, b):
    return _f32_binop(a, b, np.multiply)


def _round_to_odd64(s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """s (f64) already = RN64(x), e = x - s exactly (f64).  Returns the f64 round-to-odd of x."""
    si = s.view(np.int64)
    inexact = (e != 0) & np.isfinite(s)
    even = (si & 1) == 0
    move = inexact & even
    # step s one ulp toward x (the direction of e): on the sign-magnitude float grid, +inf-ward is
    # magnitude+1 for positives and magnitude-1 for negatives (s == +-0 with e != 0 cannot happen:
    # the rounded sum of a 48-bit f32 product and an f32 addend is never below the f64 subnormal range).
    toward_pos = e > 0
    neg_s = (si >> 63) != 0
    delta = np.where(toward_pos != neg_s, np.int64(1), np.int64(-1))  # in magnitude space
    sign = si & np.int64(-(1 << 63))
    mag = (si & np.int64((1 << 63) - 1)) + np.where(move, delta, np.int64(0))
    out = np.where(move, sign | mag, si)
    return out.view(np.float64)


def fma_rn(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """`F32Fma_v1` vectorised: RN32(a * b + c) on f32 word arrays."""
    a, b, c = np.broadcast_arrays(np.asarray(a, U32), np.asarray(b, U32), np.asarray(c, U32))
    af, bf, cf = (as_f32(x).astype(np.float64) for x in (a, b, c))
    p = af * bf  # exact
    # TwoSum (Knuth): s + e == p + c exactly, for any magnitudes
    s = p + cf
    bp = s - p
    e = (p - (s - bp)) + (cf - bp)
    v = _round_to_odd64(s, e)
    out = as_u32(v.astype(np.float32))
    # IEEE exact-zero sign: RN64/RN32 of f64 keeps the correct signed zero except the exact-cancellation
    # case, where f64 addition already yields +0 (matches f32_fma_bits: exact cancellation -> +0), and the
    # all-zero-addends case, where the f64 sum sign is the IEEE one.  NaN canonicalisation:
    nan = ((out & 0x7F800000) == 0x7F800000) & ((out & 0x007FFFFF) != 0)
    out = np.where(nan, U32(F32_NAN), out)
    return out


def fma_ftz(a, b, c):
    """`F32FmaFtz_v1`: ftz(RN(ftz(a)*ftz(b) + ftz(c)))."""
    return ftz(fma_rn(ftz(a), ftz(b), ftz(c)))


def mufu_ex2_ftz(x: np.ndarray, table: np.ndarray | None = None) -> np.ndarray:
    """`MufuEx2Ftz_v1` (`ex2.approx.ftz.f32`) on f32 words: table T[j] with the fixed-point reduction rule."""
    T = mufu.table("ex2") if table is None else table
    x = np.asarray(x, dtype=np.uint32)
    ax = x & 0x7FFFFFFF
    e = (ax >> 23).astype(np.int64)
    neg = (x >> 31).astype(bool)
    mant = ((ax & 0x7FFFFF) | 0x800000).astype(np.int64)
    unb = e - 127
    sh_l = np.clip(unb, 0, 63)
    # K = floor(|x| 2^23): mant < 2^24, so every right shift of 24 or more is 0 and |x| < 2^-23 reads T[0] = 1.0
    # at n = 0 for either sign.  The exhaustive sm_89 verification (all 2^32 inputs,
    # 0 mismatches) ran the model on the device, where the shift clamps; a host C shift by >= 64 wraps mod 64
    sh_r = np.clip(-unb, 0, 24)
    K = np.where(unb >= 0, mant << sh_l, mant >> sh_r)
    frac_zero = (K & 0x7FFFFF) == 0
    fixed = np.where(~neg, K, np.where(frac_zero, -K, -K - 1))
    n = fixed >> 23  # arithmetic
    j = (fixed & 0x7FFFFF).astype(np.int64)
    t = T[j].astype(np.int64)
    re = ((t >> 23) & 0xFF) + n
    out = np.where(re >= 255, np.uint32(0x7F800000),
                   np.where(re <= 0, np.uint32(0),
                            ((re.astype(np.int64) << 23) | (t & 0x7FFFFF)).astype(np.uint32)))
    # specials, in the C order
    out = np.where(e == 0, np.uint32(0x3F800000), out)  # ftz: +-0 / subnormal -> 1.0
    out = np.where((unb >= 30) & (e != 255), np.where(neg, np.uint32(0), np.uint32(0x7F800000)), out)
    inf = (e == 255) & ((ax & 0x7FFFFF) == 0)
    nan = (e == 255) & ((ax & 0x7FFFFF) != 0)
    out = np.where(inf, np.where(neg, np.uint32(0), np.uint32(0x7F800000)), out)
    out = np.where(nan, np.uint32(0x7FFFFFFF), out)
    return out


def mufu_rcp_core(x: np.ndarray, R: np.ndarray) -> np.ndarray:
    """`rcp.approx.ftz.f32` bit rule."""
    x = np.asarray(x, dtype=np.uint32)
    s = x & 0x80000000
    ax = x & 0x7FFFFFFF
    e = (ax >> 23).astype(np.int64)
    r = R[(ax & 0x7FFFFF).astype(np.int64)].astype(np.int64)
    re = ((r >> 23) & 0xFF) - (e - 127)
    out = np.where(re <= 0, s,
                   np.where(re >= 0xFF, s | 0x7F800000,
                            (s.astype(np.int64) | (re << 23) | (r & 0x7FFFFF)).astype(np.uint32)))
    out = np.where(e == 0, s | np.uint32(0x7F800000), out)
    inf = (e == 255) & ((ax & 0x7FFFFF) == 0)
    nan = (e == 255) & ((ax & 0x7FFFFF) != 0)
    out = np.where(inf, s, out)
    out = np.where(nan, np.uint32(0x7FFFFFFF), out)
    return out.astype(np.uint32)


def canon(u) -> np.ndarray:
    u = np.asarray(u, U32)
    nan = ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)
    return np.where(nan, U32(GPU_NAN), u)


def _op(f, *xs) -> np.ndarray:
    with np.errstate(all="ignore"):
        return canon(as_u32(f(*(as_f32(np.asarray(x, U32)) for x in np.broadcast_arrays(*xs)))))


def add(a, b):
    return _op(np.add, a, b)


def mul(a, b):
    return _op(np.multiply, a, b)


def div(a, b):
    return _op(np.divide, a, b)


def fma(a, b, c):
    a, b, c = np.broadcast_arrays(np.asarray(a, U32), np.asarray(b, U32), np.asarray(c, U32))
    return canon(fma_rn(a, b, c))


def neg(a):
    return np.asarray(a, U32) ^ U32(0x80000000)


def gt(a, b) -> np.ndarray:
    with np.errstate(all="ignore"):
        return as_f32(np.asarray(a, U32)) > as_f32(np.asarray(b, U32))


def f32(h) -> np.ndarray:
    return bf16_to_f32_words(h)


def bf16(u) -> np.ndarray:
    return f2fp_bf16(np.asarray(u, U32))


def bf16_mul(a, b):
    return bf16(mul(f32(a), f32(b)))


def bf16_add(a, b):
    return bf16(add(f32(a), f32(b)))


def is_nan(u) -> np.ndarray:
    u = np.asarray(u, U32)
    return ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)


def fmaxf(a, b) -> np.ndarray:
    """``fmaxf`` (`F32Fmaxf_v1`): the larger, +0 over -0; a NaN operand yields the other, two NaNs 0x7FFFFFFF."""
    a, b = np.broadcast_arrays(np.asarray(a, U32), np.asarray(b, U32))
    na, nb = is_nan(a), is_nan(b)
    m = np.where(gt(a, b), a, b)
    m = np.where(((a | b) & U32(0x7FFFFFFF)) == 0, a & b, m)
    m = np.where(na, b, np.where(nb, a, m))
    return np.where(na & nb, U32(GPU_NAN), m)


def max_combine(a, b) -> np.ndarray:
    """`Max`'s ``a < b ? b : a``."""
    return np.where(gt(b, a), np.asarray(b, U32), np.asarray(a, U32))


def warp_reduce(v, op) -> np.ndarray:
    """``cuda_utils::WarpReduce``'s value at lane 0 over the last axis (32): ``s_l = op(s_l, s_{l+h})`` for h = 16 .. 1."""
    v = np.asarray(v, U32)
    while v.shape[-1] > 1:
        h = v.shape[-1] // 2
        v = op(v[..., :h], v[..., h:])
    return v[..., 0]

