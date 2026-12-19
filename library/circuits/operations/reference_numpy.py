"""`reference`'s operations in numpy on words: bf16 as uint16, f32 as uint32, the operation's axis last."""
from __future__ import annotations

import numpy as np

from verity.circuits.ops import fp32 as F

from op_circuits.registry import ref_prims as W

np.seterr(all="ignore")

NAN = np.uint32(F.F32_NAN)


def _f(u) -> np.ndarray:
    return np.asarray(u, np.uint32).view(np.float32)


def _u(x) -> np.ndarray:
    return np.asarray(x, np.float32).view(np.uint32)


def _canonical(x) -> np.ndarray:
    """The word, with every NaN 0x7FC00000."""
    return np.where(np.isnan(np.asarray(x, np.float32)), NAN, _u(x))


def _apply(fn, *words) -> np.ndarray:
    return np.frompyfunc(fn, len(words), 1)(*[np.asarray(w, np.uint32) for w in words]).astype(np.uint32)


def add(a, b):
    """FADD, FMUL and FDIV keep the host's NaN word; the reference's FSUB and sqrt give 0x7FC00000."""
    return _u(_f(a) + _f(b))


def sub(a, b):
    return _canonical(_f(a) - _f(b))


def mul(a, b):
    return _u(_f(a) * _f(b))


def div(a, b):
    return _u(_f(a) / _f(b))


def sqrt(a):
    a = np.asarray(a, np.uint32)
    return np.where(a == 0x80000000, a, _canonical(np.sqrt(_f(a))))


def fma(a, b, c):
    return _apply(F.f32_fma_bits, a, b, c)


def exp(a):
    return _apply(W.f32_exp_rn_bits, a)


def tanh(a):
    return _apply(W.f32_tanh_rn_bits, a)


def maximum(a, b):
    """NaN if either is; else a where a >= b (so +-0 keeps a)."""
    fa, fb = _f(a), _f(b)
    return np.where(np.isnan(fa) | np.isnan(fb), NAN, np.where(fa >= fb, np.asarray(a, np.uint32), np.asarray(b, np.uint32)))


def const(x: float) -> np.uint32:
    return np.float32(x).view(np.uint32)


def widen(x, format: str) -> np.ndarray:
    return np.asarray(x, np.uint32) if format == "f32" else np.asarray(x, np.uint32) << 16


def narrow(y, format: str) -> np.ndarray:
    """RNE to bf16, NaN 0x7FC0; the identity for f32."""
    y = np.asarray(y, np.uint32)
    if format == "f32":
        return y
    r = ((y + 0x7FFF + (y >> 16 & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(_f(y)), np.uint16(F.BF16_NAN_TORCH), r)


def _sum(terms) -> np.ndarray:
    acc = np.zeros(terms.shape[:-1], np.uint32)
    for i in range(terms.shape[-1]):
        acc = add(acc, terms[..., i])
    return acc


def dot(x, weight):
    acc = np.zeros(np.broadcast_shapes(np.shape(x)[:-1], np.shape(weight)[:-1]), np.uint32)
    for k in range(np.shape(x)[-1]):
        acc = fma(np.asarray(x)[..., k], np.asarray(weight)[..., k], acc)
    return acc


def linear(x, weight, bias, format: str):
    """x (..., K), weight (..., N, K), bias (..., N) or None."""
    acc = dot(widen(x, format)[..., None, :], widen(weight, format))
    if bias is not None:
        acc = add(acc, widen(bias, format))
    return narrow(acc, format)


def _element(operation: str, x):
    if operation == "silu":
        return div(x, add(const(1.0), exp(sub(np.uint32(0), x))))
    x3 = mul(mul(x, x), x)
    inner = mul(const(0.7978845608028654), add(x, mul(const(0.044715), x3)))
    return mul(mul(x, const(0.5)), add(const(1.0), tanh(inner)))


def pointwise(operation: str, format: str, x, y=None):
    xf = widen(x, format)
    if operation == "add":
        return narrow(add(xf, widen(y, format)), format)
    if operation == "multiply":
        return narrow(mul(xf, widen(y, format)), format)
    if operation == "relu":
        return narrow(maximum(xf, const(0.0)), format)
    return narrow(_element(operation, xf), format)


def rms_norm(x, weight, epsilon, format: str):
    xf = widen(x, format)
    mean = div(_sum(mul(xf, xf)), const(float(xf.shape[-1])))
    rs = div(const(1.0), sqrt(add(mean, epsilon)))
    h = widen(narrow(mul(xf, rs[..., None]), format), format)
    return narrow(mul(widen(weight, format), h), format)


def layer_norm(x, weight, bias, epsilon, format: str):
    xf = widen(x, format)
    n = const(float(xf.shape[-1]))
    d = sub(xf, div(_sum(xf), n)[..., None])
    rstd = div(const(1.0), sqrt(add(div(_sum(mul(d, d)), n), epsilon)))
    return narrow(add(mul(mul(d, rstd[..., None]), widen(weight, format)), widen(bias, format)), format)


def softmax(x, format: str):
    xf = widen(x, format)
    m = xf[..., 0]
    for i in range(1, xf.shape[-1]):
        m = maximum(m, xf[..., i])
    e = exp(sub(xf, m[..., None]))
    return narrow(mul(e, div(const(1.0), _sum(e))[..., None]), format)


def rotary_embedding(x, cos, sin, format: str):
    """x (..., heads, D), cos and sin (..., D) shared by the heads."""
    xf, cf, sf = widen(x, format), widen(cos, format)[..., None, :], widen(sin, format)[..., None, :]
    R = xf.shape[-1] // 2

    def r(v):
        return widen(narrow(v, format), format)

    a = r(mul(xf, cf))
    p = r(mul(xf[..., R:], sf[..., :R]))
    q = r(mul(xf[..., :R], sf[..., R:]))
    return narrow(np.concatenate([sub(a[..., :R], p), add(a[..., R:], q)], axis=-1), format)


def attention(query, key, value, format: str, scale: str):
    """query (..., heads, D), key and value (..., T, kv_heads, D)."""
    heads, D = np.shape(query)[-2:]
    group = heads // np.shape(key)[-2]
    qf = widen(query, format)
    kf = np.repeat(widen(key, format), group, axis=-2)
    vf = np.repeat(widen(value, format), group, axis=-2)
    s = widen(narrow(dot(qf[..., None, :, :], kf), format), format)          # (..., T, heads)
    t = mul(s, const(float(D) ** -0.5)) if scale == "multiply" else div(s, const(float(D) ** 0.5))
    p = widen(softmax(np.swapaxes(narrow(t, format), -1, -2), format), format)  # (..., heads, T)
    return narrow(dot(p[..., :, None, :], np.moveaxis(vf, -3, -1)), format)


def embedding(token, table, format: str):
    """token (...,) int32 words, table (V, H)."""
    t = np.asarray(token, np.uint32).astype(np.int64)
    t = np.where(t >= 1 << 31, t - (1 << 32), t)
    ok = (t >= 0) & (t < np.shape(table)[0])
    rows = np.asarray(table)[np.where(ok, t, 0)]
    bad = np.uint16(0x7FFF) if format == "bf16" else NAN
    return np.where(ok[..., None], rows, bad)


def argmax(logits, format: str):
    """The first index whose value no later one strictly exceeds; a NaN never wins."""
    v = _f(widen(logits, format))
    best, at = v[..., 0], np.zeros(v.shape[:-1], np.uint32)
    for i in range(1, v.shape[-1]):
        gt = v[..., i] > best
        best, at = np.where(gt, v[..., i], best), np.where(gt, np.uint32(i), at)
    return at
