"""`adamw`'s reference in numpy on words (f32 uint32, bf16 uint16, f64 uint64), written from torch's kernels and host code:
every f32 NaN result 0x7FFFFFFF, every bf16 rounding F2FP's (NaN 0x7FFF), the host's scalars CPython's floats; its f32
helpers serve `sgd_reference` and `gradient_clip_reference` too."""
from __future__ import annotations

import math

import numpy as np

from operations import reference_numpy as N

U32 = np.uint32
NAN = U32(0x7FFFFFFF)
ONE = U32(0x3F800000)
FLT_MAX = float(np.finfo(np.float32).max)


def canon(u) -> np.ndarray:
    u = np.asarray(u, U32)
    return np.where((u & U32(0x7FFFFFFF)) > U32(0x7F800000), NAN, u)


def _canonical(op):
    return lambda *a: canon(op(*np.broadcast_arrays(*(np.asarray(x, U32) for x in a))))


def _fma(a, b, c):
    return np.asarray(N.fma(*(np.atleast_1d(x) for x in (a, b, c))), U32).reshape(np.shape(a))


add, sub, mul, div, fma = (_canonical(f) for f in (N.add, N.sub, N.mul, N.div, _fma))


def sqrt(a):
    return canon(N.sqrt(a))


def bf16(u) -> np.ndarray:
    u = np.asarray(u, U32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where((u & 0x7FFFFFFF) > 0x7F800000, np.uint16(0x7FFF), r)


def widen(h) -> np.ndarray:
    return np.asarray(h, U32) << U32(16)


def lerp(m, g, w, contraction: str):
    d = sub(g, m)
    om = sub(ONE, w)
    small = (np.asarray(w, U32) & U32(0x7FFFFFFF)) < U32(0x3F000000)
    if contraction == "fma":
        return np.where(small, fma(w, d, m), fma(d ^ U32(0x80000000), om, g))
    return np.where(small, add(m, mul(w, d)), sub(g, mul(d, om)))


def adamw_step(contraction: str, copy: str | None, parameter, gradient, first_moment, second_moment, scalars):
    """`AdamWStep_v1` on rows: scalars' last axis is `SCALARS`, broadcast over the rows' last axis."""
    p, g, m, v = (np.asarray(x, U32) for x in (parameter, gradient, first_moment, second_moment))
    a, w, b2, c2, s2, e, st = (np.asarray(scalars, U32)[..., i:i + 1] for i in range(7))
    p1 = mul(p, a)
    m1 = lerp(m, g, w, contraction)
    v1 = mul(v, b2)
    one = c2 == ONE
    v2 = fma(np.where(one, g, c2), np.where(one, g, mul(g, g)), v1)
    p2 = fma(st, div(m1, add(div(sqrt(v2), s2), e)), p1)
    return (p2, m1, v2) + ((bf16(p2),) if copy == "bf16" else ())


def f64_value(u: int) -> float:
    return float(np.array([u], np.uint64).view(np.float64)[0])


def to_f32(x: float) -> tuple[int, bool]:
    """``Scalar::to<float>()``: round to nearest, refused for a finite value past FLT_MAX."""
    with np.errstate(over="ignore"):
        w = int(np.array([x], np.float64).astype(np.float32).view(U32)[0])
    refused = math.isfinite(x) and abs(x) > FLT_MAX and (w & 0x7FFFFFFF) == 0x7F800000
    return (0x7FC00000 if math.isnan(x) else w), refused


def adamw_step_scalars(learning_rate: int, beta1: int, beta2: int, eps: int, weight_decay: int, step: int):
    """`AdamWStepScalars_v1` on one set of words: (the seven f32 words, the incremented step, ok)."""
    lr, b1, b2, ep, wd = map(f64_value, (learning_rate, beta1, beta2, eps, weight_decay))
    t = int(add(U32(step), ONE))
    tf = float(np.array([t], U32).view(np.float32)[0])
    ok = all(0.0 <= b < 1.0 for b in (b1, b2)) and math.isfinite(tf) and tf >= 1 and tf == int(tf)
    if not ok:
        return None, t, False
    bc1, bc2 = 1 - b1 ** tf, 1 - b2 ** tf
    if not (0.0 <= lr and 0.0 <= ep and 0.0 <= wd) or bc1 == 0:
        return None, t, False
    vals = [1 - lr * wd, 1 - b1, b2, 1 - b2, bc2 ** 0.5, ep, (lr / bc1) * -1]
    words, refused = zip(*(to_f32(v) for v in vals))
    if wd == 0:
        words, refused = (0x3F800000,) + words[1:], (False,) + refused[1:]
    return list(words), t, not any(refused)
