"""`optimizer`'s reference in numpy on words (f32 uint32, bf16 uint16, f64 uint64), written from torch's kernels and host code:
every f32 NaN result 0x7FFFFFFF, every bf16 rounding F2FP's (NaN 0x7FFF), the host's scalars CPython's floats."""
from __future__ import annotations

import math

import numpy as np

from operations import reference_numpy as N
from operations.training.optimizer import ACCUMULATORS, EPS_1E6, LANES, THREADS, TILE, total_slots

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


def sgd_step(contraction: str, parameter, gradient, alpha):
    p, g, a = np.broadcast_arrays(*(np.asarray(x, U32) for x in (parameter, gradient, alpha)))
    return fma(a, g, p) if contraction == "fma" else add(p, mul(a, g))


def _f64(u: int) -> float:
    return float(np.array([u], np.uint64).view(np.float64)[0])


def _f32(x: float) -> tuple[int, bool]:
    """``Scalar::to<float>()``: round to nearest, refused for a finite value past FLT_MAX."""
    with np.errstate(over="ignore"):
        w = int(np.array([x], np.float64).astype(np.float32).view(U32)[0])
    refused = math.isfinite(x) and abs(x) > FLT_MAX and (w & 0x7FFFFFFF) == 0x7F800000
    return (0x7FC00000 if math.isnan(x) else w), refused


def adamw_step_scalars(learning_rate: int, beta1: int, beta2: int, eps: int, weight_decay: int, step: int):
    """`AdamWStepScalars_v1` on one set of words: (the seven f32 words, the incremented step, ok)."""
    lr, b1, b2, ep, wd = map(_f64, (learning_rate, beta1, beta2, eps, weight_decay))
    t = int(add(U32(step), ONE))
    tf = float(np.array([t], U32).view(np.float32)[0])
    ok = all(0.0 <= b < 1.0 for b in (b1, b2)) and math.isfinite(tf) and tf >= 1 and tf == int(tf)
    if not ok:
        return None, t, False
    bc1, bc2 = 1 - b1 ** tf, 1 - b2 ** tf
    if not (0.0 <= lr and 0.0 <= ep and 0.0 <= wd) or bc1 == 0:
        return None, t, False
    vals = [1 - lr * wd, 1 - b1, b2, 1 - b2, bc2 ** 0.5, ep, (lr / bc1) * -1]
    words, refused = zip(*(_f32(v) for v in vals))
    if wd == 0:
        words, refused = (0x3F800000,) + words[1:], (False,) + refused[1:]
    return list(words), t, not any(refused)


def sgd_step_scalar(learning_rate: int):
    """`SgdStepScalar_v1`: (f32(-lr), ok)."""
    lr = _f64(learning_rate)
    w, refused = _f32(-lr)
    return w, not lr < 0.0 and not refused


def _warp(v) -> np.ndarray:
    v = np.asarray(v, U32)
    while v.shape[-1] > 1:
        h = v.shape[-1] // 2
        v = add(v[..., :h], v[..., h:])
    return v[..., 0]


def _block_reduce_sum(v) -> np.ndarray:
    w = _warp(np.asarray(v, U32).reshape(-1, 32))
    return _warp(np.concatenate([w, np.zeros_like(w)]))


def _squares(xs) -> np.ndarray:
    acc = np.zeros(np.shape(xs)[1:], U32)
    for x in xs:
        acc = fma(x, x, acc)
    return acc


def tensor_norm(x) -> int:
    """`GradientNormClipTensor_v1`: one tensor's bf16 norm."""
    x = np.asarray(x, np.uint16).reshape(-1)
    n, vectorized = x.size, x.size % ACCUMULATORS == 0
    tiles = -(-n // TILE)
    xp = np.zeros(tiles * TILE, np.uint16)
    xp[:n] = x
    s = _squares(widen(xp).reshape(tiles, TILE // LANES, LANES).transpose(1, 0, 2))
    by = s.reshape(tiles, THREADS, ACCUMULATORS) if vectorized else s.reshape(tiles, ACCUMULATORS, THREADS).transpose(0, 2, 1)
    val = np.zeros((tiles, THREADS), U32)
    for i in range(ACCUMULATORS):
        val = add(val, by[..., i])
    partials = np.array([_block_reduce_sum(r) for r in val], U32)
    o = np.zeros(-(-tiles // THREADS) * THREADS, U32)
    o[:tiles] = partials
    t = np.zeros(THREADS, U32)
    for k in range(o.size // THREADS):
        t = add(t, o[k * THREADS:(k + 1) * THREADS])
    return int(bf16(sqrt(_block_reduce_sum(t))))


def total_norm(h) -> int:
    """`GradientNormClipTotal_v1`: the bf16 norm of the L bf16 norms h."""
    h = widen(np.asarray(h, np.uint16).reshape(-1))
    slots = total_slots(h.size)
    s = np.array([add(add(add(*[_squares(h[acc]) if acc else U32(0) for acc in accs[:2]]),
                          _squares(h[accs[2]]) if accs[2] else U32(0)),
                      _squares(h[accs[3]]) if accs[3] else U32(0)) for accs in slots], U32)
    while s.size > 1:
        s = add(s[:s.size // 2], s[s.size // 2:])
    return int(bf16(sqrt(s[0])))


def clip_coefficient(total: int, max_norm: int) -> int:
    """`GradientNormClipCoefficient_v1`."""
    a = bf16(add(widen(total), U32(EPS_1E6)))
    r = bf16(div(ONE, widen(a)))
    k, _ = _f32(_f64(max_norm))
    m = int(bf16(mul(widen(r), U32(k))))
    big = not (m >> 15) and 0x3F80 < (m & 0x7FFF) <= 0x7F80
    return 0x3F80 if big else m


def gradient_norm_clip(gradients, max_norm: int):
    """`GradientNormClip_v1`: (the total, each gradient times the coefficient in bf16)."""
    total = total_norm([tensor_norm(g) for g in gradients])
    c = widen(clip_coefficient(total, max_norm))
    return total, [bf16(mul(widen(g), c)) for g in gradients]
