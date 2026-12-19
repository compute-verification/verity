"""`gradient_clip`'s reference in numpy on words (f32 uint32, bf16 uint16, f64 uint64), written from torch's kernels: every
f32 NaN result 0x7FFFFFFF, every bf16 rounding F2FP's (NaN 0x7FFF)."""
from __future__ import annotations

import numpy as np

from operations.optimizer.adamw_reference import ONE, U32, to_f32, f64_value, add, bf16, div, fma, mul, sqrt, widen
from operations.optimizer.gradient_clip import ACCUMULATORS, EPS_1E6, LANES, THREADS, TILE, total_slots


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
    k, _ = to_f32(f64_value(max_norm))
    m = int(bf16(mul(widen(r), U32(k))))
    big = not (m >> 15) and 0x3F80 < (m & 0x7FFF) <= 0x7F80
    return 0x3F80 if big else m


def gradient_norm_clip(gradients, max_norm: int):
    """`GradientNormClip_v1`: (the total, each gradient times the coefficient in bf16)."""
    total = total_norm([tensor_norm(g) for g in gradients])
    c = widen(clip_coefficient(total, max_norm))
    return total, [bf16(mul(widen(g), c)) for g in gradients]
