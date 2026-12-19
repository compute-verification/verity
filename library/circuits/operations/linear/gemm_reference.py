"""`gemm.MatrixMultiply`'s reference in numpy: rows of x (M, K) against w (N, K), words in and words out."""
from __future__ import annotations

import numpy as np

from verity.circuits.boolean.trace import word_of
from verity.circuits.kernels import tc as CK
from verity.circuits.silicon import fp32 as S32

from operations.linear import gemm as G

U32 = np.uint32
#: `fma.rn.f32`'s NaN (`fp.f32_fma`'s)
FMA_NAN = 0x7FC00000


def _f(u):
    return np.asarray(u, U32).view(np.float32)


def _u(f):
    return np.asarray(f, np.float32).view(U32)


def add(a, b):
    """`F32Add_v1`: RN, subnormals kept, x86's NaN words."""
    with np.errstate(all="ignore"):
        return _u(_f(a) + _f(b))


def mul(a, b):
    with np.errstate(all="ignore"):
        return _u(_f(a) * _f(b))


_fma_finite = np.frompyfunc(lambda a, b, c: S32.fma(int(a), int(b), int(c)), 3, 1)


def fma(a, b, c):
    """`fma.rn.f32`: a * b + c rounded once; a NaN result `FMA_NAN`."""
    a, b, c = np.broadcast_arrays(np.asarray(a, U32), np.asarray(b, U32), np.asarray(c, U32))
    special = np.zeros(a.shape, bool)
    for v in (a, b, c):
        special |= (v & U32(0x7F800000)) == U32(0x7F800000)
    out = np.zeros(a.shape, U32)
    fin = ~special
    if fin.any():
        out[fin] = _fma_finite(a[fin], b[fin], c[fin]).astype(np.int64).astype(U32)
    if special.any():
        with np.errstate(all="ignore"):
            r = (_f(a[special]).astype(np.float64) * _f(b[special]) + _f(c[special])).astype(np.float32)
        out[special] = np.where(np.isnan(r), U32(FMA_NAN), _u(r))
    return out


def widen(h):
    return np.asarray(h, np.uint16).astype(U32) << 16


def bf16(u):
    """`F2fpBf16_v1`: RNE, every NaN 0x7FFF."""
    return CK.f2fp_bf16_batch(np.asarray(u, U32))[0]


def bf16_add(a, b):
    """aten's bf16 add: the widened words' f32 sum, RNE, NaN 0x7FC0."""
    return CK.f32_to_bf16_rn_batch(add(widen(a), widen(b)))[0]


def _tf32(u):
    """f32 words rounded RNE to TF32's 19 bits (a NaN kept a NaN)."""
    u = np.asarray(u, U32).astype(np.int64)
    high = u >> 13
    nonfinite = (u & 0x7F800000) == 0x7F800000
    return np.where(nonfinite, high | ((u & 0x7FFFFF) != 0), ((u + 0xFFF + (high & 1)) & 0xFFFFFFFF) >> 13)


def step(DOT, acc, a, b):
    """One DOT step on every coordinate: acc (...), a and b (..., k) operand words."""
    model = word_of(DOT).silicon
    shape = np.shape(acc)
    a, b = np.broadcast_arrays(a, b)
    k = a.shape[-1]
    if model.dtype == "tf32":
        a, b = _tf32(a), _tf32(b)
    r, _ = CK.group_sum_total_batch(model, np.asarray(acc, U32).reshape(-1), a.reshape(-1, k), b.reshape(-1, k))
    return r.reshape(shape)


def chain(DOT, x, w):
    """The DOT chain from +0 over K, x and w padded with +0 words to whole steps: f32 words (M, N)."""
    k = G._step_width(DOT)
    pad = -x.shape[1] % k
    x, w = (np.pad(a, ((0, 0), (0, pad))) for a in (x, w))
    acc = np.zeros((x.shape[0], w.shape[0]), U32)
    for s in range(0, x.shape[1], k):
        acc = step(DOT, acc, x[:, None, s:s + k], w[None, :, s:s + k])
    return acc


def _chunks(K, SCHEDULE):
    """Each chunk's columns of K, -1 a +0 word."""
    if len(SCHEDULE) == 3:
        return [np.arange(lo, hi) for lo, hi in G.split_bounds(K, SCHEDULE[1])]
    out = []
    for lo, hi in G.aligned_bounds(K, SCHEDULE[1], SCHEDULE[3]):
        r, z = G.residue_first(lo, hi, SCHEDULE[4])
        out.append(np.concatenate([np.arange(lo, lo + r), np.full(z, -1), np.arange(lo + r, hi)]))
    return out


def _take(a, cols):
    return np.where(cols >= 0, a[:, np.maximum(cols, 0)], 0).astype(a.dtype)


def _ordered_sum(parts):
    out = np.zeros(np.shape(parts[0]), U32)
    for p in parts:
        out = add(out, p)
    return out


def _accumulate(x, w, K, DOT, SCHEDULE):
    """The routine's words before OUT's rounding: (y, whether y still takes it)."""
    kind = G._kind(SCHEDULE)
    if kind == "tile":
        return chain(DOT, x, w), True
    if kind == "splitk":
        parts = [chain(DOT, _take(x, c), _take(w, c)) for c in _chunks(K, SCHEDULE)]
        if SCHEDULE[2] == "none":
            out = None
            for p in parts:
                out = bf16(p if out is None else add(p, widen(out)))
            return out, False
        if SCHEDULE[2] == "bf16":
            parts = [widen(bf16(p)) for p in parts]
        acc = parts[0]
        for p in parts[1:]:
            acc = add(acc, p)
        return acc, True
    if kind == "lanes":
        _, lanes, vec, math = SCHEDULE
        xf, wf = widen(x), widen(w)
        chains = []
        for ks in G.lane_order(K, lanes, vec):
            acc = np.zeros((x.shape[0], w.shape[0]), U32)
            for k in ks:
                a, b = xf[:, None, k], wf[None, :, k]
                acc = fma(a, b, acc) if math == "fma" else add(acc, mul(a, b))
            chains.append(acc)
        warp = min(lanes, G.WARP)
        sums = []
        for j in range(lanes // warp):
            vals = chains[warp * j:warp * (j + 1)]
            o = warp // 2
            while o:
                vals = [add(vals[i], vals[i + o]) for i in range(o)]
                o //= 2
            sums.append(vals[0])
        return _ordered_sum(sums), True
    _, s, tile_k, warps = SCHEDULE
    tiles, blocks = K // tile_k, tile_k // 16
    ranks = []
    for z in range(s):
        parts = []
        for j in range(warps):
            cols = np.concatenate([np.arange(16) + tile_k * t + 16 * (j + warps * ki)
                                   for t in range(z, tiles, s) for ki in range(blocks // warps)])
            parts.append(chain(DOT, x[:, cols], w[:, cols]))
        ranks.append(_ordered_sum(parts))
    return _ordered_sum(ranks), True


def matrix_multiply(x, w, b=None, *, K, N, DOT, SCHEDULE, OUT, BIAS=False, B=None):
    """`MatrixMultiply_v1` at these statics of every row of x (M, K) against w (N, K), b (N,): words (M, N). With B, x is
    (B, M, K), w (B, N, K) and b (B, N), each member its own."""
    if B is not None:
        return np.stack([matrix_multiply(x[i], w[i], None if b is None else b[i], K=K, N=N, DOT=DOT, SCHEDULE=SCHEDULE,
                                         OUT=OUT, BIAS=BIAS) for i in range(B)])
    why = G._refuse(dict(K=K, N=N, B=None, DOT=DOT, SCHEDULE=SCHEDULE, OUT=OUT, BIAS=BIAS))
    if why:
        raise ValueError(why)
    x, w = np.atleast_2d(x), np.asarray(w)
    y, rounds = _accumulate(x, w, K, DOT, SCHEDULE)
    if rounds and OUT == "bf16":
        y = bf16(y)
    return bf16_add(y, np.asarray(b, np.uint16)[None, :]) if BIAS else y
