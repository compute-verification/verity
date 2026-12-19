"""`TopK_v1` in numpy: the top-K set of a row of f32 scores under its tie rule, as a mask, as ascending indices, a short row's
slots, and the check of a given order."""
from __future__ import annotations

import numpy as np

from operations.select import gather_reference as G

M32 = 0xFFFFFFFF
OUTS = ("mask", "row", "members", "short_row", "check")


def key(scores) -> np.ndarray:
    """The f32 words' order as unsigned keys: ~bits for a negative word, bits | 2^31 otherwise (-0 below +0, a positive NaN
    above +inf, a negative one below -inf)."""
    s = np.asarray(scores).astype(np.uint32)
    return np.where(s & np.uint32(0x80000000), ~s, s | np.uint32(0x80000000)).astype(np.uint32)


def ext(scores) -> np.ndarray:
    """The tie rule as one number per key, larger first: key descending, then index ascending."""
    N = np.shape(scores)[-1]
    return key(scores).astype(np.uint64) << np.uint64(32) | (np.uint64(M32) - np.arange(N, dtype=np.uint64))


def mask(scores, K: int, n=None) -> np.ndarray:
    """(..., N) f32 words -> (..., N) bits: the K keys first under the tie rule; with ``n`` (..., u32) among the first n only,
    every one of them when n <= K."""
    e = ext(scores)
    N = e.shape[-1]
    if n is not None:
        below = np.arange(N) < np.asarray(n, dtype=np.uint64)[..., None]
        e = np.where(below, e, np.uint64(0))
    top = np.argpartition(e.reshape(-1, N), N - K, axis=1)[:, N - K:]
    out = np.zeros((len(top), N), np.uint8)
    np.put_along_axis(out, top, 1, axis=1)
    out = out.reshape(e.shape)
    return out & below if n is not None else out


def row(scores, K: int) -> np.ndarray:
    """(..., N) f32 words -> (..., K) u32: the top-K set's indices, ascending."""
    return members(mask(scores, K), K)


def members(m, K: int) -> np.ndarray:
    """(..., N) bits, K of them set -> (..., K) u32: the set bits' indices, ascending."""
    m = np.asarray(m, dtype=np.uint8)
    N = m.shape[-1]
    idx = np.broadcast_to(np.arange(N, dtype=np.uint32)[:, None], (*m.shape, 1))
    return G.gather_rows(G.gather_settings(m, K), idx, size=N, k=K, network="butterfly")[..., 0]


def short_row(length, K: int) -> np.ndarray:
    """(...) i32 -> (..., K) u32: slot i holds i when i < length (signed), else -1."""
    n = np.asarray(length, dtype=np.uint32).view(np.int32).astype(np.int64)
    i = np.arange(K, dtype=np.int64)
    return np.where(i < n[..., None], i, M32).astype(np.uint32)


def check(scores, order, K: int) -> np.ndarray:
    """(..., N) f32 words, (..., K) u32 -> (...) bits: 1 when ``order`` is the top-K set in strictly ascending index order."""
    want = row(scores, K)
    return np.all(np.asarray(order, dtype=np.uint32) == want, axis=-1).astype(np.uint8)
