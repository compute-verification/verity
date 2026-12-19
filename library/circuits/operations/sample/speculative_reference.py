"""`speculative`'s reference in numpy: rows of words (uint16 bf16, uint32 f32 and i32, uint64 f64) with a leading batch axis."""
from __future__ import annotations

import numpy as np

from operations.sample.argmax_reference import argmax

M32 = 0xFFFFFFFF


def greedy(drafts: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`SpeculativeAccept_v1{mode=greedy, width=None}`: (verdicts, accepted, tokens), i32 words; target rows of bf16 logits
    are first reduced by `argmax`."""
    drafts = np.asarray(drafts, np.int64) & M32
    target = np.asarray(target)
    if target.dtype == np.uint16:
        target = argmax(target, "bf16", "skipped")
    target = target.astype(np.int64) & M32
    K = drafts.shape[-1]
    verdicts = np.cumprod(drafts == target[..., :K], axis=-1).astype(np.int64)
    accepted = verdicts.sum(axis=-1)
    live = np.concatenate([np.ones_like(verdicts[..., :1]), verdicts], axis=-1).astype(bool)
    return verdicts, accepted, np.where(live, target, M32)


def at_index(rows: np.ndarray, d: np.ndarray) -> np.ndarray:
    """x[d] of each f32 row (uint32 words), +0 for d outside 0..V-1."""
    d = np.asarray(d, np.int64) & M32
    V = rows.shape[-1]
    inside = d < V
    return np.where(inside, np.take_along_axis(rows, np.where(inside, d, 0)[..., None], -1)[..., 0], 0).astype(np.uint32)


def rejection(target: np.ndarray, uniforms: np.ndarray, drafts: np.ndarray, recovered: np.ndarray, bonus: np.ndarray) -> np.ndarray:
    """`SpeculativeAccept_v1{mode=rejection}`: the K + 1 i32 tokens; target K f32 words, or K rows read at the drafts."""
    target = np.asarray(target, np.uint32)
    if target.ndim == np.asarray(drafts).ndim + 1:
        target = at_index(target, drafts)
    p = target.view(np.float32).astype(np.float64)
    u = np.asarray(uniforms, np.uint64).view(np.float64)
    d = np.asarray(drafts, np.int64) & M32
    with np.errstate(invalid="ignore"):
        taken = (d >> 31 == 0) & (p >= u)
    rec = np.asarray(recovered, np.int64) & M32
    n, K = d.shape
    out = np.full((n, K + 1), M32, np.int64)
    rejected = np.zeros(n, bool)
    for j in range(K):
        out[:, j] = np.where(rejected, M32, np.where(taken[:, j], d[:, j], rec[:, j]))
        rejected |= ~taken[:, j]
    out[:, K] = np.where(rejected, M32, np.asarray(bonus, np.int64) & M32)
    return out


def recovered_token(target: np.ndarray, inverse_noise: np.ndarray, draft: np.ndarray) -> np.ndarray:
    """`SpeculativeRecoveredToken_v1`: the first index of the largest RN(target * inverse_noise), target +0 at the draft, a NaN
    first."""
    t = np.asarray(target, np.uint32).copy()
    d = np.asarray(draft, np.int64) & M32
    V = t.shape[-1]
    rows = np.nonzero(d < V)[0]
    t[rows, d[rows]] = 0
    with np.errstate(all="ignore"):
        s = t.view(np.float32) * np.asarray(inverse_noise, np.uint32).view(np.float32)
    return argmax(s.view(np.uint32), "f32", "selected")
