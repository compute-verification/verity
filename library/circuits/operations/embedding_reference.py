"""`embedding`'s references on words in numpy."""
from __future__ import annotations

import numpy as np

#: the word a token outside the whole table selects
FILL = 0x7FFF


def embedding(token: np.ndarray, table: np.ndarray, start: int | None = None) -> np.ndarray:
    """Row ``token - start`` of each ``table`` (N x rows x width bf16 words) for each i32 ``token`` (N): FILL in every column outside the
    whole table (``start`` None), +0 outside a rank's slice."""
    token = np.asarray(token, np.int64)
    token = np.where(token >= 1 << 31, token - (1 << 32), token)
    n, V, H = table.shape
    i = token - (start or 0)
    inside = (i >= 0) & (i < V)
    rows = table[np.arange(n), np.where(inside, i, 0)]
    return np.where(inside[:, None], rows, np.uint16(FILL if start is None else 0)).astype(np.uint16)


def position_mask(position, x: np.ndarray) -> np.ndarray:
    """``x`` with every word +0 in each row whose i64 ``position`` is 0."""
    first = np.asarray(position, np.uint64) == 0
    return np.where(first.reshape(first.shape + (1,) * (np.ndim(x) - first.ndim)), 0, x)


def draft_norm(position: int, embedding, previous, embedding_weight, previous_weight, eps: int, *, block: int, warps: int) -> np.ndarray:
    """One token of `DraftEmbeddingNorm_v1`: the masked embedding and the previous row, each normed with its own weight."""
    from operations.norm.rmsnorm_reference import rms_norm

    rows = ((position_mask(position, np.asarray(embedding)), embedding_weight), (previous, previous_weight))
    return np.concatenate([rms_norm("triton_block", block, x, w, eps, warps=warps) for x, w in rows])
