"""`embedding.TokenEmbedding`'s reference on words in numpy."""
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
