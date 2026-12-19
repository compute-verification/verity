"""`embedding_backward.TokenEmbeddingBackward`'s reference on words in numpy."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import derived_rows as DR

PARTIAL, CHUNK = 10, 32
NAN = 0x7FFFFFFF


def _add(a, b) -> np.ndarray:
    with np.errstate(all="ignore"):
        s = DR.as_u32(DR.as_f32(np.asarray(a, np.uint32)) + DR.as_f32(np.asarray(b, np.uint32)))
    return np.where(((s & 0x7F800000) == 0x7F800000) & ((s & 0x007FFFFF) != 0), np.uint32(NAN), s)


def gradient(token: np.ndarray, gradient: np.ndarray, rows: int, routine: str) -> np.ndarray:
    """The (rows, width) gradient of a table from the (tokens,) u32 ids ``token`` and the (tokens, width) ``gradient`` words,
    uint16 (bf16) or uint32 (f32), in ``routine``'s order; an id at or above ``rows`` adds nothing."""
    token, g = np.asarray(token, np.uint32).reshape(-1), np.asarray(gradient)
    if g.dtype == np.uint16:
        wide, store = DR.bf16_to_f32_words, DR.f2fp_bf16
    else:
        wide, store = (lambda x: np.asarray(x, np.uint32)), (lambda x: np.asarray(x, np.uint32))
    out = np.zeros((rows, g.shape[1]), g.dtype)
    for v in range(rows):
        if routine == "feature_kernel":
            for a in range(0, len(token), CHUNK):
                peers = a + np.flatnonzero(token[a:a + CHUNK] == v)
                if len(peers):
                    s = wide(g[peers[0]])
                    for i in peers[1:]:
                        s = _add(s, wide(g[i]))
                    out[v] = store(_add(wide(out[v]), wide(store(s))))
        else:
            seg = np.flatnonzero(token == v)
            total = np.zeros(g.shape[1], np.uint32)
            for a in range(0, len(seg), PARTIAL):
                p = np.zeros(g.shape[1], np.uint32)
                for i in seg[a:a + PARTIAL]:
                    p = _add(p, wide(g[i]))
                total = _add(total, p)
            out[v] = store(total)
    return out
