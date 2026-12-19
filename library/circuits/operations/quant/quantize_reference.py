"""`quantize.Quantize_v1` and `Dequantize_v1` on rows of words in numpy: the routines' arithmetic (`quantize`'s ``*_words``) with
each step the word function of its Boolean Definition, element by element over every row at once."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from verity.circuits.boolean.trace import word_of

from operations.quant import quantize as Q


@lru_cache(maxsize=None)
def _step(name: str):
    word = word_of(Q.leaves()[name])
    return np.frompyfunc(lambda *a: word.evaluate(*(int(v) for v in a)), len(word.signature()[0]), 1)


class NumpyOps:
    """`quantize.Ops` over columns: each value an object array of words, one a row."""

    def word(self, value: int, width: int = 32) -> int:
        return value

    def __getattr__(self, name: str):
        return _step(name)


def _cols(x: np.ndarray) -> list:
    return [x[:, e].astype(object) for e in range(x.shape[1])]


def _words(cols: list, dtype) -> np.ndarray:
    return np.stack([np.broadcast_to(np.asarray(c, dtype=object), cols[0].shape) for c in cols], axis=1).astype(dtype)


def quantize(x: np.ndarray, *, K: int, G: int, FORMAT: str, SCALE: str, ROUTINE: str, SCALE_OUT: str = "f32",
             scale: np.ndarray | None = None):
    """x (M, K) bf16 words (f32 words under the triton routine) -> (q (M, K) bytes, scales (M, K/G) f32 words or bytes); under
    SCALE "static", ``scale`` (M,) f32 words -> q; under FORMAT "e2m1", ``scale`` (M,) the global scales' f32 words."""
    o, xs = NumpyOps(), _cols(np.atleast_2d(x))
    if SCALE == "static":
        return _words(Q.static_words(o, xs, np.asarray(scale).astype(object), FORMAT, ROUTINE), np.uint8)
    if FORMAT == "e2m1":
        parts = [Q.nvfp4_words(o, xs[g * G:(g + 1) * G], np.asarray(scale).astype(object)) for g in range(K // G)]
        return _words([w for q, _ in parts for w in q], np.uint8), _words([sf for _, sf in parts], np.uint8)
    if ROUTINE == "token":
        q, s = Q.token_words(o, xs, FORMAT)
        ss = [s]
    else:
        q, ss = [], []
        for g in range(K // G):
            qg, sg = Q.group_words(o, xs[g * G:(g + 1) * G], SCALE, ROUTINE)
            q += qg
            ss.append(sg)
    s = _words(ss, np.uint32)
    if SCALE_OUT == "byte":
        s = _step("byte")(s).astype(np.uint8)
    return _words(q, np.uint8), s


def dequantize(q: np.ndarray, scale: np.ndarray, *, K: int, G: int, FORMAT: str = "e4m3") -> np.ndarray:
    """q (M, K) e4m3 bytes, scale (M, K/G) f32 words -> (M, K) bf16 words."""
    return _words(Q.dequantize_words(NumpyOps(), _cols(np.atleast_2d(q)), _cols(np.atleast_2d(scale))), np.uint16)
