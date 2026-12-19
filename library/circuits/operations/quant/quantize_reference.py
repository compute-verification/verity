"""`quantize.Quantize_v1` and `Dequantize_v1` on rows of words in numpy: the routines' arithmetic (`quantize`'s ``*_words``) with
each step its Boolean Definition evaluated on every row at once."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from verity.circuits.evaluation.bits import evaluate_words

from operations.quant import quantize as Q


@lru_cache(maxsize=None)
def _step(name: str):
    step = Q.leaves()[name]

    def run(*args):
        rows = [v for v in args if isinstance(v, np.ndarray) and v.ndim]
        if not rows:
            return int(evaluate_words(step, *(np.array([[int(v)]], np.uint64) for v in args))[0])
        n = len(rows[0])
        cols = [np.broadcast_to(np.asarray(v, dtype=object), (n,)).astype(np.uint64) for v in args]
        return evaluate_words(step, *cols).reshape(n).astype(object)
    return run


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


def quantize(x: np.ndarray, *, width: int, group_size: int, format: str, scaling: str, routine: str, scale_format: str = "f32",
             scale: np.ndarray | None = None):
    """x (M, width) bf16 words (f32 words under the triton and ds_mla routines) -> (q (M, width) bytes, scales (M, width/group_size) f32
    words or bytes); under scaling "given", ``scale`` (M,) f32 words -> q; under format "e2m1", ``scale`` (M,) the global
    scales' f32 words."""
    o, xs, G = NumpyOps(), _cols(np.atleast_2d(x)), group_size
    if scaling == "given":
        return _words(Q.static_words(o, xs, np.asarray(scale).astype(object), format, routine), np.uint8)
    if format == "e2m1":
        parts = [Q.nvfp4_words(o, xs[g * G:(g + 1) * G], np.asarray(scale).astype(object)) for g in range(width // G)]
        return _words([w for q, _ in parts for w in q], np.uint8), _words([sf for _, sf in parts], np.uint8)
    if routine in Q.ROW_ROUTINES:
        q, s = Q.token_words(o, xs, format)
        ss = [s]
    else:
        q, ss = [], []
        for g in range(width // G):
            qg, sg = Q.group_words(o, xs[g * G:(g + 1) * G], scaling, routine)
            q += qg
            ss.append(sg)
    s = _words(ss, np.uint32)
    if scale_format == "ue8m0":
        s = _step("byte")(s).astype(np.uint8)
    return _words(q, np.uint8), s


def dequantize(q: np.ndarray, scale: np.ndarray, *, width: int, group_size: int, format: str = "e4m3") -> np.ndarray:
    """q (M, width) e4m3 bytes, scale (M, width/group_size) f32 words -> (M, width) bf16 words."""
    return _words(Q.dequantize_words(NumpyOps(), _cols(np.atleast_2d(q)), _cols(np.atleast_2d(scale))), np.uint16)
