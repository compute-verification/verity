"""`rope_backward.RotaryEmbeddingBackward`'s reference on bf16 words in numpy, vectorised over rows."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import torch_kernels as TK


def rotary_embedding_backward(gradient, cos_sin) -> np.ndarray:
    """gradient (..., heads, width) and cos_sin (..., width) bf16 words, the cache row broadcast over the heads."""
    g, cs = np.asarray(gradient, np.uint16), np.asarray(cos_sin, np.uint16)[..., None, :]
    R = g.shape[-1] // 2
    c, s = np.concatenate([cs[..., :R]] * 2, -1), np.concatenate([cs[..., R:]] * 2, -1)
    a, b = TK.bf16_mul(g, c), TK.bf16_mul(g, s)
    out = TK.bf16_add(a, np.concatenate([b[..., R:], b[..., :R] ^ np.uint32(0x8000)], -1))
    return np.where(out == 0x8000, 0, out).astype(np.uint16)
