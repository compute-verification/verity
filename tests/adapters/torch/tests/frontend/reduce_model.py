"""torch's CUDA `reduce_kernel` over a whole tensor in numpy, the model `FullReduce`'s words are held to."""
from __future__ import annotations

import numpy as np
from operations.math import arrays as A

from verity_torch.frontend.rules.training_reduce import ILP, reduce_config


def reduce_all(x, square: bool) -> int:
    """One output over the L contiguous f32 words x at an aligned pointer, before its projection, in the order
    `training_reduce.reduce_all` states."""
    x = np.asarray(x, np.uint32).reshape(-1)
    L = x.size
    vec, bw, ctas = reduce_config(L)
    T = bw * ctas
    t = np.arange(T)
    acc = np.zeros((ILP, T), np.uint32)

    def step(a, e):
        d = x[np.minimum(e, L - 1)]
        return np.where(e < L, A.fma(d, d, a) if square else A.add(a, d), a)

    if vec:
        for r in range(-(-(L // ILP) // T)):
            v = t + T * r
            for i in range(ILP):
                acc[i] = np.where(v < L // ILP, step(acc[i], ILP * v + i), acc[i])
        acc[0] = step(acc[0], L - L % ILP + t)
    else:
        for m in range(-(-L // bw)):
            acc[m % ILP] = step(acc[m % ILP], t + bw * m)
    s = A.add(A.add(A.add(acc[0], acc[1]), acc[2]), acc[3]).reshape(ctas, bw)
    while s.shape[1] > 1:
        s = A.add(s[:, :s.shape[1] // 2], s[:, s.shape[1] // 2:])
    p = s[:, 0]
    if ctas > 1:
        w = np.zeros(bw, np.uint32)
        for j in range(0, ctas, bw):
            k = min(bw, ctas - j)
            w[:k] = A.add(w[:k], p[j:j + k])
        while w.size > 1:
            w = A.add(w[:w.size // 2], w[w.size // 2:])
        p = w
    return int(p[0])


def sqrt(a) -> np.ndarray:
    """sqrt.rn.f32, a NaN 0x7FFFFFFF."""
    with np.errstate(all="ignore"):
        return A.canon(A.as_u32(np.sqrt(A.as_f32(np.asarray(a, np.uint32)))))


def vector_norm(h) -> tuple[int, int]:
    """``torch.linalg.vector_norm(h, 2)`` of contiguous bf16 words at an aligned pointer: (the f32, its bf16)."""
    f = sqrt(np.uint32(reduce_all(A.f32(np.asarray(h, np.uint16).reshape(-1)), square=True))).reshape(-1)
    return int(f[0]), int(A.bf16(f)[0])
