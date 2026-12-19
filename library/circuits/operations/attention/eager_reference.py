"""`eager.EagerAttention`'s and `eager_backward.EagerAttentionBackward`'s reference on bf16 and f32 words in numpy: the rows
around `softmax_reference.softmax_warp` and `softmax_backward_reference.softmax_backward` (`flash_reference.I`), the bmm's
`matmul_reference.matmul`."""
from __future__ import annotations

import numpy as np

from operations.attention.flash_reference import I, head_scale
from operations.linear.matmul import TRAINING_STEP
from operations.linear.matmul_reference import matmul
from operations.softmax_backward_reference import softmax_backward
from operations.softmax_reference import softmax_warp

BF16_MIN = 0xFF7F


def softmax_row(s, n: int, D: int):
    """An eager row of bf16 scores seeing n keys: (y f32, p bf16)."""
    xs = [I.f32(I.bf16(I.add(I.f32(I.bf16(I.mul(I.f32(x), head_scale(D)))), I.f32(0 if n > j else BF16_MIN))))
          for j, x in enumerate(s)]
    y = softmax_warp(xs)
    return y, [I.bf16(x) for x in y]


def softmax_row_backward(dp, y, D: int):
    """The score's gradient (bf16) of an eager row from dP (bf16) and the saved row y."""
    return [I.bf16(I.mul(I.f32(I.bf16(x)), head_scale(D))) for x in softmax_backward([I.f32(d) for d in dp], y)]


def head_sum(g):
    """The bf16 sum of a KV head's query heads' gradients (rows of g), four f32 accumulators."""
    out = []
    for i in range(len(g[0])):
        acc = [0] * 4
        for r in range(len(g)):
            acc[r % 4] = I.add(acc[r % 4], I.f32(g[r][i]))
        out.append(I.bf16(I.add(I.add(I.add(acc[0], acc[1]), acc[2]), acc[3])))
    return out


def bmm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each row of x [m, depth] against the rows of w [width, depth], bf16 words: [m, width] bf16 words."""
    return matmul(x, w, depth=x.shape[1], width=w.shape[0], step=TRAINING_STEP, routine="tiled", output="bf16")


def eager_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, n) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q [keys, heads, D], k and v [keys, kv_heads, D] bf16 words, row i seeing n[i] keys: (o [keys, heads, D] bf16, y
    [keys, heads, keys] f32, p [keys, heads, keys] bf16)."""
    N, NH, D = q.shape
    R = NH // k.shape[1]
    o, y, p = np.zeros((N, NH, D), np.uint16), np.zeros((N, NH, N), np.uint32), np.zeros((N, NH, N), np.uint16)
    for h in range(NH):
        s = bmm(q[:, h], k[:, h // R])
        for i in range(N):
            y[i, h], p[i, h] = softmax_row(s[i].tolist(), int(n[i]), D)
        o[:, h] = bmm(p[:, h], v[:, h // R].T)
    return o, y, p


def eager_attention_backward(do, q, k, v, y, p) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """dO and q [keys, heads, D], k and v [keys, kv_heads, D], the forward's y and p: (dq [keys, heads, D], dk and dv
    [keys, kv_heads, D]) bf16 words."""
    N, NH, D = q.shape
    KVH = k.shape[1]
    R = NH // KVH
    dq, dk, dv = (np.zeros((N, NH, D), np.uint16) for _ in range(3))
    for h in range(NH):
        dp = bmm(do[:, h], v[:, h // R])
        ds = np.array([softmax_row_backward(dp[i].tolist(), y[i, h].tolist(), D) for i in range(N)], np.uint16)
        dv[:, h] = bmm(p[:, h].T, do[:, h].T)
        dq[:, h] = bmm(ds, k[:, h // R].T)
        dk[:, h] = bmm(ds.T, q[:, h].T)
    if R == 1:
        return dq, dk, dv
    sums = [np.array([[head_sum(g[i, c * R:(c + 1) * R].tolist()) for c in range(KVH)] for i in range(N)], np.uint16)
            for g in (dk, dv)]
    return dq, *sums
