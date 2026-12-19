"""`eager.EagerAttention`'s and `eager_backward.EagerAttentionBackward`'s rows on bf16 and f32 words in numpy, around
`softmax_reference.softmax_warp` and `softmax_backward_reference.softmax_backward` (`flash_reference.I`)."""
from __future__ import annotations

from operations.attention.flash_reference import I, head_scale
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
