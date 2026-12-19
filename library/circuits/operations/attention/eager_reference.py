"""`eager.EagerAttention`'s and `eager_backward.EagerAttentionBackward`'s rows on bf16 and f32 words in numpy: torch's
softmax kernels and the rows around them (`flash_reference.I`)."""
from __future__ import annotations


from operations.attention.flash_reference import I, NEG_INF, _head_value, head_scale

QNAN, BF16_MIN = 0x7FC00000, 0xFF7F


def _gt(a: int, b: int) -> bool:
    return bool(_head_value(a) > _head_value(b))


def _warp(xs, pad):
    p = 1 << (len(xs) - 1).bit_length()
    ws = min(p, 32)
    return [[xs[l + i * ws] if l + i * ws < len(xs) else pad for i in range(p // ws)] for l in range(ws)]


def _sum(lanes):
    s = []
    for e in lanes:
        acc = 0
        for x in e:
            acc = I.add(acc, x)
        s.append(acc)
    while len(s) > 1:
        h = len(s) // 2
        s = [I.add(s[l], s[l + h]) for l in range(h)]
    return s[0]


def softmax(xs):
    """torch's softmax_warp_forward on an f32 row."""
    el = _warp(list(xs), NEG_INF)
    m = []
    for e in el:
        x = e[0]
        for y in e[1:]:
            x = x if _gt(x, y) else y
        m.append(x)
    off = len(m) // 2
    while off:
        m = [m[l ^ off] if _gt(m[l ^ off], m[l]) else m[l] for l in range(len(m))]
        off //= 2
    ex = [I.exp([I.add(x, I.neg(m[l])) for x in e]) for l, e in enumerate(el)]
    total = _sum(ex)
    ws = len(el)
    return [QNAN if total & 0x7FFFFFFF == 0 else I.div(ex[j % ws][j // ws], total) for j in range(len(xs))]


def softmax_backward(g, y):
    """torch's softmax_warp_backward on an f32 row: I.fma(-y, sum(g y), g y)."""
    tmp = [I.mul(a, b) for a, b in zip(g, y)]
    total = _sum(_warp(tmp, 0))
    return [I.fma(I.neg(b), total, t) for b, t in zip(y, tmp)]


def softmax_row(s, n: int, D: int):
    """An eager row of bf16 scores seeing n keys: (y f32, p bf16)."""
    xs = [I.f32(I.bf16(I.add(I.f32(I.bf16(I.mul(I.f32(x), head_scale(D)))), I.f32(0 if n > j else BF16_MIN))))
          for j, x in enumerate(s)]
    y = softmax(xs)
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
