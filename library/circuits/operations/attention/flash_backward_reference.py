"""`flash_backward.FlashAttentionBackward`'s reference on bf16 and f32 words in numpy: each kernel's steps on the word
operations (`flash_reference.I`), row by row."""
from __future__ import annotations

import numpy as np

from operations.attention.flash_reference import I, NEG_INF, LOG2E, head_dot, head_scale, head_scale_log2


def row_sum(do, o, lse):
    """(dPsum, ms): a row's threads' FMUL-then-FFMA chains over their dims and the butterfly, and guard(lse) log2 e."""
    D = len(do)
    Wd = 64 if D % 64 == 0 else 32
    x = []
    for t in range(Wd // 8):
        dims = [page * Wd + 8 * t + e for page in range(D // Wd) for e in range(8)]
        order = (dims[1], dims[0], *dims[2:])
        acc = I.mul(I.f32(do[order[0]]), I.f32(o[order[0]]))
        for d in order[1:]:
            acc = I.fma(I.f32(do[d]), I.f32(o[d]), acc)
        x.append(acc)
    while len(x) > 1:
        h = len(x) // 2
        x = [I.add(x[t], x[t + h]) for t in range(h)]
    return x[0], I.mul(I.guard(lse), LOG2E)


def _steps(acc, a, b):
    for s in range(0, len(a), 16):
        acc = [I.step(acc[d], *a[s:s + 16], *[b[s + j][d] for j in range(16)]) for d in range(len(acc))]
    return acc


def backward_row(q, k, v, do, dpsum: int, ms: int, visible: int):
    """A query row against a key tile it sees ``visible`` keys of: (P, dS) in bf16 and its dQ part (f32)."""
    L, BN = head_scale_log2(len(q)), len(k)
    masked = I.ex2([I.add(NEG_INF, I.neg(ms))])[0]
    p = I.ex2([I.add(I.mul(head_dot(q, k[j]), L), I.neg(ms)) for j in range(visible)]) + [masked] * (BN - visible)
    ds = [I.bf16(I.mul(p[j], I.add(head_dot(do, v[j]), I.neg(dpsum)))) for j in range(BN)]
    return [I.bf16(x) for x in p], ds, _steps([0] * len(q), ds, k)


def query_end(parts, buffers: int):
    """A row's dQ (bf16) from its parts in key-tile order: flushing adds into the buffers, then the buffers in turn."""
    D = len(parts[0])
    acc = [0] * D
    for x in range(min(buffers, len(parts))):
        buf = [0] * D
        for b in range(x, len(parts), buffers):
            buf = [I.add_ftz(a, p) for a, p in zip(buf, parts[b])]
        acc = [I.add(a, b) for a, b in zip(acc, buf)]
    return [I.bf16(I.mul(a, head_scale(D))) for a in acc]


def flash_attention_backward(do, q, k, v, o, lse, query_tile: int, tile_keys: int, buffers: int):
    """A head's causal backward: (dQ, dK, dV), keys x width bf16 each."""
    T, D, BM, BN = len(q), len(q[0]), query_tile, tile_keys
    pre = [row_sum(do[r], o[r], lse[r]) for r in range(T)]
    parts = [[] for _ in range(T)]
    dk, dv = [None] * T, [None] * T
    for n in range(T // BN):
        keys = slice(n * BN, (n + 1) * BN)
        acc_v, acc_k = [[0] * D for _ in range(BN)], [[0] * D for _ in range(BN)]
        for m in range(T // BM - 1, n * BN // BM - 1, -1):
            rows = range(m * BM, (m + 1) * BM)
            out = [backward_row(q[r], k[keys], v[keys], do[r], *pre[r], min(BN, r - n * BN + 1)) for r in rows]
            for r, y in zip(rows, out):
                parts[r].append(y[2])
            for c in range(BN):
                acc_v[c] = _steps(acc_v[c], [y[0][c] for y in out], [do[i] for i in rows])
                acc_k[c] = _steps(acc_k[c], [y[1][c] for y in out], [q[i] for i in rows])
        for c in range(BN):
            dk[n * BN + c] = [I.bf16(I.mul(x, head_scale(D))) for x in acc_k[c]]
            dv[n * BN + c] = [I.bf16(x) for x in acc_v[c]]
    dq = [query_end(parts[r], buffers) for r in range(T)]
    return tuple(np.array(x, np.uint64) for x in (dq, dk, dv))
