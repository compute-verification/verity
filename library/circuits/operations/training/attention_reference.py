"""`attention`'s reference on bf16 and f32 words in numpy: each kernel's steps on the word operations, row by row."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import prims as P
from verity.circuits.ops import scalar as SC

from operations.math.libdevice_reference import ROUTINES

add, mul, fma, div, add_ftz = W.F32AddV2.evaluate, W.F32MulV2.evaluate, W.F32FmaV2.evaluate, W.F32DivV2.evaluate, \
    W.F32AddFtzV2.evaluate
neg, fmax, select, guard = SC.F32Neg.evaluate, SC.F32Fmaxf.evaluate, SC.SelectF32.evaluate, W.GuardNegInfZero.evaluate
bf16, f32, step = P.F2fpBf16.evaluate, P.Bf16ToF32.evaluate, P.HopperBF16WgmmaDot16.evaluate

POS_INF, NEG_INF, ONE, LN2, LOG2E, QNAN, BF16_MIN = 0x7F800000, 0xFF800000, 0x3F800000, 0x3F317218, 0x3FB8AA3B, 0x7FC00000, 0xFF7F
NAN = 0x7FFFFFFF


def _routine(name: str, routine: str):
    run, S = ROUTINES[name], SimpleNamespace(routine=routine)
    return lambda xs: [int(x) for x in run(S, np.asarray(xs, dtype=np.uint64))]


ex2, exp, log, lg2 = (_routine("Exp2F32", "ex2_approx"), _routine("ExpF32", "cuda_expf"), _routine("LogF32", "cuda_logf"),
                      _routine("Log2F32", "special_function"))


def _w(x: float) -> int:
    return int(np.array([x], np.float32).view(np.uint32)[0])


def _f(u: int) -> np.float32:
    return np.array([u], np.uint32).view(np.float32)[0]


def scale(D: int) -> int:
    return _w(D ** -0.5)


def scale_log2(D: int) -> int:
    return _w(float(np.float32(D ** -0.5)) * 1.4426950408889634)


def dot(q, k) -> int:
    """The scores' chain: k16 steps over the width from +0."""
    acc = 0
    for t in range(0, len(q), 16):
        acc = step(acc, *q[t:t + 16], *k[t:t + 16])
    return acc


def _bad(x: int) -> bool:
    return x & 0x7FFFFFFF == 0 or W.f32_is_nan(x)


def _lane(c: int) -> int:
    return (c % 8) // 2


# --- flash_attention_2 ----------------------------------------------------------------------------------------------------

def tile(q, k, v, visible: int, state=None):
    """One key tile: (m, four lane sums, o) from ``state`` (None at a row's first tile)."""
    BN, D = len(k), len(q)
    L = scale_log2(D)
    s = [dot(q, k[c]) for c in range(visible)]
    tmax = s[0]
    for x in s[1:]:
        tmax = fmax(tmax, x)
    if visible < BN:
        tmax = fmax(tmax, NEG_INF)
    m = tmax if state is None else fmax(state[0], tmax)
    ms = mul(guard(m), L)
    p = ex2([add(mul(x, L), neg(ms)) for x in s])
    if state is not None:
        f = ex2([mul(add(state[0], neg(m)), L)])[0]
    lanes = []
    for ln in range(4):
        cols = [c for c in range(visible) if _lane(c) == ln]
        acc = fma(state[1][ln], f, p[cols[0]]) if state is not None else p[cols[0]] if cols else 0
        for c in cols[1:]:
            acc = add(acc, p[c])
        lanes.append(acc)
    pb = [bf16(x) for x in p] + [0] * (BN - visible)
    o = [0] * D if state is None else [mul(x, f) for x in state[2]]
    for k0 in range(0, BN, 16):
        o = [step(o[d], *pb[k0:k0 + 16], *[v[k0 + j][d] for j in range(16)]) for d in range(D)]
    return m, lanes, o


def end(state, D: int, bad_word: int):
    """(o / total, LSE): the inverse 1 and the LSE ``bad_word`` at a total of 0 or NaN."""
    m, l, o = state
    tot = add(add(l[0], l[2]), add(l[1], l[3]))
    inv = ONE if _bad(tot) else div(ONE, tot)
    lse = bad_word if _bad(tot) else fma(m, scale(D), mul(lg2([tot])[0], LN2))
    return [mul(x, inv) for x in o], lse


def combine(o, lse):
    """The four splits' O (f32) and LSE -> the row's O (bf16) and LSE."""
    lmax = lse[0]
    for x in lse[1:]:
        lmax = fmax(lmax, x)
    lmax = guard(lmax)
    e = exp([add(x, neg(lmax)) for x in lse])
    lsum = add(add(e[0], e[2]), add(e[1], e[3]))
    logsum = POS_INF if _bad(lsum) else add(log([lsum])[0], lmax)
    w = exp([add(x, neg(logsum)) for x in lse])
    acc = [0] * len(o[0])
    for s in range(len(lse)):
        acc = [fma(w[s], o[s][d], acc[d]) for d in range(len(acc))]
    return [bf16(x) for x in acc], logsum


def row(q, k, v, r: int, tile_keys: int, split: bool):
    """Query row r of a head over its keys k, v (at least the tiles through r's): O (bf16) and the LSE."""
    BN, D = tile_keys, len(q)
    n, visible = r // BN + 1, r % BN + 1

    def block(b):
        return k[b * BN:(b + 1) * BN], v[b * BN:(b + 1) * BN]
    if split:
        parts = [end(tile(q, *block(s), visible if s == n - 1 else BN), D, NEG_INF) for s in range(n)]
        parts += [([0] * D, NEG_INF)] * (4 - n)
        return combine([p[0] for p in parts], [p[1] for p in parts])
    st = tile(q, *block(n - 1), visible)
    for b in range(n - 2, -1, -1):
        st = tile(q, *block(b), BN, st)
    o, lse = end(st, D, POS_INF)
    return [bf16(x) for x in o], lse


def flash_attention(q, k, v, tile_keys: int, split: bool = False):
    """A head's causal attention: O (keys x width bf16) and the LSE (keys f32)."""
    rows = [row(q[r], k, v, r, tile_keys, split) for r in range(len(q))]
    return np.array([o for o, _ in rows], np.uint64), np.array([lse for _, lse in rows], np.uint64)


def row_sum(do, o, lse):
    """(dPsum, ms): a row's threads' FMUL-then-FFMA chains over their dims and the butterfly, and guard(lse) log2 e."""
    D = len(do)
    Wd = 64 if D % 64 == 0 else 32
    x = []
    for t in range(Wd // 8):
        dims = [page * Wd + 8 * t + e for page in range(D // Wd) for e in range(8)]
        order = (dims[1], dims[0], *dims[2:])
        acc = mul(f32(do[order[0]]), f32(o[order[0]]))
        for d in order[1:]:
            acc = fma(f32(do[d]), f32(o[d]), acc)
        x.append(acc)
    while len(x) > 1:
        h = len(x) // 2
        x = [add(x[t], x[t + h]) for t in range(h)]
    return x[0], mul(guard(lse), LOG2E)


def _steps(acc, a, b):
    for s in range(0, len(a), 16):
        acc = [step(acc[d], *a[s:s + 16], *[b[s + j][d] for j in range(16)]) for d in range(len(acc))]
    return acc


def backward_row(q, k, v, do, dpsum: int, ms: int, visible: int):
    """A query row against a key tile it sees ``visible`` keys of: (P, dS) in bf16 and its dQ part (f32)."""
    L, BN = scale_log2(len(q)), len(k)
    masked = ex2([add(NEG_INF, neg(ms))])[0]
    p = ex2([add(mul(dot(q, k[j]), L), neg(ms)) for j in range(visible)]) + [masked] * (BN - visible)
    ds = [bf16(mul(p[j], add(dot(do, v[j]), neg(dpsum)))) for j in range(BN)]
    return [bf16(x) for x in p], ds, _steps([0] * len(q), ds, k)


def query_end(parts, buffers: int):
    """A row's dQ (bf16) from its parts in key-tile order: flushing adds into the buffers, then the buffers in turn."""
    D = len(parts[0])
    acc = [0] * D
    for x in range(min(buffers, len(parts))):
        buf = [0] * D
        for b in range(x, len(parts), buffers):
            buf = [add_ftz(a, p) for a, p in zip(buf, parts[b])]
        acc = [add(a, b) for a, b in zip(acc, buf)]
    return [bf16(mul(a, scale(D))) for a in acc]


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
            dk[n * BN + c] = [bf16(mul(x, scale(D))) for x in acc_k[c]]
            dv[n * BN + c] = [bf16(x) for x in acc_v[c]]
    dq = [query_end(parts[r], buffers) for r in range(T)]
    return tuple(np.array(x, np.uint64) for x in (dq, dk, dv))


# --- eager -----------------------------------------------------------------------------------------------------------------

def _gt(a: int, b: int) -> bool:
    return bool(_f(a) > _f(b))


def _warp(xs, pad):
    p = 1 << (len(xs) - 1).bit_length()
    ws = min(p, 32)
    return [[xs[l + i * ws] if l + i * ws < len(xs) else pad for i in range(p // ws)] for l in range(ws)]


def _sum(lanes):
    s = []
    for e in lanes:
        acc = 0
        for x in e:
            acc = add(acc, x)
        s.append(acc)
    while len(s) > 1:
        h = len(s) // 2
        s = [add(s[l], s[l + h]) for l in range(h)]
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
    ex = [exp([add(x, neg(m[l])) for x in e]) for l, e in enumerate(el)]
    total = _sum(ex)
    ws = len(el)
    return [QNAN if total & 0x7FFFFFFF == 0 else div(ex[j % ws][j // ws], total) for j in range(len(xs))]


def softmax_backward(g, y):
    """torch's softmax_warp_backward on an f32 row: fma(-y, sum(g y), g y)."""
    tmp = [mul(a, b) for a, b in zip(g, y)]
    total = _sum(_warp(tmp, 0))
    return [fma(neg(b), total, t) for b, t in zip(y, tmp)]


def softmax_row(s, n: int, D: int):
    """An eager row of bf16 scores seeing n keys: (y f32, p bf16)."""
    xs = [f32(bf16(add(f32(bf16(mul(f32(x), scale(D)))), f32(0 if n > j else BF16_MIN)))) for j, x in enumerate(s)]
    y = softmax(xs)
    return y, [bf16(x) for x in y]


def softmax_row_backward(dp, y, D: int):
    """The score's gradient (bf16) of an eager row from dP (bf16) and the saved row y."""
    return [bf16(mul(f32(bf16(x)), scale(D))) for x in softmax_backward([f32(d) for d in dp], y)]


def head_sum(g):
    """The bf16 sum of a KV head's query heads' gradients (rows of g), four f32 accumulators."""
    out = []
    for i in range(len(g[0])):
        acc = [0] * 4
        for r in range(len(g)):
            acc[r % 4] = add(acc[r % 4], f32(g[r][i]))
        out.append(bf16(add(add(add(acc[0], acc[1]), acc[2]), acc[3])))
    return out
