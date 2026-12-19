"""`flash.FlashAttention`'s and `flash.FlashAttentionHead`'s reference on bf16 and f32 words in numpy: each tile's steps on
the word operations, row by row."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as M
from verity.circuits.ops import prims as P
from verity.circuits.ops import scalar as SC

_DOT = {"ampere_mma": P.AmpereBF16TcDot16.evaluate, "hopper_wgmma": P.HopperBF16WgmmaDot16.evaluate}
mul, sub, add = W.F32MulFtz.evaluate, W.F32SubFtz.evaluate, W.F32AddFtz.evaluate
fma, fma_sub = W.F32FmaFtz.evaluate, W.F32FmaSubFtz.evaluate
fmax, guard = W.F32Max.evaluate, W.GuardNegInfZero.evaluate
ex2, rcp, tanh, bf16 = M.MufuEx2Ftz.evaluate, M.MufuRcpFtz.evaluate, M.MufuTanh.evaluate, P.F2fpBf16.evaluate


def _fa3_inverse(s: int) -> int:
    return 0 if s & 0x7FFFFFFF == 0 or W.f32_is_nan(s) else rcp(s)


INVERSES = {"fa2": M.Fa2InvSum.evaluate, "fa3": _fa3_inverse}


def _dot(step, acc: int, a: list[int], b: list[int]) -> int:
    return step(acc, *(a + [0] * (16 - len(a))), *b)


def _tiles(q, k, v, scale, b0, b1, tile, step, routine, masked_from, softcap):
    """The running (max, lane sums, o) after tiles b1 - 1 down to b0."""
    T, D = len(k), len(q)
    step = _DOT[step]
    zero_row = [0] * D
    m, lanes, o = 0, [0] * 4, [0] * D
    for b in range(b1 - 1, b0 - 1, -1):
        lo, hi = b * tile, min(T, (b + 1) * tile)
        nvis, first = hi - lo, b == b1 - 1
        checked = first or b >= masked_from
        guard_max = checked or routine == "fa2" or softcap is not None
        kb = list(k[lo:hi]) + [zero_row] * (tile - nvis)
        vb = list(v[lo:hi]) + [zero_row] * (tile - nvis)
        s = []
        for j in range(nvis):
            acc = 0
            for t in range(0, D, 16):
                acc = _dot(step, acc, q[t:t + 16], kb[j][t:t + 16])
            s.append(acc if softcap is None else tanh(mul(acc, softcap)))
        bmax = s[0]
        for x in s[1:]:
            bmax = fmax(bmax, x)
        m_new = bmax if first else fmax(m, bmax)
        m_use = guard(m_new) if checked or guard_max else m_new
        p = [ex2(fma_sub(x, scale, mul(m_use if guard_max else m_new, scale))) for x in s]
        cols = [[j for j in range(nvis) if (j % 8) // 2 == ln] for ln in range(4)]
        new = [p[c[0]] if c else 0 for c in cols]
        if not first:
            rescale = ex2(mul(sub(m, m_use if checked else m_new), scale))
            new = [fma(rescale, lp, x) for lp, x in zip(lanes, new)]
            o = [mul(x, rescale) for x in o]
        for ln, c in enumerate(cols):
            for j in c[1:]:
                new[ln] = add(new[ln], p[j])
        pb = [bf16(x) for x in p]
        for k0 in range(0, min(tile, nvis), 16):
            prow = pb[k0:k0 + 16]
            o = [_dot(step, o[d], prow, [vb[k0 + j][d] for j in range(16)]) for d in range(D)]
        m, lanes = m_new, new
    return m, lanes, o


LN2, LOG2E, NEG_INF = 0x3F317218, 0x3FB8AA3B, 0xFF800000


def _split_ops():
    """MUFU.LG2, the FTZ zero tests and the GPU-NaN FMA, the math operations' word Definitions."""
    from op_circuits.registry import prims as WP
    from op_circuits.registry import sparse_mla_split as SMS

    return SMS.MufuLg2Ftz.evaluate, SMS.F32NeZeroFtz.evaluate, SMS.F32GtZeroFtz.evaluate, WP.F32FmaFtzV2.evaluate


def split_end(m, lanes, o, routine: str, scale: int, softmax_scale: int | None = None):
    lg2, nez, _, _ = _split_ops()
    tot = add(add(lanes[0], lanes[2]), add(lanes[1], lanes[3]))
    inverse = INVERSES[routine](tot)
    c = softmax_scale if routine == "fa2" else mul(scale, LN2)
    lse = fma(m, c, mul(lg2(tot), LN2)) if nez(tot) else NEG_INF
    return [mul(x, inverse) for x in o], lse


def _butterfly(op, lanes):
    while len(lanes) > 1:
        h = len(lanes) // 2
        lanes = [op(a, b) for a, b in zip(lanes[:h], lanes[h:])]
    return lanes[0]


def combine(lse: list[int], parts: list[list[int]], routine: str, with_lse: bool = False):
    """The splits merged: FA2's `combine_attn_seqk_parallel` or FA3's `FlashAttnFwdCombine` (with its lse)."""
    lg2, nez, gtz, fma_v2 = _split_ops()
    NS, D = len(lse), len(parts[0])
    if routine == "fa3":
        vals = lse + [NEG_INF] * (32 - NS)
        mx = _butterfly(fmax, vals)
        cur = guard(mx)
        scales = [ex2(mul(sub(x, cur), LOG2E)) for x in vals]
        tot = _butterfly(add, [add(0, x) for x in scales])
        inverse = INVERSES["fa3"](tot)
        acc = [0] * D
        for s in range(NS):
            w = mul(scales[s], inverse)
            if gtz(w):
                acc = [fma(w, x, a) for x, a in zip(parts[s], acc)]
        out = [bf16(x) for x in acc]
        return (out, fma_v2(lg2(tot), LN2, mx)) if with_lse else out
    rows = 4 if D % 128 == 0 else 8 if D % 64 == 0 else 16
    most = max(2, 1 << (NS - 1).bit_length())
    R, L = min(128 // rows, most), -(-(most * rows) // 128)
    word = lambda i: lse[i] if i < NS else NEG_INF  # noqa: E731

    def lanes(op, of):
        out = []
        for t in range(R):
            idx = list(range(t, L * R, R))
            acc = of(idx[0])
            for i in idx[1:]:
                acc = op(acc, of(i))
            out.append(acc)
        return out
    cur = guard(_butterfly(fmax, lanes(fmax, word)))
    tot = _butterfly(add, lanes(add, lambda i: ex2(mul(sub(word(i), cur), LOG2E))))
    logsum = fma(lg2(tot), LN2, cur) if nez(tot) else 0x7F800000
    acc = [0] * D
    for s in range(NS):
        w = ex2(mul(sub(lse[s], logsum), LOG2E))
        acc = [fma(w, x, a) for x, a in zip(parts[s], acc)]
    return [bf16(x) for x in acc]


def row(q, k, v, scale: int, *, tile: int, step: str, routine: str, masked_from: int, softcap: int | None = None,
        split: tuple[int, int] | None = None, lse: bool = False, softmax_scale: int | None = None):
    """One head's output words (and with ``lse`` its lse): q (D bf16), k and v (T x D bf16) as int lists."""
    nb = -(-len(k) // tile)
    kw = dict(tile=tile, step=step, routine=routine, masked_from=masked_from, softcap=softcap)
    if split is None and not lse:
        m, lanes, o = _tiles(q, k, v, scale, 0, nb, **kw)
        inverse = INVERSES[routine](add(add(lanes[0], lanes[2]), add(lanes[1], lanes[3])))
        return [bf16(mul(x, inverse)) for x in o]
    if split is None:
        part, x = split_end(*_tiles(q, k, v, scale, 0, nb, **kw), routine, scale, softmax_scale)
        return [bf16(w) for w in part], x
    splits, per = split
    ranges = [(b0, min(b0 + per, nb)) for b0 in range(0, nb, per)] if routine == "fa3" else \
        [(s * per, min((s + 1) * per, nb)) for s in range(splits)]
    lses, parts = [], []
    for b0, b1 in ranges:
        if b0 >= b1:
            lses.append(NEG_INF)
            parts.append([0] * len(q))
            continue
        part, x = split_end(*_tiles(q, k, v, scale, b0, b1, **kw), routine, scale, softmax_scale)
        lses.append(x)
        parts.append(part)
    return combine(lses, parts, routine, lse)


def flash_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: int, *, tile: int, step: str, routine: str,
                    masked_from: int, softcap: int | None = None, split: tuple[int, int] | None = None, lse: bool = False,
                    softmax_scale: int | None = None):
    """q: heads x D, k and v: T x kv_heads x D bf16 words; scale (softcap, softmax_scale) f32 words. Returns heads x D bf16
    words, and with ``lse`` the heads' f32 lse words."""
    H, KVH = q.shape[0], k.shape[1]
    G = H // KVH
    out = [row([int(x) for x in q[h]], k[:, h // G].astype(int).tolist(), v[:, h // G].astype(int).tolist(), int(scale),
               tile=tile, step=step, routine=routine, masked_from=masked_from,
               softcap=None if softcap is None else int(softcap), split=split, lse=lse,
               softmax_scale=None if softmax_scale is None else int(softmax_scale)) for h in range(H)]
    if lse:
        return np.array([o for o, _ in out], dtype=np.uint16), np.array([x for _, x in out], dtype=np.uint32)
    return np.array(out, dtype=np.uint16)


def _merge_ops():
    """The word f32 operations (GPU NaN) and libdevice expf, the math operations' word Definitions."""
    from verity.circuits.defs import bind
    from verity.circuits.evaluation.reference import evaluate
    from verity.circuits.ops import scalar as SC

    from op_circuits.registry import prims as WP
    from op_circuits.registry.moe import NvExpf

    expf = bind(NvExpf)
    return (WP.F32SubV2.evaluate, WP.F32AddV2.evaluate, WP.F32DivV2.evaluate, WP.F32MulV2.evaluate, WP.F32FmaV2.evaluate,
            SC.F32Fmaxf.evaluate, lambda x: evaluate(expf, x)[0])


def merge_attention_states(p: np.ndarray, p_lse: np.ndarray, s: np.ndarray, s_lse: np.ndarray) -> np.ndarray:
    """p, s: heads x D bf16 words; p_lse, s_lse: heads f32 words. Returns heads x D bf16 words."""
    sub, add_, div, mul_, fma_, fmaxf, expf = _merge_ops()
    out = []
    for h in range(len(p)):
        pl, sl = (0xFF800000 if int(x) & 0x7FFFFFFF == 0x7F800000 else int(x) for x in (p_lse[h], s_lse[h]))
        m = fmaxf(pl, sl)
        if m & 0x7FFFFFFF == 0x7F800000:
            out.append([int(x) for x in p[h]])
            continue
        p_se, s_se = expf(sub(pl, m)), expf(sub(sl, m))
        tot = add_(p_se, s_se)
        ps, ss = div(p_se, tot), div(s_se, tot)
        out.append([bf16(fma_(W.bf16_to_f32_bits(int(a)), ps, mul_(W.bf16_to_f32_bits(int(b)), ss))) for a, b in zip(p[h], s[h])])
    return np.array(out, dtype=np.uint16)


def _f32w(u: int) -> np.float32:
    return np.array([u], np.uint32).view(np.float32)[0]


def _w32(x) -> int:
    return int(np.array([x], np.float32).view(np.uint32)[0])


def _row_quant(x_bf16) -> tuple[list[int], int]:
    """The row's s8 codes and f32 scale: s = RN32(max(max |x|, RN32(1e-30)) / 127), X = clamp(rint(RN32(x / s)), -127, 127)."""
    x = np.array([_f32w(W.bf16_to_f32_bits(int(b))) for b in x_bf16], np.float32)
    s = np.float32(max(np.max(np.abs(x)), np.float32(1e-30)) / np.float32(127))
    codes = [int(np.clip(np.rint(np.float32(v / s)), -127, 127)) for v in x]
    return codes, _w32(s)


def lut_attention(q, k, k_scale: int, v, v_scales, v_first, scale: int) -> np.ndarray:
    """q: D bf16; k, v: keys x D s8 codes; k_scale, v_scales, v_first f32 words; scale the f64 softmax scale's word. Returns D
    bf16 words."""
    from verity.circuits.ops import prims as CP

    lut = [int(np.rint(127 * 2.0 ** (-t / 16))) for t in range(256)]
    qq, sq = _row_quant(q)
    k, v = np.asarray(k, np.int64), np.asarray(v, np.int64)
    k, v = np.where(k > 127, k - 256, k), np.where(v > 127, v - 256, v)
    scores = [int(np.dot(qq, k[j])) for j in range(len(k))]
    f64 = np.array([scale], np.uint64).view(np.float64)[0]
    x = np.float64(_f32w(sq)) * np.float64(_f32w(k_scale))
    for c in (f64, np.array([0x3FF71547652B82FE], np.uint64).view(np.float64)[0], np.float64(16), np.float64(2.0 ** 32)):
        x = np.float64(x * c)
    a = int(min(np.rint(x), 2 ** 32 - 1)) if x > 0 else 0
    m = max(scores)
    e = [int(lut[min(((m - s_) * a) >> 32, 255)]) for s_ in scores]
    total = np.float32(sum(e))
    r, z = np.float32(np.float32(1) / total), np.float32(np.float32(e[0]) / total)
    p = [0] + e[1:]
    out = []
    for c in range(len(qq)):
        y = np.float32(sum(pj * int(v[j][c]) for j, pj in enumerate(p)))
        t = np.float32(np.float32(np.float32(y * r) + np.float32(z * _f32w(int(v_first[c])))) * _f32w(int(v_scales[c])))
        out.append(CP.F32ToBf16Rn.evaluate(_w32(t)))
    return np.array(out, dtype=np.uint16)


# --- FlashAttentionHead: one causal head without flush to zero ----------------------------------------------------------------

def _head_routine(name: str, routine: str):
    from operations.math.libdevice_reference import ROUTINES

    run, S = ROUTINES[name], SimpleNamespace(routine=routine)
    return lambda xs: [int(x) for x in run(S, np.asarray(xs, dtype=np.uint64))]


#: the word operations without flush to zero, every NaN the GPU's
I = SimpleNamespace(
    add=W.F32AddV2.evaluate, mul=W.F32MulV2.evaluate, fma=W.F32FmaV2.evaluate, div=W.F32DivV2.evaluate,
    add_ftz=W.F32AddFtzV2.evaluate, neg=SC.F32Neg.evaluate, fmax=SC.F32Fmaxf.evaluate, guard=W.GuardNegInfZero.evaluate,
    bf16=P.F2fpBf16.evaluate, f32=P.Bf16ToF32.evaluate, step=P.HopperBF16WgmmaDot16.evaluate,
    ex2=_head_routine("Exp2F32", "ex2_approx"), exp=_head_routine("ExpF32", "cuda_expf"),
    log=_head_routine("LogF32", "cuda_logf"), lg2=_head_routine("Log2F32", "special_function"))
POS_INF, ONE = 0x7F800000, 0x3F800000


def _head_word(x: float) -> int:
    return int(np.array([x], np.float32).view(np.uint32)[0])


def _head_value(u: int) -> np.float32:
    return np.array([u], np.uint32).view(np.float32)[0]


def head_scale(D: int) -> int:
    return _head_word(D ** -0.5)


def head_scale_log2(D: int) -> int:
    return _head_word(float(np.float32(D ** -0.5)) * 1.4426950408889634)


def head_dot(q, k) -> int:
    """The scores' chain: k16 steps over the width from +0."""
    acc = 0
    for t in range(0, len(q), 16):
        acc = I.step(acc, *q[t:t + 16], *k[t:t + 16])
    return acc


def _head_bad(x: int) -> bool:
    return x & 0x7FFFFFFF == 0 or W.f32_is_nan(x)


def _head_lane(c: int) -> int:
    return (c % 8) // 2


def head_tile(q, k, v, visible: int, state=None):
    """One key tile: (m, four lane sums, o) from ``state`` (None at a row's first tile)."""
    BN, D = len(k), len(q)
    L = head_scale_log2(D)
    s = [head_dot(q, k[c]) for c in range(visible)]
    tmax = s[0]
    for x in s[1:]:
        tmax = I.fmax(tmax, x)
    if visible < BN:
        tmax = I.fmax(tmax, NEG_INF)
    m = tmax if state is None else I.fmax(state[0], tmax)
    ms = I.mul(I.guard(m), L)
    p = I.ex2([I.add(I.mul(x, L), I.neg(ms)) for x in s])
    if state is not None:
        f = I.ex2([I.mul(I.add(state[0], I.neg(m)), L)])[0]
    lanes = []
    for ln in range(4):
        cols = [c for c in range(visible) if _head_lane(c) == ln]
        acc = I.fma(state[1][ln], f, p[cols[0]]) if state is not None else p[cols[0]] if cols else 0
        for c in cols[1:]:
            acc = I.add(acc, p[c])
        lanes.append(acc)
    pb = [I.bf16(x) for x in p] + [0] * (BN - visible)
    o = [0] * D if state is None else [I.mul(x, f) for x in state[2]]
    for k0 in range(0, BN, 16):
        o = [I.step(o[d], *pb[k0:k0 + 16], *[v[k0 + j][d] for j in range(16)]) for d in range(D)]
    return m, lanes, o


def head_end(state, D: int, bad_word: int):
    """(o / total, LSE): the inverse 1 and the LSE ``bad_word`` at a total of 0 or NaN."""
    m, l, o = state
    tot = I.add(I.add(l[0], l[2]), I.add(l[1], l[3]))
    inv = ONE if _head_bad(tot) else I.div(ONE, tot)
    lse = bad_word if _head_bad(tot) else I.fma(m, head_scale(D), I.mul(I.lg2([tot])[0], LN2))
    return [I.mul(x, inv) for x in o], lse


def head_combine(o, lse):
    """The four splits' O (f32) and LSE -> the row's O (bf16) and LSE."""
    lmax = lse[0]
    for x in lse[1:]:
        lmax = I.fmax(lmax, x)
    lmax = I.guard(lmax)
    e = I.exp([I.add(x, I.neg(lmax)) for x in lse])
    lsum = I.add(I.add(e[0], e[2]), I.add(e[1], e[3]))
    logsum = POS_INF if _head_bad(lsum) else I.add(I.log([lsum])[0], lmax)
    w = I.exp([I.add(x, I.neg(logsum)) for x in lse])
    acc = [0] * len(o[0])
    for s in range(len(lse)):
        acc = [I.fma(w[s], o[s][d], acc[d]) for d in range(len(acc))]
    return [I.bf16(x) for x in acc], logsum


def head_row(q, k, v, r: int, tile_keys: int, split: bool):
    """Query row r of a head over its keys k, v (at least the tiles through r's): O (bf16) and the LSE."""
    BN, D = tile_keys, len(q)
    n, visible = r // BN + 1, r % BN + 1

    def block(b):
        return k[b * BN:(b + 1) * BN], v[b * BN:(b + 1) * BN]
    if split:
        parts = [head_end(head_tile(q, *block(s), visible if s == n - 1 else BN), D, NEG_INF) for s in range(n)]
        parts += [([0] * D, NEG_INF)] * (4 - n)
        return head_combine([p[0] for p in parts], [p[1] for p in parts])
    st = head_tile(q, *block(n - 1), visible)
    for b in range(n - 2, -1, -1):
        st = head_tile(q, *block(b), BN, st)
    o, lse = head_end(st, D, POS_INF)
    return [I.bf16(x) for x in o], lse


def flash_attention_head(q, k, v, tile_keys: int, split: bool = False):
    """A head's causal attention: O (keys x width bf16) and the LSE (keys f32)."""
    rows = [head_row(q[r], k, v, r, tile_keys, split) for r in range(len(q))]
    return np.array([o for o, _ in rows], np.uint64), np.array([lse for _, lse in rows], np.uint64)
