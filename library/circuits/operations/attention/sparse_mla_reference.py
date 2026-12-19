"""`sparse_mla.SparseMlaAttention`'s reference on words: each kernel's steps over the scalar word functions of its f32
operations, written from the kernels as `sparse_mla`'s module docstring describes them."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import fp32 as P
from verity.circuits.ops.mufu import MufuEx2Ftz, MufuRcpFtz
from verity.circuits.ops.prims import Bf16ToF32, BlackwellE4m3QmmaDot32, F2fpBf16, F32ToE4m3Sat, HopperBF16WgmmaDot16
from verity.circuits.ops.scalar import I32Eq, SelectF32, SelectI32

from operations.attention import indexer_reference as IR
from operations.math import libdevice_reference as LR

NEG_INF, NEG_MAX, LN2, LOG2E, P_MAX, LOG2_P_MAX = 0xFF800000, 0xFF7FFFFF, 0x3F317218, 0x3FB8AA3B, 0x43E00000, 0x410CEAED


def _f(d):
    return d.evaluate


max_, guard, ex2, rcp = _f(P.F32Max), _f(P.GuardNegInfZero), _f(MufuEx2Ftz), _f(MufuRcpFtz)
mul_ftz, sub_ftz, fmasub_ftz, fma_ftz, add_ftz = _f(P.F32MulFtz), _f(P.F32SubFtz), _f(P.F32FmaSubFtz), _f(P.F32FmaFtz), _f(P.F32AddFtz)
add, mul, fma, sub2_ftz, mul2_ftz, fma2_ftz = (_f(P.F32AddV2), _f(P.F32MulV2), _f(P.F32FmaV2), _f(P.F32SubFtzV2), _f(P.F32MulFtzV2),
                                                _f(P.F32FmaFtzV2))
bf16, widen, e4m3 = _f(F2fpBf16), _f(Bf16ToF32), _f(F32ToE4m3Sat)
sel_i, sel_f, eq = _f(SelectI32), _f(SelectF32), _f(I32Eq)


def lg2(x: int) -> int:
    """`lg2.approx.ftz.f32`."""
    return int(LR.ROUTINES["SpecialFunctionLog2F32"](None, [x])[0])


def nez(x: int) -> int:
    """`setp.ne.ftz.f32 x, 0`: neither a zero, a subnormal nor a NaN."""
    return int(bool(x & 0x7F800000) and not P.f32_is_nan(x))


def gtz(x: int) -> int:
    """`setp.gt.ftz.f32 x, 0`."""
    return int(not x >> 31 and nez(x))


def inv_sum(s: int) -> int:
    """FA3's `Softmax::finalize`: (sum == 0 || sum != sum) ? 0 : MUFU.RCP(sum)."""
    return 0 if s & 0x7FFFFFFF == 0 or P.f32_is_nan(s) else rcp(s)


def f32(x: float) -> int:
    return int(np.array([x], np.float32).view(np.uint32)[0])


def scale_log2(scale: float) -> int:
    return f32(float(np.float32(scale)) * 1.4426950408889634)


def _chain(step, k: int, a: list[int], b: list[int]) -> int:
    acc = 0
    for s in range(0, len(a), k):
        acc = step(acc, *a[s:s + k], *b[s:s + k])
    return acc


# --- fa3 ---------------------------------------------------------------------------------------------------------------------------

def _fa3_chain(q_nope, q_rope, rows, BN: int, sl2: int, b0: int, b1: int):
    """Blocks [b0, b1) last to first: (m, the four lanes, O)."""
    DV, T = len(q_nope), len(rows)
    dot = _f(HopperBF16WgmmaDot16)
    q = list(q_rope) + list(q_nope)
    m = l = o = None
    for b in range(b1 - 1, b0 - 1, -1):
        keys = list(range(b * BN, min(T, (b + 1) * BN)))
        first = b == b1 - 1
        s = [_chain(dot, 16, q, list(rows[k][DV:]) + list(rows[k][:DV])) for k in keys]
        bmax = s[0]
        for x in s[1:]:
            bmax = max_(bmax, x)
        m_new = bmax if first else max_(m, bmax)
        m_use = guard(m_new) if first else m_new
        rescale = None if first else ex2(mul_ftz(sub_ftz(m, m_use), sl2))
        p = [ex2(fmasub_ftz(x, sl2, mul_ftz(m_use, sl2))) for x in s]
        lanes = []
        for ln in range(4):
            cs = [c for c in range(len(keys)) if (c % 8) // 2 == ln]
            acc = p[cs[0]] if cs else 0
            if not first:
                acc = fma_ftz(rescale, l[ln], acc)
            for c in cs[1:]:
                acc = add_ftz(acc, p[c])
            lanes.append(acc)
        pb = [bf16(x) for x in p] + [0] * (BN - len(keys))
        o = [0] * DV if first else [mul_ftz(x, rescale) for x in o]
        for k0 in range(0, len(keys), 16):
            col = [list(rows[keys[k0 + j]][:DV]) if k0 + j < len(keys) else [0] * DV for j in range(16)]
            o = [dot(o[d], *pb[k0:k0 + 16], *(col[j][d] for j in range(16))) for d in range(DV)]
        m, l = m_new, lanes
    return m, l, o


def _butterfly(op, lanes: list[int]) -> int:
    off = len(lanes) // 2
    while off:
        lanes = [op(lanes[i], lanes[i + off]) for i in range(off)]
        off //= 2
    return lanes[0]


def fa3_head(q_nope, q_rope, rows, BN: int, scale: float, split: int) -> list[int]:
    T, sl2 = len(rows), scale_log2(scale)
    nb = -(-T // BN)
    if split == 1:
        _, l, o = _fa3_chain(q_nope, q_rope, rows, BN, sl2, 0, nb)
        inv = inv_sum(add_ftz(add_ftz(l[0], l[2]), add_ftz(l[1], l[3])))
        return [bf16(mul_ftz(x, inv)) for x in o]
    per = -(-nb // split)
    lse_scale = f32(float(np.array([sl2, LN2], np.uint32).view(np.float32).prod(dtype=np.float32)))
    lses, parts = [], []
    for s in range(split):
        if s * per >= nb:
            continue
        m, l, o = _fa3_chain(q_nope, q_rope, rows, BN, sl2, s * per, min((s + 1) * per, nb))
        tot = add_ftz(add_ftz(l[0], l[2]), add_ftz(l[1], l[3]))
        inv = inv_sum(tot)
        parts.append([mul_ftz(x, inv) for x in o])
        lses.append(sel_i(nez(tot), fma_ftz(m, lse_scale, mul_ftz(lg2(tot), LN2)), NEG_INF))
    return fa3_combine(lses, parts)[0]


def fa3_combine(lses: list[int], parts: list[list[int]]) -> tuple[list[int], int]:
    """The combine kernel's output and the lse it stores."""
    pad = [NEG_INF] * (32 - len(lses))
    mx = _butterfly(max_, lses + pad)
    cur = guard(mx)
    scale = [ex2(mul_ftz(sub_ftz(x, cur), LOG2E)) for x in lses + pad]
    tot = _butterfly(add_ftz, [add_ftz(0, x) for x in scale])
    inv = inv_sum(tot)
    acc = [0] * len(parts[0])
    for s, o in enumerate(parts):
        w = mul_ftz(scale[s], inv)
        acc = [sel_i(gtz(w), fma_ftz(w, x, a), a) for x, a in zip(o, acc)]
    return [bf16(x) for x in acc], fma2_ftz(lg2(tot), LN2, mx)


# --- trtllm ------------------------------------------------------------------------------------------------------------------------

def trtllm_head(q_nope, q_rope, rows, BN: int, scale: float, split: int, fmt: str, output_scale: float | None) -> list[int]:
    T, DV = len(rows), len(q_nope)
    e8 = fmt == "e4m3"
    k = 32 if e8 else 16
    dot = _f(BlackwellE4m3QmmaDot32 if e8 else HopperBF16WgmmaDot16)
    sl2 = scale_log2(scale)
    neg_sl2 = sl2 ^ 0x80000000
    q = list(q_nope) + list(q_rope)
    tiles = -(-T // BN)
    n = min(tiles, split)
    per = -(-tiles // n)
    NL = 8 * BN // 32
    states = []
    for c in range(n):
        t0, t1 = min(c * per, tiles), min((c + 1) * per, tiles)
        m = l = o = None
        for t in range(t0, t1):
            keys = list(range(t * BN, min(T, (t + 1) * BN)))
            first = t == t0
            s = [_chain(dot, k, q, list(rows[j])) for j in keys]
            mn = s[0]
            for x in s[1:]:
                mn = max_(mn, x)
            if first or len(keys) < BN:
                mn = max_(mn, NEG_MAX)
            if not first:
                mn = max_(m, mn)
            m_use = sel_f(eq(mn, NEG_MAX), 0, mn)
            neg_ms = fma(m_use, neg_sl2, LOG2_P_MAX) if e8 else mul(m_use, neg_sl2)
            p = [ex2((fma2_ftz if (c2 % 32) // 8 == 0 else fma)(x, sl2, neg_ms)) for c2, x in enumerate(s)]
            corr = None if first else ex2(mul(add(m, sub2_ftz(0x80000000, mn)), sl2))
            lanes = []
            for ln in range(NL):
                ks = [32 * (ln // 8) + 8 * j + ln % 8 for j in range(4)]
                acc = p[ks[0]] if ks[0] < len(keys) else 0
                if not first:
                    acc = fma(corr, l[ln], acc)
                for kk in ks[1:]:
                    if kk < len(keys):
                        acc = add(acc, p[kk])
                lanes.append(acc)
            pq = [(e4m3 if e8 else bf16)(x) for x in p] + [0] * (BN - len(keys))
            o = [0] * DV if first else [mul(x, corr) for x in o]
            for k0 in range(0, BN, k):
                col = [list(rows[keys[k0 + j]][:DV]) if k0 + j < len(keys) else [0] * DV for j in range(k)]
                o = [dot(o[d], *pq[k0:k0 + k], *(col[j][d] for j in range(k))) for d in range(DV)]
            m, l = mn, lanes
        states.append((m, l, o) if t0 < t1 else (NEG_MAX, None, None))

    def lane_sum(ls):
        if len(ls) == 1:
            return ls[0]
        tot = None
        for w in range(len(ls) // 8):
            v = ls[8 * w:8 * w + 8]
            part = add(add(add(v[0], v[4]), add(v[2], v[6])), add(add(v[1], v[5]), add(v[3], v[7])))
            tot = part if tot is None else add(tot, part)
        return tot

    osc = f32(output_scale) if e8 else None
    if split == 1:
        _, l, o = states[0]
        inv = rcp(lane_sum(l))
        if e8:
            inv = mul2_ftz(inv, osc)
        return [bf16(mul(x, inv)) for x in o]
    ends = []
    for m, l, o in states:
        if l is None:
            ends.append((NEG_MAX, 0, [0] * DV))
            continue
        f = mul2_ftz(rcp(P_MAX), osc) if e8 else None
        ends.append((m, lane_sum(l), [bf16(mul(x, f)) if e8 else bf16(x) for x in o]))
    mr, lr, acc = NEG_MAX, 0, [0] * DV
    for m, l, o in ends:
        mn = max_(m, mr)
        a = ex2(mul2_ftz(sub2_ftz(mr, mn), sl2))
        b = ex2(mul2_ftz(sub2_ftz(m, mn), sl2))
        lr = fma2_ftz(a, lr, mul2_ftz(l, b))
        acc = [fma(widen(x), b, mul(y, a)) for x, y in zip(o, acc)]
        mr = mn
    for _ in range((4 - len(ends) % 4) % 4):
        acc = [fma(widen(x), 0, y) for x, y in zip(ends[-1][2], acc)]
    inv = rcp(lr)
    if e8:
        inv = mul2_ftz(inv, P_MAX)
    return [bf16(mul(y, inv)) for y in acc]


def sparse_mla(S: dict, q_nope, q_rope, rows) -> np.ndarray:
    """``SparseMlaAttention_v1``'s output words at statics ``S``: q_nope (NH, DV), q_rope (NH, DR), rows (T, DR + DV)."""
    q_nope, q_rope, rows = (np.asarray(x, dtype=np.int64).tolist() for x in (q_nope, q_rope, rows))
    if S["routine"] == "fa3":
        heads = [fa3_head(qn, qr, rows, S["tile"], S["scale"], S["split"]) for qn, qr in zip(q_nope, q_rope)]
    else:
        heads = [trtllm_head(qn, qr, rows, S["tile"], S["scale"], S["split"], S["format"], S["output_scale"])
                 for qn, qr in zip(q_nope, q_rope)]
    return np.array(heads, dtype=np.uint16)


def attention_query_head(nope, rope, rotary, scale: float) -> list[int]:
    """`SparseMlaAttentionQueryHead_v1`: [e4m3(f32(nope_i) / query_scale) | e4m3(r_j / query_scale)], the division by its reciprocal."""
    inv = IR.div(IR.bits(1.0), IR.bits(scale))
    rot = IR.rotate([IR.cvt(int(v)) for v in rope], [int(c) for c in rotary], len(rotary))
    return [IR.e4m3(IR.mul(v, inv)) for v in [IR.cvt(int(v)) for v in nope] + rot]

