"""The logarithms on bits: ln(x) correctly rounded, libdevice's logf and log1pf, and MUFU.LG2's interpolator.

`log_rn` computes ln(x) = E ln2 + L1 + L2 + L3 + ln(1 + u) in fixed point at LF = 77 fraction bits and rounds that once,
nearest even. ln(x) of a binary32 x != 1 lies at least 2^-54 from a rounding boundary, except near 1: at least 2^-62.8 for x
within 2^-15 of 1, and 2^-70.6 for x within 2^-22 (the closest, at 0x3F7FFFFE). The error is below each, so the one rounding
is ln(x)'s correct rounding.

- x = m 2^E with m = 1 + M 2^-23: a subnormal's significand shifted up by its leading-zero count, E = e - 127 - lz.
- Three stages divide m by a reciprocal table each, indexed by the 8 bits just below the last's unit: r1 = m R1(t), t m's
  top 8 fraction bits, R1 at 2^-9; r2 = r1 R2(b), b = floor((r1 - 1) 2^15), R2 at 2^-16; r3 = r2 R3(g), g = floor((r2 -
  1) 2^22), R3 at 2^-23. Each R is nearest the reciprocal of its index's interval's midpoint, so u3 = r3 - 1 lies in
  [-2^-22, 2^-22) (`_log_tables` checks every range); L1, L2, L3 = -ln R at 2^-LF (nearest). R1(0) = R2(0) = R2(-1) =
  R3(0) = R3(-1) = 1 and R1(255) = 1/2, so near 1 a stage multiplies by 1 (its L is 0) or halves (L1 = ln2 cancels E = -1).
- Each product is a table times the bits below its index (`fixed_point.stage`), r1 exact at 2^-32 and r2 at 2^-48, r3 at
  2^-60 its floor or one more, and exact when r2 R3 is a multiple of 2^-60, as it is within 2^-15 of 1 (r2 = x there).
- ln(1 + u) = u - u^2/2 + u^3/3 (u^4/4 < 2^-90). With u = H + d + rho, H u's top 8 bits (two's complement, at 2^-29), d
  the next 18 (at 2^-47): -u^2/2 + u^3/3 = F(H) - H d - d^2/2 with F = -H^2/2 + H^3/3 a table at 2^-LF (nearest), -H d a
  table times d (`fixed_point.pm_rows`) and d^2/2 its partial products from 2^-LF up. Left out: H^2 d < 2^-73, the columns
  of d^2 below 2^-LF (< 2^-73.9), H d^2 < 2^-80, and rho's term below 2^-69 (rho = 0 within 2^-15 of 1).
- E ln2 is E times ln2 at 2^-LF (rows by the digits of its non-adjacent form), its error below 2^-70.7 and 0 for E in {0,
  -1}. So the error is below 2^-59 (r3's floor, at 2^-60), below 2^-71 within 2^-15 of 1, and below 2^-76 within 2^-22.
- One sum, two's complement, 8 integer bits; |ln x| by ones' complement; its top bit at 2^(6 - lz), lz a leading-zero count
  over 2^6 down to 2^-25 (|ln x| >= 2^-24 for x != 1); a shift left by lz; and the guard bit added in, its carry into the
  exponent field 133 - lz. A value within the error of ln(x) is no rounding boundary, so the guard bit alone decides.
- Specials: a NaN and x < 0 (-inf among them, -0 not) give 0x7FC00000; ±0 gives -inf, +inf gives +inf, and 1 gives +0.
"""
from __future__ import annotations

import decimal
import json
from fractions import Fraction
from functools import cache
from importlib import resources

import numpy as np
from verity.circuits.boolean.forms import (
    NOT,
    ONE,
    OR,
    ZERO,
    add,
    and_reduce,
    compress_columns,
    const_bits,
    lzc,
    mux,
    or_reduce,
    shl_window,
    sub,
)
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean.mufu import Fit
from verity.circuits.ops.boolean.scalar import select
from verity.circuits.ops.boolean.softmax import f32_add_ftz, f32_fma_ftz, f32_mul_ftz, ftz
from verity.circuits.silicon import fp

from operations.math.fixed_point import DEC, Sum, monomials, naf, pm_rows, stage

__all__ = ["lg2_fit", "lg2_fraction", "log_rn", "mufu_lg2", "mufu_lg2_mantissa", "nv_log1pf", "nv_logf"]

# --- ln(x), correctly rounded ---------------------------------------------------------------------------------------------------

#: the fraction bits of ln(x)'s sum
LF = 77


@cache
def _log_tables() -> dict:
    """The log's tables, each range the circuit relies on checked as they are built: per stage the reciprocals k (R = k
    2^-s), the table c >= 0 the stage multiplies by and its constant p; L1, L2, L3 = -ln R and ln 2 at 2^-LF (nearest); and
    the polynomial's F(h) = -H^2/2 + H^3/3 at 2^-LF (nearest), H = (h - 128) 2^-29."""
    def ln_scaled(num: int, den: int) -> int:
        q = DEC.ln(DEC.divide(decimal.Decimal(num), decimal.Decimal(den)))
        return int(DEC.multiply(q, decimal.Decimal(2) ** LF).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))

    # step 1: m = 1 + t 2^-8 + m1 2^-23, R1 = k1 / 2^9, U1 = (m R1 - 1 + 2^-8) 2^32 in [0, 2^25)
    k1 = [512 if t == 0 else 256 if t == 255 else round(Fraction(1 << 18, 513 + 2 * t)) for t in range(256)]
    for t, k in enumerate(k1):
        assert (1 << 32) - (1 << 24) <= ((1 << 23) + (t << 15)) * k and ((1 << 23) + ((t + 1) << 15) - 1) * k < (1 << 32) + (1 << 24)
    # step 2: u1 = U1 2^-32 - 2^-8, index b = floor(u1 2^15), R2 = k2 / 2^16, U2 = (u2 + 2^-15) 2^48 in [0, 2^34)
    k2 = [1 << 16 if b in (0, -1) else round(Fraction(1 << 32, (1 << 16) + 2 * b + 1)) for b in range(-128, 128)]
    for bp, k in enumerate(k2):
        for u1 in (bp << 17, ((bp + 1) << 17) - 1):
            assert 0 <= ((1 << 32) - (1 << 24) + u1) * k - (1 << 48) + (1 << 33) < 1 << 34
    # step 3: u2 = U2 2^-48 - 2^-15, index g = floor(u2 2^22), R3 = k3 / 2^23, V3 = (u3 + 2^-22) 2^71 in [0, 2^50 - 2^11)
    k3 = [1 << 23 if g in (0, -1) else round(Fraction(1 << 46, (1 << 23) + 2 * g + 1)) for g in range(-128, 128)]
    for gp, k in enumerate(k3):
        for u2 in (gp << 26, ((gp + 1) << 26) - 1):
            assert 0 <= ((1 << 48) - (1 << 33) + u2) * k - (1 << 71) + (1 << 49) < (1 << 50) - (1 << 11)
    return {"k1": k1, "T1": [(k * ((1 << 23) + (t << 15)) + (1 << 24)) % (1 << 25) for t, k in enumerate(k1)],
            "c2": [k - (1 << 16) + 256 for k in k2],
            "T2": [(((1 << 32) - (1 << 24) + (bp << 17)) * k - (1 << 48) + (1 << 33)) % (1 << 34) for bp, k in enumerate(k2)],
            "c3": [k - (1 << 23) + 256 for k in k3],
            "T3": [(((1 << 48) - (1 << 33) + (gp << 26)) * k - (1 << 71) + (1 << 49)) % (1 << 50) for gp, k in enumerate(k3)],
            "ln2": ln_scaled(2, 1), "L1": [ln_scaled(512, k) for k in k1], "L2": [ln_scaled(1 << 16, k) for k in k2],
            "L3": [ln_scaled(1 << 23, k) for k in k3],
            "F": [round(Fraction(-3 * (h * h << 28) + h ** 3, 3 << 10)) for h in range(-128, 128)]}


def log_rn(C, x):
    """RN(ln(x)), the module's construction."""
    k = _log_tables()
    X = fp.unpack(C, x)
    padded = [ZERO] * 8 + X.sig
    _, lz = lzc(C, padded)
    M = C.commit(fp.shl(C, padded, lz)[8:31])                          # x = (1 + M 2^-23) 2^E for every x != 0
    Eu = C.commit(add(C, X.e_eff, [NOT(b) for b in lz], width=9))      # E + 158
    mono1 = monomials(C, M[15:])
    U1 = C.commit(stage(C, mono1, k["k1"], M[:15], k["T1"], (), 0, 25))
    mono2 = monomials(C, U1[17:])
    m2 = U1[:17]
    U2 = C.commit(stage(C, mono2, k["c2"], m2, k["T2"], [(m2, 16, False), (m2, 8, True)], 0, 34))
    mono3 = monomials(C, U2[26:])
    m3 = U2[:26]
    U3 = C.commit(stage(C, mono3, k["c3"], m3, k["T3"], [(m3, 23, False), (m3, 8, True)], 11, 39))
    mono4 = monomials(C, U3[31:])
    d = U3[13:31]                                                       # delta = u3 - H, at 2^-47
    # ln x at 2^-LF, 8 integer bits, two's complement
    S = Sum(LF + 8)
    for kk, sgn in naf(k["ln2"]):
        (S.add if sgn > 0 else S.sub)(Eu, kk)
    S.const -= 158 * k["ln2"]
    S.table(C, mono1, k["L1"])
    S.table(C, mono2, k["L2"])
    S.table(C, mono3, k["L3"])
    S.add(U3, 17)
    S.const -= 1 << 55
    pm, consts = pm_rows(C, mono4, [256 - h for h in range(256)], d)  # -2 H delta = 2 (256 - h) delta - 256 delta
    for bits, sh in pm:
        S.add(bits, sh)
    S.sub(d, 8)
    S.table(C, mono4, [f + q for f, q in zip(k["F"], consts)])
    for i in range(18):                                                 # -delta^2 / 2, its columns from 2^-LF
        if 2 * i >= 18:
            S.sub([d[i]], 2 * i - 18)
        for j in range(max(i + 1, 17 - i), 18):
            S.sub([C.AND(d[i], d[j])], i + j - 17)
    T = S.total(C)
    sign = T[-1]
    V = [b ^ sign for b in T[:-1]]                                      # |ln x|, ones' complement
    az, lz2 = lzc(C, V[LF - 25:LF + 7])                                 # its top bit at 2^(6 - lz2)
    y = V[LF - 48:LF + 7]
    for kk in reversed(range(5)):
        sh = 1 << kk
        y = [w ^ C.AND(lz2[kk], w ^ y[j - sh]) if j >= sh else C.AND(NOT(lz2[kk]), w) for j, w in enumerate(y)]
    ex = [C.AND(NOT(az), b) for b in add(C, const_bits(102, 8), [NOT(b) for b in lz2], width=8)]   # 133 - lz2
    word = add(C, y[31:54] + ex, [y[30]], width=31) + [sign]
    # specials
    nan = OR(C, X.nan, C.AND(X.s, NOT(X.zero)))
    sp = OR(C, nan, OR(C, X.zero, X.inf))
    keep = NOT(sp)
    return ([C.AND(keep, b) for b in word[:22]] + [nan ^ C.AND(keep, word[22])] + [sp ^ C.AND(keep, b) for b in word[23:31]]
            + [X.zero ^ C.AND(keep, word[31])])


# --- libdevice's logf and log1pf ------------------------------------------------------------------------------------------------

INF, NEG_INF, NEG_ZERO, QNAN = 0x7F800000, 0xFF800000, 0x80000000, 0x7FFFFFFF
ONE_BITS, LN2_BITS, TWO_P23_BITS = 0x3F800000, 0x3F317218, 0x4B000000
#: the NaN word of a NaN result on the GPU, and of a negative operand on the host
LOG_NAN, LOG_INVALID_NAN = 0x7FFFFFFF, 0xFFC00000
#: libdevice's polynomial coefficients, in Horner order
LOGF_POLY = (0xBE055027, 0x3E1039F6, 0xBDF8CDCC, 0x3E0F2955, 0xBE2AD8B9, 0x3E4CED0B, 0xBE7FFF22, 0x3EAAAA78)
LOG1PF_POLY = (0xBD39BF78, 0x3DD80012, 0xBE0778E0, 0x3E146475, 0xBE2A68DD, 0x3E4CAF9E, 0xBE800042, 0x3EAAAAE6)






def _c(value: int, width: int = 32):
    return const_bits(value & ((1 << width) - 1), width)


def _int_f32(C, k):
    """The f32 word of the two's-complement integer ``k`` (LSB first, at most 24 bits): exact, +0 for zero."""
    mag = fp.neg_if(C, k, k[-1])
    return fp.round_f32(C, k[-1], _c(126 + len(k), 9), 0, mag, ZERO, underflow=False)


def _canon_nan(C, r):
    nan = C.AND(and_reduce(C, r[23:31]), or_reduce(C, r[:23]))
    return select(C, nan, _c(LOG_NAN), r)


def _poly(C, coeffs, f):
    """libdevice's Horner tail: ``((c0 f + c1) f + ... ) f - 0.5``, times f, plus f (FTZ FMAs)."""
    r = f32_fma_ftz(C, _c(coeffs[0]), f, _c(coeffs[1]))
    for k in coeffs[2:]:
        r = f32_fma_ftz(C, r, f, _c(k))
    r = f32_fma_ftz(C, r, f, _c(0xBF000000))
    r = f32_mul_ftz(C, r, f)
    return f32_fma_ftz(C, r, f, f)


def nv_logf(C, a, gpu: bool = True, ftz: bool = True):
    """libdevice ``__nv_logf`` with FTZ, every NaN result 0x7FFFFFFF. Without ``gpu``, a NaN operand gives its own word
    quieted and any other operand below zero 0xFFC00000; every other word is the same. Without ``ftz``, the build with no
    flush-to-zero, whose 2^23 scaling of an input below FLT_MIN is `fp.f32_mul`'s."""
    s, e = a[31], a[23:31]
    nan = C.AND(and_reduce(C, e), or_reduce(C, a[:23]))
    small = mux(C, s, [NOT(nan)], [NOT(or_reduce(C, e))])[0]      # a < FLT_MIN as values (every negative, +0, subnormals)
    a2 = select(C, small, (f32_mul_ftz if ftz else fp.f32_mul)(C, a, _c(TWO_P23_BITS)), a)
    e9 = sub(C, a2, _c(1059760811), 32)[0][23:]                   # (a2 - 0x3F2AAAAB) & 0xFF800000, as a 9-bit integer
    m = a2[:23] + sub(C, a2[23:], e9, 9)[0]
    k = sub(C, e9 + [e9[8]], [small, small, small, ZERO, small] + [ZERO] * 5, 10)[0]   # fma(f32(e), 2^-23, small ? -23 : 0)
    f = f32_add_ftz(C, m, _c(0xBF800000))
    r = f32_fma_ftz(C, _int_f32(C, k), _c(LN2_BITS), _poly(C, LOGF_POLY, f))
    s2, e2_max, m2_any = a2[31], and_reduce(C, a2[23:31]), or_reduce(C, a2[:23])
    big = OR(C, s2, e2_max)                                          # a2 >= 0x7F800000: -inf + inf (a NaN) unless a2 = +inf
    pinf = C.AND(C.AND(NOT(s2), e2_max), NOT(m2_any))
    if gpu:
        special = select(C, pinf, _c(INF), _c(LOG_NAN))
    else:
        special = select(C, C.AND(e2_max, m2_any), a2[:22] + [ONE] + a2[23:], select(C, s2, _c(LOG_INVALID_NAN), _c(INF)))
    r = select(C, big, special, r)
    r = select(C, NOT(OR(C, or_reduce(C, a2[23:31]), m2_any)), _c(NEG_INF), r)
    return _canon_nan(C, r) if gpu else r


def nv_log1pf(C, a):
    """libdevice ``__nv_log1pf`` with FTZ (``__fadd_rz(a, 1)`` toward zero), every NaN result
    0x7FFFFFFF."""
    sw = ftz(C, fp.f32_add(C, ftz(C, a), _c(ONE_BITS), rz=True))
    e9 = sub(C, sw, _c(1061158912), 32)[0][23:]                   # (s - 0x3F400000) & 0xFF800000, as a 9-bit integer
    m1 = a[:23] + sub(C, a[23:], e9, 9)[0]
    t = [ZERO] * 23 + sub(C, _c(1082130432 >> 23, 9), e9, 9)[0]
    u = f32_add_ftz(C, m1, f32_fma_ftz(C, _c(0x3E800000), t, _c(0xBF800000)))
    r = f32_fma_ftz(C, _int_f32(C, e9), _c(LN2_BITS), _poly(C, LOG1PF_POLY, u))   # f32(e) * 2^-23 = e9 exactly
    s, e_max = a[31], and_reduce(C, a[23:31])
    m_any = or_reduce(C, a[:23])
    _, over_one = sub(C, _c(0x3F800000, 31), a[:31], 31)             # |a| > 1
    special = OR(C, C.AND(NOT(s), e_max), C.AND(s, over_one))      # a >= 0x7F800000 and i32(a) > i32(0xBF800000)
    pinf = C.AND(C.AND(NOT(s), e_max), NOT(m_any))
    r = select(C, special, select(C, pinf, _c(INF), _c(LOG_NAN)), r)
    r = select(C, C.AND(s, NOT(OR(C, or_reduce(C, a[23:31]), m_any))), _c(NEG_ZERO), r)
    return _canon_nan(C, r)


# --- MUFU.LG2 ---------------------------------------------------------------------------------------------------------------------

LG2_TABLE = "mufu_lg2.json"
LG2_FORMAT = "verity/mufu-lg2-quadratic/v1"


@cache
def lg2_table() -> dict:
    """`mufu_lg2.json`, its format checked."""
    data = json.loads((resources.files(__package__) / LG2_TABLE).read_text())
    if data.get("format") != LG2_FORMAT:
        raise ValueError(f"{LG2_TABLE}: unknown format {data.get('format')!r}")
    return data


@cache
def lg2_fit(c0: str = "C0") -> Fit:
    """The interpolator with the table's C0 (the primitive's) or its other end ``C0_max``."""
    return Fit("lg2", {**lg2_table(), "C0": lg2_table()[c0]})


#: v's bits: log2(1.m) < 1 in units of 2^-36
FRACTION_BITS = 36


@cache
def _lg2_sums() -> np.ndarray:
    """S = C0 + C1 u + (C2 Q(u)) << square_shift at every mantissa (int64, by segment then offset); v = S >> shift."""
    f = lg2_fit()
    u = np.arange(1 << f.nb, dtype=np.int64)
    q = f.square(u)
    c0, c1, c2 = (np.asarray(c, np.int64)[:, None] for c in (f.C0, f.C1, f.C2))
    return c0 + c1 * u + ((c2 * q) << f.square_shift)


@cache
def _lg2_plan() -> tuple[tuple[int, int, int], tuple[tuple[int, int], ...], tuple[tuple[int, ...], ...]]:
    """((K1, K2, W), pairs, sums): the digit counts of C1 and C2, the bits W of 2S, and the segment functions (C1's digit signs,
    C2's, C0's W folded bits) as `_shared_sums` of their algebraic normal forms over the segment bits.  The sum is checked
    nonnegative at every mantissa and v below 2^36, so the circuit's ``t << 36 | v`` is the model's."""
    f = lg2_fit()
    S = _lg2_sums().reshape(-1)
    if S.min() < 0 or S.max() >> f.shift >= 1 << FRACTION_BITS:
        raise ValueError(f"{LG2_TABLE}: v leaves [0, 2^{FRACTION_BITS}) at a mantissa")
    Wd = int(2 * S.max()).bit_length()
    c0, rows, Ks = [2 * c for c in f.C0], [], []
    for n, cs, at in ((f.nb, f.C1, 0), (2 * f.nb - f.p, f.C2, f.square_shift)):
        K, B = BM._digits(cs)
        Ks.append(K)
        rows += [[1 - ((b >> k) & 1) for b in B] for k in range(K)]
        c0 = [c - (((1 << n) - 1) * ((((1 << K) - 1) ^ b) + 1) << at) for c, b in zip(c0, B)]
    rows += [[(c >> j) & 1 for c in c0] for j in range(Wd)]
    anf = np.array(rows, dtype=np.uint8)
    for i in range(f.bits - f.nb):
        anf = anf.reshape(len(rows), -1, 2, 1 << i)
        anf[:, :, 1, :] ^= anf[:, :, 0, :]
    pairs, sums = BM._shared_sums(anf.reshape(len(rows), -1))
    return (Ks[0], Ks[1], Wd), pairs, sums


def lg2_fraction(C, m, keep):
    """v(m) on bits (`FRACTION_BITS`, LSB first), 0 where ``keep`` is not."""
    f = lg2_fit()
    (K1, K2, Wd), pairs, sums = _lg2_plan()
    u = list(m[:f.nb])
    terms = BM._monomials(C, m[f.nb:])
    for a, b in pairs:
        terms.append(terms[a] ^ terms[b])
    fns = [BM._xor_all(terms[i] for i in s) for s in sums]
    cols: list[list] = [[] for _ in range(Wd)]
    # 2 c x = sum_k (x XOR n_k) 2^k + ~x - (2^len(x) - 1)(N + 1), the constant folded into C0 (core's `table_word`)
    for x, n, at in ((u, fns[:K1], 0), (BM.truncated_square(C, u, f.p), fns[K1:K1 + K2], f.square_shift)):
        for k, n_k in enumerate(n):
            for j, b in enumerate(x):
                if j + k + at < Wd:
                    cols[j + k + at].append(b ^ n_k)
        for j, b in enumerate(x):
            if j + at < Wd:
                cols[j + at].append(NOT(b))
    for j, b in enumerate(fns[K1 + K2:]):
        cols[j].append(b)
    v = compress_columns(C, cols)[f.shift + 1:Wd]
    return [C.AND(keep, b) for b in v] + [ZERO] * (FRACTION_BITS - len(v))


def mufu_lg2(C, x):
    """lg2.approx.ftz.f32: MUFU.LG2 of the f32 word x."""
    s, E, m = x[31], list(x[23:31]), list(x[:23])
    lo7 = and_reduce(C, E[:7])
    e_max = C.AND(E[7], lo7)
    neg = NOT(OR(C, E[7], lo7))                                   # E < 127
    e_zero = NOT(or_reduce(C, E))
    m_nz = or_reduce(C, m)
    t = add(C, E[:7], [], ONE, width=7)                           # (E + 1) mod 128
    L = [ZERO] * (64 - FRACTION_BITS - 7) + [b ^ neg for b in lg2_fraction(C, m, OR(C, m_nz, neg)) + t]
    az, lz = lzc(C, L)
    body = shl_window(C, L, lz, 40, 63) + sub(C, const_bits(133, 8), lz + [ZERO] * (8 - len(lz)), 8)[0] + [neg]
    return BM._word(C, [(e_zero, const_bits(NEG_INF, 32)), (s, const_bits(QNAN, 32)),
                        (e_max, mux(C, m_nz, const_bits(QNAN, 32), const_bits(INF, 32))), (az, const_bits(0, 32))], body)


LG2_OFFSET_BITS, LG2_SQUARE_FROM, LG2_SHIFT, LG2_SCALE = 17, 19, 2, -36


#: (C0, C1, C2) per segment g = m >> 17
LG2_COEFFS = (
    (29509, 47272, -1454), (6148432709, 46545, -1410), (12203000645, 45840, -1370), (18166489925, 45156, -1330),
    (24041640773, 44492, -1292), (29831013189, 43847, -1254), (35537077061, 43221, -1220), (41162191685, 42612, -1184),
    (46708667205, 42020, -1152), (52178604869, 41444, -1118), (57574130501, 40884, -1088), (62897230661, 40339, -1060),
    (68149822277, 39809, -1036), (73333732165, 39292, -1008), (78450783045, 38788, -982), (83502646085, 38297, -958),
    (88490939205, 37818, -932), (93417288517, 37351, -910), (98283180869, 36896, -890), (103090078533, 36451, -866),
    (107839419205, 36018, -850), (112532534085, 35594, -828), (117170770757, 35180, -808), (121755394885, 34776, -792),
    (126287618885, 34380, -770), (130768622405, 33994, -754), (135199564613, 33616, -736), (139581543237, 33247, -722),
    (143915623237, 32886, -708), (148202869573, 32532, -692), (152444248901, 32186, -678), (156640731973, 31847, -662),
    (160793285445, 31516, -652), (164902798149, 31191, -638), (168970179397, 30872, -622), (172996260677, 30561, -614),
    (176981869381, 30255, -600), (180927816517, 29955, -586), (184834904901, 29662, -578), (188703847237, 29374, -566),
    (192535413573, 29091, -552), (196330328901, 28814, -542), (200089273157, 28542, -532), (203812897605, 28276, -524),
    (207501906757, 28014, -514), (211156931397, 27757, -506), (214778549061, 27505, -498), (218367394629, 27257, -488),
    (221924049733, 27013, -476), (225449096005, 26774, -468), (228943086405, 26540, -464), (232406541125, 26309, -454),
    (235840037701, 26082, -446), (239244047173, 25859, -438), (242619102021, 25640, -432), (245965656901, 25424, -422),
    (249284195141, 25213, -418), (252575208261, 25004, -408), (255839150917, 24799, -402), (259076424517, 24598, -398),
    (262287512389, 24399, -390), (265472783173, 24204, -384), (268632675141, 24012, -378), (271767585605, 23823, -372),
)


#: the columns of 2v (2v < 2^39 on every mantissa), and the low bits of 2v below G
LG2_COLUMNS, LG2_DROP = 39, 1 + LG2_SHIFT


LG2_SEGMENT_BITS = 23 - LG2_OFFSET_BITS


LG2_SQUARE_BITS = 2 * LG2_OFFSET_BITS - LG2_SQUARE_FROM


@cache
def _mantissa_plan() -> tuple[tuple[int, int], tuple[tuple[int, ...], ...]]:
    """The segment functions of `table_word`'s encoding for `LG2_COEFFS`: the digit signs n_k of C1 (K1 of them), of
    C2 (K2), then the 39 bits of 2 C0 with the digits' constants folded in, each as the monomials of the segment bits in its
    algebraic normal form; and (K1, K2)."""
    c0 = [2 * c for c, _, _ in LG2_COEFFS]
    rows, Ks = [], []
    for n, cs in ((LG2_OFFSET_BITS, [c for _, c, _ in LG2_COEFFS]), (LG2_SQUARE_BITS, [c for _, _, c in LG2_COEFFS])):
        K, B = BM._digits(cs)
        Ks.append(K)
        rows += [[1 - ((b >> k) & 1) for b in B] for k in range(K)]
        c0 = [c - ((1 << n) - 1) * ((((1 << K) - 1) ^ b) + 1) for c, b in zip(c0, B)]
    rows += [[(c >> j) & 1 for c in c0] for j in range(LG2_COLUMNS)]
    for r in rows:
        for i in range(LG2_SEGMENT_BITS):
            for g in range(len(r)):
                if g >> i & 1:
                    r[g] ^= r[g ^ (1 << i)]
    return (Ks[0], Ks[1]), tuple(tuple(g for g, a in enumerate(r) if a) for r in rows)


def mufu_lg2_mantissa(C, x):
    """log2 of x's mantissa alone: the interpolant G as one carry-save sum, then G 2^-36 rounded toward zero, +0 at m = 0."""
    (K1, K2), anf = _mantissa_plan()
    m = list(x[:23])
    u = m[:LG2_OFFSET_BITS]
    terms = BM._monomials(C, m[LG2_OFFSET_BITS:])
    fns = [BM._xor_all(terms[i] for i in r) for r in anf]
    cols: list[list] = [[] for _ in range(LG2_COLUMNS)]
    for v, signs in ((u, fns[:K1]), (BM.truncated_square(C, u, LG2_SQUARE_FROM), fns[K1:K1 + K2])):
        for k, n_k in enumerate(signs):
            for j, b in enumerate(v):
                if j + k < LG2_COLUMNS:
                    cols[j + k].append(b ^ n_k)
        for j, b in enumerate(v):
            cols[j].append(NOT(b))
    for j, b in enumerate(fns[K1 + K2:]):
        cols[j].append(b)
    G = compress_columns(C, cols)[LG2_DROP:LG2_COLUMNS]
    top = [ZERO] * (64 - len(G)) + list(G)
    _, z = lzc(C, top)
    mant = shl_window(C, top, z, 40, 63)
    exp, _ = sub(C, const_bits(len(G) - 1 + 127 + LG2_SCALE, 8), z, 8)
    # m = 0 from the NOTs of u the sum reads and the segment bits' zero test, the XOR of all their monomials (no AND), so that
    # no AND repeats a monomial or a product of the square
    nz = NOT(and_reduce(C, [NOT(b) for b in u] + [BM._xor_all(terms)]))
    return [C.AND(nz, b) for b in mant + exp] + [ZERO]



# --- libdevice's log2f ---------------------------------------------------------------------------------------------------------

LOG2F_OFFSET, LOG2F_MASK, LOG2F_LOG2E = -0x3F3504F3 & 0xFFFFFFFF, 0xFF800000, 0x3FB8AA3B
LOG2F_POLY = (0x3DC6B27F, 0xBE2C7F30, 0x3E2FCF2A, 0xBE374E43, 0x3E520BF4, 0xBE763C8B, 0x3E93BF99, 0xBEB8AA49, 0x3EF6384A,
              0xBF38AA3B)


def log2f(o, x):
    """libdevice's log2f over the steps ``o`` (`operations.steps.TypedOps`): x below 2^-126 scaled by 2^23, its exponent and
    its mantissa about sqrt(1/2) split by integer steps, a degree-10 polynomial in the mantissa less one."""
    p0 = o.geu(x, o.word(0x00800000))
    xs = o.sel(p0, x, o.mul(x, o.word(TWO_P23_BITS)))
    e = o.iand(o.iadd(xs, o.word(LOG2F_OFFSET)), o.word(LOG2F_MASK))
    f = o.add(o.isub(xs, e), o.word(0xBF800000))
    p = o.fma(f, o.word(LOG2F_POLY[0]), o.word(LOG2F_POLY[1]))
    for c in LOG2F_POLY[2:]:
        p = o.fma(f, p, o.word(c))
    ef = o.fma(o.i2f(e), o.word(0x34000000), o.sel(p0, o.word(0), o.word(0xC1B80000)))
    y = o.add(ef, o.fma(f, o.word(LOG2F_LOG2E), o.mul(f, o.mul(f, p))))
    y = o.sel(o.uge(xs, o.word(INF)), o.fma(xs, o.word(INF), o.word(INF)), y)
    return o.sel(o.eq(xs, o.word(0)), o.word(NEG_INF), y)
