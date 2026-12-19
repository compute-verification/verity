"""tanh on bits, correctly rounded: RN(tanh(x)) for an f32 by fixed-point exp and division, and the bf16 function
bf16(RN32(tanh(f32(x)))) as bands of its table.
"""
from __future__ import annotations

from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from functools import lru_cache

from verity.circuits.boolean.forms import (
    NOT,
    ONE,
    ZERO,
    add,
    and_reduce,
    compress_columns,
    const_bits,
    lzc,
    multiply,
    mux,
    or_reduce,
    shl_window,
    sub,
)
from verity.circuits.ops.fp32 import BF16_NAN_F2FP, F32_NAN, bf16_to_f32_bits, f32_to_bf16_rn_bits
from verity.circuits.silicon import fp

from operations.math.correctly_rounded import tanh_rn

__all__ = ["TANH_FN", "tanh_bf16", "tanh_f32"]

#: below LO tanh rounds to x, and from HI to ±1
TANH_RN_LO, TANH_RN_HI = 0x39B89BA3, 0x41102CB4


#: (F, N) of the f32 tanh's core
TANH_FN = (72, 36)


#: |x|'s exponent field is EXP_LO..EXP_LO + 15 on [LO, HI); Y = 2|x| 2^34 = (1.m) << (e - EXP_LO)
EXP_LO = 115


#: quotient bits: tanh|x| >= tanh(LO) > 2^-12, so q's leading one is at bit 24 or above and q carries a round bit
QBITS = 36


@lru_cache(maxsize=None)
def constants(F: int, N: int) -> tuple[int, tuple[int, ...]]:
    """(floor(ln 2 2^F), (round(ln(1 + 2^-i) 2^F) for i = 1..N))."""
    with localcontext() as ctx:
        ctx.prec = 120
        s = Decimal(2) ** F
        ln2 = int((Decimal(2).ln() * s).to_integral_value(ROUND_FLOOR))
        cs = tuple(int(((1 + Decimal(2) ** -i).ln() * s).to_integral_value(ROUND_HALF_EVEN)) for i in range(1, N + 1))
    return ln2, cs


def _y(a: int) -> int:
    return ((a & 0x7FFFFF) | 0x800000) << ((a >> 23) - EXP_LO)


def _k(yt: int) -> int:
    return (yt * 369) >> 14


@lru_cache(maxsize=None)
def bounds(F: int, N: int) -> tuple[int, int, tuple[int | None, ...], int]:
    """(the largest k, the largest R, per step the largest R before it (None: no R reaches c_i, the step is dropped), the largest
    E) over [LO, HI), exactly: R's and E's widths come from these, so no bit is dropped that a word of the region sets."""
    ln2, cs = constants(F, N)
    y0, y1 = _y(TANH_RN_LO), _y(TANH_RN_HI - 1)
    kmax, rmax = 0, 0
    for yt in range(y0 >> 28, (y1 >> 28) + 1):
        lo, hi, k = max(yt << 28, y0), min(((yt + 1) << 28) - 1, y1), _k(yt)
        if (lo << (F - 34)) < k * ln2:
            raise ValueError(f"R < 0 at Y = {lo:#x}")
        kmax, rmax = max(kmax, k), max(rmax, (hi << (F - 34)) - k * ln2)
    steps, b, e = [], rmax, 1 << F
    for i, c in enumerate(cs, 1):
        if b < c:
            steps.append(None)
            continue
        steps.append(b)
        b, e = max(b - c, c - 1), e + (e >> i)
    return kmax, rmax, tuple(steps), e + ((e * b) >> F)


def _times_const(C, x, c: int):
    """x * c for the constant c: x's bits at each of c's set bits, carry-saved."""
    cols = [[] for _ in range(len(x) + c.bit_length())]
    for s in range(c.bit_length()):
        if c >> s & 1:
            for j, b in enumerate(x):
                cols[j + s].append(b)
    return compress_columns(C, cols)


def _onehot(C, k, n: int):
    """[k == v for v in range(n)] for the 5-bit k: a 2-bit and a 3-bit decoder, one AND per output."""
    lit = [(NOT(b), b) for b in k]
    lo = [C.AND(lit[0][v & 1], lit[1][v >> 1]) for v in range(4)]
    hi = [C.AND(C.AND(lit[2][v & 1], lit[3][v >> 1 & 1]), lit[4][v >> 2]) for v in range(8)]
    return [C.AND(lo[v & 3], hi[v >> 2]) for v in range(n)]


def tanh_core(C, a, F: int, N: int):
    """The 31 bits of RN32(tanh(|x|)) for the f32 magnitude ``a`` (31 bits, LSB first) in [LO, HI); any word outside it gives
    some 31 bits."""
    ln2, cs = constants(F, N)
    kmax, rmax, steps, emax = bounds(F, N)
    m, e = list(a[:23]) + [ONE], list(a[23:31])
    y = shl_window(C, m, add(C, e[:4], const_bits(-EXP_LO % 16, 4), width=4), 0, 39)
    k = _times_const(C, y[28:39], 369)[14:19]
    r, _ = sub(C, [ZERO] * (F - 34) + y, _times_const(C, k, ln2), F + 5)
    r = r[:rmax.bit_length()]
    ev, ew = 1 << F, F + 1
    big = list(const_bits(ev, ew))
    for i, (b, c) in enumerate(zip(steps, cs), 1):
        if b is None:
            continue
        w = b.bit_length()
        d, borrow = sub(C, r, const_bits(c, w), w)
        take = NOT(borrow)
        r = mux(C, take, d, r)[:max(b - c, c - 1).bit_length()]
        ev = ev + (ev >> i)
        ew = ev.bit_length()
        big = add(C, big, [C.AND(take, x) for x in big[i:]], width=ew)
    big = add(C, big, multiply(C, big, r)[F:], width=emax.bit_length())
    oh = [ZERO] * (F + 1)
    for v, bit in enumerate(_onehot(C, k, kmax + 1)):
        oh[F - v] = bit
    wd = (emax + (1 << F)).bit_length()
    num, _ = sub(C, big, oh, wd)
    den = add(C, big, oh, width=wd)
    w = wd + 2
    rem, s, q = num + [ZERO] * 2, ZERO, []
    for _ in range(QBITS):
        rem = add(C, [ZERO] + rem[:w - 1], [x ^ NOT(s) for x in den + [ZERO] * 2], cin=NOT(s), width=w)
        s = rem[w - 1]
        q.append(NOT(s))
    q = q[::-1]
    _, lz = lzc(C, q[QBITS - 16:])
    sh = shl_window(C, q, lz, QBITS - 25, QBITS)
    expo, _ = sub(C, const_bits(126, 8), lz, 8)
    return add(C, sh[1:24] + expo, [], cin=sh[0], width=31)


def tanh_f32(C, x, F: int, N: int):
    """RN(tanh(x)) of the f32 word x (32 bits, LSB first), the core at (F, N)."""
    a, s = list(x[:31]), x[31]
    nan = NOT(sub(C, a, const_bits(0x7F800001, 31), 31)[1])
    sat = NOT(sub(C, a, const_bits(TANH_RN_HI, 31), 31)[1])
    small = sub(C, a, const_bits(TANH_RN_LO, 31), 31)[1]
    mag = mux(C, small, a, tanh_core(C, a, F, N))
    mag = mux(C, sat, const_bits(0x3F800000, 31), mag)
    mag = mux(C, nan, const_bits(F32_NAN, 31), mag)
    return mag + [C.AND(s, NOT(nan))]


#: the exponent fields the table covers, even to odd, so a row is one exponent pair
TANH_BAND = (122, 129)


def _blocks(ks) -> dict[int, int]:
    out: dict[int, int] = {}
    for k in ks:
        out[k >> 2] = out.get(k >> 2, 0) | 1 << (k & 3)
    return out


def band(C, g, table, rows, signed: bool = True):
    """The 15 magnitude bits ``table`` gives the bf16 word g (LSB first) on the band ``rows``, zero off it.

    ``rows`` are (sign, e0) with e0 even, each the exponent pair (e0, e0 + 1) of that sign (any sign when not ``signed``), and
    ``table[m | (e mod 16) << 7 | sign << 11]`` is the magnitude at g = (sign, e, m).  The table is a multiplexer over constant
    bits: g's mantissa and lowest exponent bit decode to 256 one-hot minterms and each row to one minterm; each output bit of a row
    is one AND of the row's minterm with a fixed XOR of low minterms (or its complement, whichever has fewer terms), the XOR a
    chain over blocks of four in ascending order with each block's part a chain over its minterms, so equal parts and equal
    prefixes are one wire."""
    m, e, s = g[:7], g[7:15], g[15]
    lo = fp.decode(C, list(m) + [e[0]])
    hi = fp.decode(C, list(e[1:4]) + ([s] if signed else []))
    nibble = {n: and_reduce(C, [e[7 - i] if n >> 3 - i & 1 else NOT(e[7 - i]) for i in range(4)])
              for n in sorted({e0 >> 4 for _, e0 in rows})}
    parts: dict = {}

    def part(b: int, mask: int):
        if (b, mask) not in parts:
            top = mask.bit_length() - 1
            rest = mask ^ 1 << top
            parts[(b, mask)] = part(b, rest) ^ lo[4 * b + top] if rest else lo[4 * b + top]
        return parts[(b, mask)]

    out = [ZERO] * 15
    for sign, e0 in rows:
        h = (e0 & 0xF) >> 1 | (sign << 3 if signed else 0)
        row = C.AND(hi[h], nibble[e0 >> 4])
        for j in range(15):
            ones = [k for k in range(256) if table[h << 8 | k] >> j & 1]
            if len(ones) == 256:
                out[j] = out[j] ^ row
            elif ones:
                blocks, zeros = _blocks(ones), _blocks(sorted(set(range(256)) - set(ones)))
                pick, flip = (blocks, False) if len(blocks) <= len(zeros) else (zeros, True)
                col = None
                for b in sorted(pick):
                    col = part(b, pick[b]) if col is None else col ^ part(b, pick[b])
                out[j] = out[j] ^ C.AND(row, NOT(col) if flip else col)
    return out


def _tanh_word(x: int) -> int:
    return f32_to_bf16_rn_bits(tanh_rn(bf16_to_f32_bits(x)), BF16_NAN_F2FP)


@lru_cache(maxsize=None)
def tanh_table() -> tuple[int, ...]:
    """``tanh_bf16(x) & 0x7FFF`` for every x >= 0 on tanh's band (tanh is odd), at index ``m | (e mod 16) << 7``; 0 off it."""
    out = [0] * (1 << 11)
    for e in range(TANH_BAND[0], TANH_BAND[1] + 1):
        for m in range(128):
            out[m | (e & 0xF) << 7] = _tanh_word(e << 7 | m)
    return tuple(out)


def _set(bits, word: int, flag):
    """``bits`` with ``flag`` XORed into each bit that is set in ``word``: the constant ``word`` where every other term is zero."""
    return [x ^ flag if word >> j & 1 else x for j, x in enumerate(bits)]


def tanh_bf16(C, x):
    """``bf16(RN32(tanh(f32(x))))`` for a 16-bit x (LSB first)."""
    m, e, s = list(x[:7]), list(x[7:15]), x[15]
    nan = C.AND(and_reduce(C, e), or_reduce(C, m))
    _, below = sub(C, e, const_bits(TANH_BAND[0], 8), 8)
    _, under = sub(C, e, const_bits(TANH_BAND[1] + 1, 8), 8)
    one = C.AND(NOT(under), NOT(nan))                                      # e >= 130: +-1
    rows = [(0, e0) for e0 in range(TANH_BAND[0], TANH_BAND[1] + 1, 2)]
    mag = [y ^ C.AND(below, z) for y, z in zip(band(C, x, tanh_table(), rows, signed=False), x[:15])]
    return _set(_set(mag, 0x3F80, one), BF16_NAN_F2FP, nan) + [C.AND(s, NOT(nan))]


