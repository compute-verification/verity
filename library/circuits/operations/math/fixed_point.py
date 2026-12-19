"""Fixed-point arithmetic on bits for the correctly rounded functions: products by a constant and by a table, tables as the
XOR of their index's monomials, and sums of weighted bits. A product drops the partial products a few columns below its unit
and adds back their bound, so it is its floor or one more."""
from __future__ import annotations

import decimal

import numpy as np
from verity.circuits.boolean.forms import NOT, ONE, ZERO, compress_columns, const_bits, sub

__all__ = ["DEC", "Sum", "anf_table", "floor_scaled", "ge_const", "monomials", "naf", "pm_rows", "square", "stage", "tab_mul",
           "times_const", "trim", "xor_all"]

DEC = decimal.Context(prec=120)


def floor_scaled(v: decimal.Decimal, bits: int) -> int:
    return int(DEC.multiply(v, decimal.Decimal(2) ** bits).to_integral_value(rounding=decimal.ROUND_FLOOR))


def naf(c: int) -> list[tuple[int, int]]:
    """``c``'s non-adjacent form: (k, ±1) with c = sum d 2^k."""
    out, k = [], 0
    while c:
        if c & 1:
            d = 2 - (c & 3)
            out.append((k, d))
            c -= d
        c >>= 1
        k += 1
    return out


def times_const(C, x, c: int, low: int = 0):
    """``floor(x * c / 2^low)`` or one more, for an unsigned word x and a constant c >= 0: a row per digit of c's
    non-adjacent form (x, or ~x and a constant for a -1), each row's bits below column ``low - 8`` left out and their bound
    added back, so the sum never falls below x c and exceeds it by less than (digits + 1) 2^(low - 8) < 2^low."""
    n = len(x)
    width = n + c.bit_length() + 1
    cols: list[list] = [[] for _ in range(width)]
    digits = naf(c)
    cut = max(0, low - 8)
    const = (len(digits) + 1) << cut if cut else 0
    for k, d in digits:
        row = x if d > 0 else [NOT(b) for b in x]
        if d < 0:
            const += (1 << k) - (1 << (n + k))
        for i, b in enumerate(row):
            if i + k >= cut:
                cols[i + k].append(b)
    const %= 1 << width
    for j in range(cut, width):
        if const >> j & 1:
            cols[j].append(ONE)
    return compress_columns(C, cols[cut:])[low - cut:width - cut]


def xor_all(terms):
    terms = list(terms)
    if not terms:
        return ZERO
    while len(terms) > 1:
        terms = [terms[i] ^ terms[i + 1] for i in range(0, len(terms) - 1, 2)] + terms[len(terms) - len(terms) % 2:]
    return terms[0]


def monomials(C, idx):
    """The 2^|idx| products of subsets of ``idx``'s bits (mask i: the bits set in i), one AND each beyond the bits."""
    m = [ONE]
    for b in idx:
        m += [C.AND(x, b) for x in m]
    return m


def anf_table(mono, values, width: int):
    """``values[idx]``'s low ``width`` bits, each the XOR of the monomials ``mono`` of its algebraic normal form."""
    tt = np.array([[(v >> j) & 1 for v in values] for j in range(width)], dtype=np.uint8)
    h = 1
    while h < len(values):
        tt = tt.reshape(width, -1, 2, h)
        tt[:, :, 1, :] ^= tt[:, :, 0, :]
        h *= 2
    return [xor_all(mono[i] for i in np.flatnonzero(row)) for row in tt.reshape(width, len(values))]


def tab_mul(C, mono, cs, x, cut: int, plus=None, rows=()):
    """``floor((c x + p 2^cut + sum rows) / 2^cut)`` or one more, for the tables c = ``cs[idx]`` and p = ``plus[idx]`` of the
    index whose monomials are ``mono``, an unsigned word x and ``rows`` (bits, shift) addends. With 2c + 1 = sum_k (1 - 2
    n_k) 2^k (k < KK, N = sum_k n_k 2^k a table too), 2 c x = sum_k (x XOR n_k) 2^k + ~x - (2^|x| - 1)(N + 1): every
    partial-product row is a table bit XORed into x, and the rest one table row, so only the sum's full adders are ANDs.
    Each row's bits below column ``cut - 7`` of 2cx are left out and their bound added back (`times_const`). x and both
    tables are committed (a Flock row a bit, no gate), so a partial product is two committed bits, not a table bit's
    hundreds of monomials or an adder output's form, in every full adder it reaches."""
    x = C.commit(x)
    n = len(x)
    plus = plus or [0] * len(cs)
    KK = max((2 * c + 1).bit_length() for c in cs)
    Ns = [((1 << KK) - 1) ^ (c + (1 << (KK - 1))) for c in cs]
    g = max(0, cut + 1 - 8)
    count = KK + 2 + len(rows)
    assert count < 1 << (cut + 1 - g)
    top = max([n + KK + 1, max(plus).bit_length() + cut + 1] + [len(b) + sh + 1 for b, sh in rows]) + 2
    Q = [((p << (cut + 1)) - ((1 << n) - 1) * (N + 1) + (count << g)) % (1 << top) for p, N in zip(plus, Ns)]
    cols: list[list] = [[] for _ in range(top - g)]
    nk = C.commit(anf_table(mono, Ns, KK))
    for k in range(KK):
        for i in range(max(0, g - k), n):
            cols[i + k - g].append(x[i] ^ nk[k])
    for i in range(g, n):
        cols[i - g].append(NOT(x[i]))
    for bits, sh in rows:
        for i in range(max(0, g - sh - 1), len(bits)):
            cols[i + sh + 1 - g].append(bits[i])
    for j, w in enumerate(C.commit(anf_table(mono, [q >> g for q in Q], top - g))):
        cols[j].append(w)
    return compress_columns(C, cols)[cut + 1 - g:top - g]


def trim(bits, width: int):
    """``bits`` at ``width``, the value promised to fit."""
    return list(bits[:width]) + [ZERO] * max(0, width - len(bits))


def ge_const(C, w, k: int):
    """``w >= k`` for an unsigned word and a constant."""
    return NOT(sub(C, w, const_bits(k, len(w)), len(w))[1])


def square(C, x):
    """``x^2`` for an unsigned word: x_i x_j once per pair (doubled by its column), x_i alone on the diagonal."""
    n = len(x)
    cols: list[list] = [[] for _ in range(2 * n)]
    for i in range(n):
        cols[2 * i].append(x[i])
        for j in range(i + 1, n):
            cols[i + j + 1].append(C.AND(x[i], x[j]))
    return compress_columns(C, cols)[:2 * n]


class Sum:
    """Weighted bits and an integer constant summed mod 2^width: ``add`` puts bits in at a shift, ``sub`` takes them off (their
    complements, and -(2^n - 1) 2^shift into the constant), ``table`` adds a committed table less its least entry."""

    def __init__(self, width: int):
        self.cols: list[list] = [[] for _ in range(width)]
        self.const = 0

    def add(self, bits, sh: int = 0):
        for i, b in enumerate(bits):
            if i + sh < len(self.cols):
                self.cols[i + sh].append(b)

    def sub(self, bits, sh: int = 0):
        self.add([NOT(b) for b in bits], sh)
        self.const -= ((1 << len(bits)) - 1) << sh

    def table(self, C, mono, values, sh: int = 0):
        low = min(values)
        self.add(C.commit(anf_table(mono, [v - low for v in values], max(v - low for v in values).bit_length())), sh)
        self.const += low << sh

    def total(self, C):
        k = self.const % (1 << len(self.cols))
        return compress_columns(C, [c + ([ONE] if k >> j & 1 else []) for j, c in enumerate(self.cols)])[:len(self.cols)]


def pm_rows(C, mono, cs, x):
    """``(rows, consts)`` with 2 c x = sum rows + consts[idx] for the table c = ``cs[idx]`` >= 0 and committed bits x: with
    2c + 1 = sum_k (1 - 2 n_k) 2^k (k < KK, N = sum_k n_k 2^k a committed table), 2cx = sum_k (x XOR n_k) 2^k + ~x -
    (2^|x| - 1)(N + 1), so a partial product is a table bit XORed into x and costs no AND (`tab_mul`)."""
    KK = max((2 * c + 1).bit_length() for c in cs)
    Ns = [((1 << KK) - 1) ^ (c + (1 << (KK - 1))) for c in cs]
    nk = C.commit(anf_table(mono, Ns, KK))
    rows = [([b ^ nk[k] for b in x], k) for k in range(KK)] + [([NOT(b) for b in x], 0)]
    return rows, [-((1 << len(x)) - 1) * (N + 1) for N in Ns]


def stage(C, mono, cs, x, plus, rows, cut: int, width: int):
    """``floor(v / 2^cut) mod 2^width`` or one more, and exactly it when v is a multiple of 2^cut, for v = c x + p + rows: the
    tables c = ``cs[idx]`` >= 0 and p = ``plus[idx]`` of the index whose monomials are ``mono``, committed bits x, and
    ``rows`` (bits, shift, negated) addends. It sums 2v (`pm_rows`), leaving out every bit below the column g that keeps the
    bound it adds back, with the table's low g bits rounded up, under 2^(cut + 1)."""
    pm, consts = pm_rows(C, mono, cs, x)
    ent = [(b, i + sh) for bits, sh in pm for i, b in enumerate(bits)]
    const = 0
    for bits, sh, neg in rows:
        ent += [(NOT(b) if neg else b, i + sh + 1) for i, b in enumerate(bits)]
        const -= ((1 << len(bits)) - 1) << (sh + 1) if neg else 0
    top = width + cut + 1

    def bound(g):
        return sum(1 << c for _, c in ent if c < g) + (1 << g) - 1
    g = max(g for g in range(cut + 2) if bound(g) < 1 << (cut + 1))
    lost = bound(g) - (1 << g) + 1
    Q = [-(-(2 * p + q + const + lost) >> g) % (1 << (top - g)) for p, q in zip(plus, consts)]
    cols: list[list] = [[] for _ in range(top - g)]
    for b, c in ent:
        if g <= c < top:
            cols[c - g].append(b)
    for j, w in enumerate(C.commit(anf_table(mono, Q, top - g))):
        cols[j].append(w)
    return compress_columns(C, cols)[cut + 1 - g:top - g]


