"""``TopPMaskWordx{V}_v1``, the top-p keep word, as a circuit: bit for bit ``sampling.topp_keep``.

The primitive supplies the split pipeline and its word gates. Flock builds one ``gf2`` circuit per constant-operand
variant, counting or evaluating every instance with that same circuit.

The circuit computes the reference's function, not each of its operations. Where they differ, the difference cannot reach the
keep bits:

* butterfly reductions build only the lanes their result reads (lane 0; lanes 0 and S/2 for the fma-contracted ``Z``);
* counts (finite lanes, ``tcnt``, ``nmin``, ``numdup``, ``numkeep``, the tie prefix sums) are integers: the reference's f32
  sums of 0/1 terms are exact below 2^24, and ``num_finite < 1`` is "no lane > -inf";
* max / min reductions pair their terms in any order: they propagate NaN, and a result differs at most in the sign of a zero,
  which no later operation distinguishes (it only enters ``exp``, a compare, or an add to a nonzero value);
* NaN payloads are free: the keep bits come from compares, which see only whether a value is a NaN;
* a padded lane of the step kernel (logit -inf) is above no pivot: its probability is +0 or NaN and every pivot is >= +0 or
  NaN (``lo >= 1e-30`` or NaN, times an ``exp``), so it adds the constants 0 and +inf to the block sums and minima.

Where the two warp halves disagree on stopping, every lane follows its own half, as ``sampling.topp_keep`` states it: a lane of a
stopped half is kept and left out of the tie count.
"""
from __future__ import annotations

from collections import Counter
from functools import cache
from types import ModuleType
from typing import NamedTuple

import numpy as np

from . import fp, gf2
from . import tail_pieces as TP
from .gf2 import (
    NOT,
    ONE,
    OR,
    ZERO,
    Circuit,
    add,
    and_reduce,
    const_bits,
    mux,
    or_reduce,
    sub,
)


class Word(NamedTuple):
    width: int
    builder: ModuleType
    gates: ModuleType


def bind(prim) -> Word:
    """The evaluator's word_pipeline supplies (builder, gates). Both belong to the count's cache key."""
    pipeline = getattr(prim.evaluate, "word_pipeline", None)
    if pipeline is None:
        raise ValueError(f"{prim.id}: the selected evaluator supplies no top-p word pipeline")
    return Word(prim.ret.w, *pipeline)


def _c(v: int):
    return const_bits(v & 0xFFFFFFFF, 32)


# --- the pieces ------------------------------------------------------------------------------------------------------------

def tl_exp(C, x, gates):
    """``topp_split.tl_exp``: MUFU.EX2(x * log2e), with ptxas' non-ftz path (t < -126: EX2(t / 2) squared)."""
    t = fp.f32_mul(C, x, _c(gates.LOG2E), ir_nan=True)
    small = TP.f32_gt(C, _c(gates.M126), t)[0]
    e = TP.mufu_ex2(C, mux(C, small, fp.f32_mul(C, t, _c(gates.HALF), ir_nan=True), t))
    return mux(C, small, fp.f32_mul(C, e, e, ir_nan=True), e)


def tl_div(C, a, b, r):
    """``div.full.f32``'s a / b from ``r = DivFullRcp(b)``: ``F32Mul(DivFullScaleA(a, b), r)``."""
    return fp.f32_mul(C, TP.div_full_scale_a(C, a, b), r, ir_nan=True)


def f32_ge(C, a, b):
    return [OR(C, TP.f32_gt(C, a, b)[0], TP.f32_eq(C, a, b)[0])]


def f32_near(C, a, b, gates):
    """``|a - b| < 1e-9`` in f32."""
    d = TP.f32_sub(C, a, b)
    return TP.f32_gt(C, _c(gates.EPS9), d[:31] + [ZERO])


def py_max(C, a, b):
    """Python's ``max(a, b)`` on f32 values: ``b > a ? b : a``."""
    return mux(C, TP.f32_gt(C, b, a)[0], b, a)


def py_min(C, a, b):
    """Python's ``min(a, b)``: ``b < a ? b : a``."""
    return mux(C, TP.f32_gt(C, a, b)[0], b, a)


def nan_max(C, a, b, gates):
    """numpy's ``maximum``: NaN when either is a NaN."""
    nan = OR(C, TP._is_nan(C, a), TP._is_nan(C, b))
    return mux(C, nan, _c(gates.QNAN), py_max(C, a, b))


def nan_min(C, a, b, gates):
    nan = OR(C, TP._is_nan(C, a), TP._is_nan(C, b))
    return mux(C, nan, _c(gates.QNAN), py_min(C, a, b))


def int_to_f32(C, a):
    """A count as the f32 it equals (exact below 2^24)."""
    return TP._i32_to_f32(C, list(a) + [ZERO] * (32 - len(a)))


def numkeep(C, nd, q):
    """``combine``'s ``numkeep = min(max(numdup - qi, 1), numdup)``, qi the u32 truncation of q (0 unless q is finite and > 0),
    saturated at 2^CW - 1 (numdup < 2^CW, so the result is the same)."""
    CW = len(nd)
    s, e, m = q[31], list(q[23:31]), list(q[:23])
    pos = C.AND(NOT(s), NOT(and_reduce(C, e)))
    ge1 = NOT(TP._ult_const(C, e, 127))
    big = NOT(TP._ult_const(C, e, 127 + CW))
    ip = gf2.shr(C, m + [ONE], sub(C, const_bits(150, 8), e, 8)[0][:5])[:CW]
    qi = [C.AND(pos, OR(C, big, C.AND(ge1, b))) for b in ip]
    lt = sub(C, qi, nd, CW)[1]
    r = mux(C, lt, sub(C, nd, qi, CW)[0], const_bits(1, CW))
    nz = or_reduce(C, nd)
    return [C.AND(nz, b) for b in r]


def word_eq(C, a, b):
    return [and_reduce(C, [NOT(x ^ y) for x, y in zip(a, b)])]


def _pieces(gates):
    return {
        "sub": TP.f32_sub,
        "add": lambda C, a, b: fp.f32_add(C, a, b, ir_nan=True),
        "mul": lambda C, a, b: fp.f32_mul(C, a, b, ir_nan=True),
        "fma": fp.f32_fma,
        "exp": lambda C, x: tl_exp(C, x, gates),
        "rcp": TP.div_full_rcp,
        "div": tl_div,
        "log": TP.nv_logf,
        "gt": TP.f32_gt,
        "ge": f32_ge,
        "eq": TP.f32_eq,
        "near": lambda C, a, b: f32_near(C, a, b, gates),
        "max": py_max,
        "min": py_min,
        "nanmax": lambda C, a, b: nan_max(C, a, b, gates),
        "nanmin": lambda C, a, b: nan_min(C, a, b, gates),
        "sel": lambda C, c, a, b: mux(C, c[0], a, b),
        "seli": lambda C, c, a, b: mux(C, c[0], a, b),
        "selb": lambda C, c, a, b: mux(C, c[0], a, b),
        "gate": lambda C, c, a: [C.AND(c[0], x) for x in a],
        "gatei": lambda C, c, a: [C.AND(c[0], x) for x in a],
        "and": lambda C, a, b: [C.AND(a[0], b[0])],
        "or": lambda C, a, b: [OR(C, a[0], b[0])],
        "xor": lambda C, a, b: [a[0] ^ b[0]],
        "xorf": lambda C, a, b: [x ^ y for x, y in zip(a, b)],
        "xori": lambda C, a, b: [x ^ y for x, y in zip(a, b)],
        "not": lambda C, a: [NOT(a[0])],
        "iadd": lambda C, a, b: add(C, a, b, width=gates.CW),
        "ile": lambda C, a, b: [NOT(sub(C, b, a, gates.CW)[1])],
        "ilt": lambda C, a, b: [sub(C, a, b, gates.CW)[1]],
        "i2f": int_to_f32,
        "b2i": lambda C, a: [a[0]] + [ZERO] * (gates.CW - 1),
        "numkeep": numkeep,
        "weq": word_eq,
    }


#: display names of the pieces (the export's subcircuit names)
NAMES = {
    "sub": "f32 subtract", "add": "f32 add", "mul": "f32 multiply", "fma": "f32 fused multiply-add", "exp": "tl.exp (MUFU.EX2)",
    "rcp": "div.full reciprocal (DivFullRcp)", "div": "div.full (scale, times the reciprocal)", "log": "tl.log (__nv_logf)",
    "gt": "f32 compare (>)", "ge": "f32 compare (>=)", "eq": "f32 compare (==)", "near": "|a - b| < 1e-9",
    "max": "max (Python)", "min": "min (Python)", "nanmax": "max (numpy)", "nanmin": "min (numpy)", "sel": "select (f32)",
    "seli": "select (count)", "selb": "select (bit)", "gate": "gate (f32)", "gatei": "gate (count)", "and": "AND", "or": "OR",
    "xor": "XOR", "xorf": "XOR (f32)", "xori": "XOR (count)", "not": "NOT", "iadd": "count add", "ile": "count compare (<=)",
    "ilt": "count compare (<)", "i2f": "count to f32", "b2i": "bit to count", "numkeep": "numkeep (truncate, clamp)",
    "weq": "word compare (==)",
}


def build(gates, name: str, key: tuple) -> Circuit:
    """Piece ``name`` with operand j the constant ``key[j]`` (None for a free input)."""
    C = Circuit(cse=True)
    widths = (gates.WIDTH[k] for k in gates.SIG[name][0])
    ops = [const_bits(c, w) if c is not None else C.input(f"in{j}", w) for j, (c, w) in enumerate(zip(key, widths))]
    C.output("out", _pieces(gates)[name](C, *ops))
    return C


def engine(builder, gates, T: int):
    """Count (T = 0) or evaluate the supplied word pipeline with one circuit per variant."""
    @cache
    def circuit(name, key):
        return build(gates, name, key)

    def evaluate(name, key, ins):
        rows, m = ins[0].shape
        n = rows * m
        free = (j for j, c in enumerate(key) if c is None)
        kinds = gates.SIG[name][0]
        iv = {f"in{j}": _pack(x.reshape(-1), gates.WIDTH[kinds[j]]) for j, x in zip(free, ins)}
        outs, _ = circuit(name, key).evaluate(iv, n)
        return _unpack(outs["out"], n).reshape(rows, m)

    return builder.Engine(T, evaluate=evaluate)


def _pack(x, w: int) -> list[int]:
    return [int.from_bytes(np.packbits(((x >> np.uint64(j)) & np.uint64(1)).astype(np.uint8), bitorder="little").tobytes(), "little")
            for j in range(w)]


def _unpack(bits, N: int):
    nb = (N + 7) // 8
    out = np.zeros(N, np.uint64)
    for j, b in enumerate(bits):
        a = np.unpackbits(np.frombuffer(b.to_bytes(nb, "little"), np.uint8), bitorder="little")[:N]
        out |= a.astype(np.uint64) << np.uint64(j)
    return out


def evaluate(word: Word, x_words, p_words, splits_words, parts_of=None):
    """The circuit's keep bits (T, V) on T rows (uint32 logit words (T, V), p and splits words (T,))."""
    x_words = np.asarray(x_words, dtype=np.uint64)
    T, V = x_words.shape
    if V != word.width:
        raise ValueError(f"top-p word expects {word.width} logits, got {V}")
    E = engine(word.builder, word.gates, T)
    p = E.free(1, 32, np.asarray(p_words, np.uint64).reshape(T, 1))
    splits = E.free(1, 32, np.asarray(splits_words, np.uint64).reshape(T, 1))
    out = word.builder.keep_word(E, E.free(V, 32, x_words), p, splits, parts_of)
    return out.d.astype(bool), E


def count(word: Word, p: int | None = None, splits: int | None = None) -> Counter:
    """The circuit's piece instances (stage path, piece, constant operands) -> count, with p / splits free or constant."""
    E = engine(word.builder, word.gates, 0)
    pv = E.free(1) if p is None else E.const([p])
    sv = E.free(1) if splits is None else E.const([splits])
    word.builder.keep_word(E, E.free(word.width), pv, sv)
    return E.counts


@cache
def ands(word: Word) -> int:
    """ANDs with p and splits free, weighted by each variant's instance count."""
    @cache
    def cost(name, key):
        return build(word.gates, name, key).counts()["ands"]

    return sum(n * cost(name, key) for (_path, name, key), n in count(word).items())
