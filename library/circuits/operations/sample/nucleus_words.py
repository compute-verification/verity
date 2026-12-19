"""The word operations the split top-p pipeline (`nucleus_keep`) is written in.

`SIG` gives each operation's operand and result kinds (f an f32 or u32 word, i a count, b a bit) and `WIDTH` their bits. `GATES`
gives each operation's word gate: a primitive on words (the core's, or a routine of `operations.math` as one, `words.word`), or
a body over calls of them (``k.call``, ``k.c``) that an engine emits and `numeric` evaluates on ints. A count is an i32 (the
pipeline's 20-bit count, zero-extended: every count is below the row's width, under 2^19).
"""
from __future__ import annotations

import struct
from functools import cache

import numpy as np
from verity.circuits.defs import PrimitiveDefinition
from verity.circuits.ops.fp32 import F32Add, F32Fma, F32Mul
from verity.circuits.ops.mufu import DivFullRcp, DivFullScaleA, MufuEx2Ftz
from verity.circuits.ops.scalar import F32, I32, BitAnd, BitNot, BitOr, F32Eq, F32Fabs, I32Add, I32Eq, I32Le, SelectF32, SelectI32

from operations.math.float import GreaterThanF32, SubtractF32
from operations.math.int import BitwiseSelect, BitwiseXor, SignedToF32
from operations.math.libdevice import LogF32
from operations.math.words import word

__all__ = ["ANDS", "CW", "EPS9", "GATES", "HALF", "LOG2E", "M126", "M32", "ORS", "QNAN", "SELECTS", "SIG", "WIDTH", "XORS",
           "KeepCount", "f32_word", "keep_count", "numeric"]

#: bits of a count word inside the pipeline (a lane count; a row's width is below 2^(CW - 1)); a count gate reads it as an i32
CW = 20
M32 = 0xFFFFFFFF


def f32_word(v) -> int:
    """The f32 nearest ``v``, as its word."""
    return int(np.float32(v).view(np.uint32))


QNAN = 0x7FFFFFFF
LOG2E = f32_word(1.4426950408889634)
M126, HALF, EPS9 = f32_word(-126.0), f32_word(0.5), f32_word(1e-9)


# --- the word gates beside the core's ------------------------------------------------------------------------------------------

def keep_count(numdup: int, q: int) -> int:
    """The combine's ``numkeep = min(max(numdup - qi, 1), numdup)`` on u32 counts, qi the f32 ``q`` truncated to a u32 (0 unless
    q is finite and above zero, 2^32 - 1 from 2^32 on); 0 when numdup is 0."""
    numdup &= M32
    x = struct.unpack("<f", struct.pack("<I", q & M32))[0]
    qi = 0 if not (x > 0 and np.isfinite(x)) else min(int(x), M32)
    if numdup == 0:
        return 0
    return numdup - qi if qi < numdup else 1


KeepCount = PrimitiveDefinition("KeepCount", 1, (("numdup", I32), ("q", F32)), I32, keep_count, conformance="exact-model-tested",
                                register=False)
F32Gt, F32Sub = word(GreaterThanF32), word(SubtractF32, nan="canonical")
BitXor, WordXor, BitSelect = word(BitwiseXor, width=1), word(BitwiseXor, width=32), word(BitwiseSelect, width=1)
I32ToF32 = word(SignedToF32, width=32)
#: libdevice's logf, flushed to zero, a NaN operand quieted
Logf = word(LogF32, routine="cuda_logf_quiet_nan")


# --- the composite word gates: one body each, built as gates or evaluated on ints ------------------------------------------------

class _Num:
    """Evaluate a body on ints."""

    @staticmethod
    def call(fn, *a):
        return fn.evaluate(*a)

    @staticmethod
    def c(v, w=32):
        return v


def _tl_exp(k, x):
    """``tl.exp``: MUFU.EX2(x * log2e), with ptxas' non-ftz path (t < -126: EX2(t / 2) squared)."""
    t = k.call(F32Mul, x, k.c(LOG2E))
    small = k.call(F32Gt, k.c(M126), t)
    e = k.call(MufuEx2Ftz, k.call(SelectF32, small, k.call(F32Mul, t, k.c(HALF)), t))
    return k.call(SelectF32, small, k.call(F32Mul, e, e), e)


def _tl_div(k, a, b, r):
    """``div.full.f32``'s a / b from ``r = DivFullRcp(b)``: ``F32Mul(DivFullScaleA(a, b), r)``."""
    return k.call(F32Mul, k.call(DivFullScaleA, a, b), r)


def _ge(k, a, b):
    return k.call(BitOr, k.call(F32Gt, a, b), k.call(F32Eq, a, b))


def _near(k, a, b):
    """``|a - b| < 1e-9`` in f32."""
    return k.call(F32Gt, k.c(EPS9), k.call(F32Fabs, k.call(F32Sub, a, b)))


def _py_max(k, a, b):
    """Python's ``max(a, b)``: ``b > a ? b : a``."""
    return k.call(SelectF32, k.call(F32Gt, b, a), b, a)


def _py_min(k, a, b):
    """Python's ``min(a, b)``: ``b < a ? b : a``."""
    return k.call(SelectF32, k.call(F32Gt, a, b), b, a)


def _nan(k, a, b):
    return k.call(BitOr, k.call(BitNot, k.call(F32Eq, a, a)), k.call(BitNot, k.call(F32Eq, b, b)))


def _nan_max(k, a, b):
    """numpy's ``maximum``: NaN when either is a NaN."""
    return k.call(SelectF32, _nan(k, a, b), k.c(QNAN), _py_max(k, a, b))


def _nan_min(k, a, b):
    """numpy's ``minimum``: NaN when either is a NaN."""
    return k.call(SelectF32, _nan(k, a, b), k.c(QNAN), _py_min(k, a, b))


def _ilt(k, a, b):
    return k.call(BitNot, k.call(I32Le, b, a))


#: each operation's operand and result kinds: f an f32 (or u32) word, i a count, b a bit
SIG = {
    "sub": ("ff", "f"), "add": ("ff", "f"), "mul": ("ff", "f"), "fma": ("fff", "f"), "exp": ("f", "f"), "rcp": ("f", "f"),
    "div": ("fff", "f"), "log": ("f", "f"), "gt": ("ff", "b"), "ge": ("ff", "b"), "eq": ("ff", "b"), "near": ("ff", "b"),
    "max": ("ff", "f"), "min": ("ff", "f"), "nanmax": ("ff", "f"), "nanmin": ("ff", "f"), "sel": ("bff", "f"),
    "seli": ("bii", "i"), "selb": ("bbb", "b"), "gate": ("bf", "f"), "gatei": ("bi", "i"), "and": ("bb", "b"),
    "or": ("bb", "b"), "xor": ("bb", "b"), "xorf": ("ff", "f"), "xori": ("ii", "i"), "not": ("b", "b"), "iadd": ("ii", "i"),
    "ile": ("ii", "b"), "ilt": ("ii", "b"), "i2f": ("i", "f"), "b2i": ("b", "i"), "numkeep": ("if", "i"), "weq": ("ff", "b"),
}
WIDTH = {"f": 32, "i": CW, "b": 1}
#: each operation's word gate, or its body over word gates, and the constant operands it adds after the operation's (a gate as a
#: select of 0, a bit as a select of 1 or 0)
GATES = {
    "sub": (F32Sub, ()), "add": (F32Add, ()), "mul": (F32Mul, ()), "fma": (F32Fma, ()), "exp": (_tl_exp, ()),
    "rcp": (DivFullRcp, ()), "div": (_tl_div, ()), "log": (Logf, ()), "gt": (F32Gt, ()), "ge": (_ge, ()),
    "eq": (F32Eq, ()), "near": (_near, ()), "max": (_py_max, ()), "min": (_py_min, ()), "nanmax": (_nan_max, ()),
    "nanmin": (_nan_min, ()), "sel": (SelectF32, ()), "seli": (SelectI32, ()), "selb": (BitSelect, ()),
    "gate": (SelectF32, ((0, 32),)), "gatei": (SelectI32, ((0, 32),)), "and": (BitAnd, ()), "or": (BitOr, ()),
    "xor": (BitXor, ()), "xorf": (WordXor, ()), "xori": (WordXor, ()), "not": (BitNot, ()), "iadd": (I32Add, ()),
    "ile": (I32Le, ()), "ilt": (_ilt, ()), "i2f": (I32ToF32, ()), "b2i": (SelectI32, ((1, 32), (0, 32))),
    "numkeep": (KeepCount, ()), "weq": (I32Eq, ()),
}
#: the operations by what a constant operand decides: a select's condition picks an operand, AND's 0 and OR's 1 absorb, and
#: AND's 1, OR's 0 and XOR's 0 pass the other operand
SELECTS, ANDS, ORS, XORS = (SelectF32, SelectI32, BitSelect), (BitAnd,), (BitOr,), (BitXor, WordXor)


@cache
def numeric(name: str):
    """The operation on ints, by its word gate (a body evaluated on its primitives)."""
    fn, extra = GATES[name]
    ev = fn.evaluate if isinstance(fn, PrimitiveDefinition) else (lambda *a: fn(_Num, *a))
    return lambda *a: ev(*a, *(v for v, _w in extra))
