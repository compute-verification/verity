"""Reads by index on words: one primitive per width, made on demand. `Gather<Format>x{V}` takes a column of V words and a
token and gives the token's word; `BitAtx{W}` a W-bit word and an index and gives that bit. Each is total: an index outside
the range gives the format's fill."""
from __future__ import annotations

from functools import cache

from verity.circuits import boolean as BL
from verity.circuits.boolean.gather import gather
from verity.circuits.boolean.trace import definition
from verity.circuits.codec import register_lazy_family
from verity.circuits.defs import PrimitiveDefinition as Primitive
from verity.circuits.ops.fp32 import BF16_NAN_F2FP, F32_NAN
from verity.circuits.types import Array, Value

from operations.math.words import BF16, BIT, E4M3, F32, I32
from operations.unregistered import PrimitiveDefinition

__all__ = ["bit_at", "bit_at_on_bits", "gather_bf16", "gather_e4m3", "gather_f32", "gather_i32"]

#: format -> (its word, what a token outside the column reads)
_FORMATS = {"Bf16": (BF16, BF16_NAN_F2FP), "F32": (F32, F32_NAN), "E4m3": (E4M3, 0x7F), "I32": (I32, 0xFFFFFFFF)}


def _signed(token: int) -> int:
    return token - (1 << 32) if token & 0x80000000 else token


@cache
def _gather(format: str, rows: int) -> Primitive:
    word, fill = _FORMATS[format]

    def evaluate(token: int, *column: int) -> int:
        t = _signed(token)
        return column[t] if 0 <= t < rows else fill

    def evaluate_lazy(get) -> int:
        t = _signed(get(0))
        return get(1 + t) if 0 <= t < rows else fill

    p = PrimitiveDefinition(f"Gather{format}x{rows}", 1, (("token", I32), ("column", Array(rows, word))), word, evaluate,
                            doc=f"column[token] of {rows} words; {fill:#x} for a token outside [0, {rows})",
                            conformance="reference-defined: an index into the operand")
    p.evaluate_lazy = evaluate_lazy
    return p


def gather_bf16(rows: int) -> Primitive:
    return _gather("Bf16", rows)


def gather_f32(rows: int) -> Primitive:
    return _gather("F32", rows)


def gather_e4m3(rows: int) -> Primitive:
    return _gather("E4m3", rows)


def gather_i32(rows: int) -> Primitive:
    return _gather("I32", rows)


@cache
def bit_at(width: int) -> Primitive:
    """`BitAtx{W}`: (word, i) -> bit i of the word, 0 for an i outside [0, W)."""
    def evaluate(word: int, i: int) -> int:
        i = _signed(i)
        return (word >> i) & 1 if 0 <= i < width else 0

    return PrimitiveDefinition(f"BitAtx{width}", 1, (("word", Value(width)), ("i", I32)), BIT, evaluate, doc=bit_at.__doc__,
                               conformance="reference-defined: an index into the operand")


@cache
def bit_at_on_bits(width: int):
    """`BitAtx{W}_v2`, `BitAtx{W}_v1` on bits: the multiplexer tree over i's bits."""
    return definition(f"BitAtx{width}", 2, lambda C, word, i: gather(C, i, [[b] for b in word], 0),
                      (("word", Array(width, BL.BIT)), ("i", Array(32, BL.BIT))), BL.BIT, register=False)


for _format in _FORMATS:
    register_lazy_family(rf"^Gather{_format}x(\d+)_v1$", lambda m, f=_format: _gather(f, int(m[1])))
register_lazy_family(r"^BitAtx(\d+)_v1$", lambda m: bit_at(int(m[1])))
