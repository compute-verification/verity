"""The tables a Program brings as registered values, and the read that takes one as an operand.

A table of 2^IB entries of EW u16 words, an entry's low word first, is the registered parameter `table_type(name)`: rows of
`ROW_WORDS` words. `TableRead{IB}x{EW}_v1` (index, table) gives the entry at the index's low IB bits, its words joined low
first; up to `verity.circuits.boolean.table.MAX_WORDS` table words it has a Boolean form, the multiplexer tree over the
entries.
"""
from __future__ import annotations

from functools import cache

from verity.circuits.boolean import table as boolean_table
from verity.circuits.codec import register_lazy_family
from verity.circuits.defs import PrimitiveDefinition as Primitive
from verity.circuits.types import Array, Value

from operations.unregistered import PrimitiveDefinition

__all__ = ["GELU_TABLE", "ROW_WORDS", "TABLES", "WORD_BITS", "table_read", "table_type"]

ROW_WORDS, WORD_BITS = 64, 16
#: table -> (index bits, words an entry)
TABLES = {"gelu_tanh_bf16": (16, 1), "tanh_rn": (27, 2), "exp2_lut127": (8, 2)}


def _rows(index_bits: int, entry_words: int) -> Array:
    return Array((entry_words << index_bits) // ROW_WORDS, Array(ROW_WORDS, Value(WORD_BITS)))


def table_type(name: str) -> Array:
    return _rows(*TABLES[name])


GELU_TABLE = table_type("gelu_tanh_bf16")


@cache
def table_read(index_bits: int, entry_words: int) -> Primitive:
    ib, ew = index_bits, entry_words
    if not 0 < ib <= 32 or ew < 1 or ROW_WORDS % ew or (ew << ib) % ROW_WORDS:
        raise ValueError(f"TableRead{ib}x{ew}: 2^{ib} entries of {ew} words do not fill rows of {ROW_WORDS}")
    mask = (1 << ib) - 1

    def evaluate(index: int, *words: int) -> int:
        e = (index & mask) * ew
        return sum((words[e + k] & 0xFFFF) << 16 * k for k in range(ew))

    def evaluate_lazy(get) -> int:
        e = 1 + (get(0) & mask) * ew
        return sum((get(e + k) & 0xFFFF) << 16 * k for k in range(ew))

    p = PrimitiveDefinition(f"TableRead{ib}x{ew}", 1, (("index", Value(16 if ib <= 16 else 32)), ("table", _rows(ib, ew))),
                            Value(16 * ew), evaluate, doc="the entry at the index's low bits, its u16 words joined low first",
                            conformance="reference-defined: an index into the operand")
    p.evaluate_lazy = evaluate_lazy
    if ew << ib <= boolean_table.MAX_WORDS:
        boolean_table.table_read(p, ib)
    return p


register_lazy_family(r"^TableRead(\d+)x(\d+)_v1$", lambda m: table_read(int(m[1]), int(m[2])))
