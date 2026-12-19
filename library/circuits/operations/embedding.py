"""The embedding: the table's row at a token, the whole table's or one rank's slice of it.

    Embedding_v3{V, H, START}   (token: 32 bits, table: V x H bf16) -> H bf16

START None: the table is the whole vocabulary, and a token outside [0, V) (a negative one included) selects 0x7FFF in every
column, `GatherBf16x{V}_v2`'s fill. START s: the table is rows s .. s + V - 1 of a vocabulary split over ranks, and a token
outside them selects +0, the row another rank holds; an all-reduce of the ranks' rows is the whole row. The reference is
`embedding_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.types import Array

__all__ = ["Embedding", "launch"]

BF16 = Array(16, BL.BIT)
TOKEN = Array(32, BL.BIT)


def _gather(V: int):
    """`GatherBf16x{V}_v2`, the gather's Definition."""
    from op_circuits.registry.boolean_gather import gather_bf16

    return gather_bf16(V)


def _signature(S):
    if S.V < 1 or S.H < 1 or (S.START is not None and not 0 <= S.START < 1 << 31):
        raise ValueError(f"Embedding: V={S.V} rows of H={S.H} columns from START={S.START} (None, or 0 <= START < 2^31)")
    return (("token", TOKEN), ("table", Array(S.V, Array(S.H, BF16)))), Array(S.H, BF16)


def _body(B, S, token, table):
    """Column j is `GatherBf16x{V}_v2` of column j of the table by the token (START s: by token - s, and +0 unless
    s <= token <= s + V - 1)."""
    L = BF16.leaves
    cols = Coll(Array(S.H, Array(S.V, BF16)), concat([strided_view(table, L * j, L, L * S.H, 1, L * S.V) for j in range(S.H)]))
    if S.START is None:
        return B.batch(_gather(S.V), token, cols, axes=(None, 0))
    local = B.call(EW.I32Add, token, B.call(SC.const_word(32, -S.START % (1 << 32))))
    ge = B.call(SC.I32Le, B.call(SC.const_word(32, S.START)), token)
    le = B.call(SC.I32Le, token, B.call(SC.const_word(32, S.START + S.V - 1)))
    row = B.batch(_gather(S.V), local, cols, axes=(None, 0))
    zero = B.call(SC.const_word(16, 0))
    lo = B.batch(SC.SelectBf16, ge, row, zero, axes=(None, 0, None))
    return B.batch(SC.SelectBf16, le, lo, zero, axes=(None, 0, None))


Embedding = CompositeDefinition("Embedding", 3, ("V", "H", "START"), _signature, _body, doc=_body.__doc__,
                                conformance="exact-model-tested")


def launch(vocab_rows: int, hidden: int, world: int, rank: int) -> dict:
    """The statics of a launch over a table of ``vocab_rows`` rows of ``hidden`` columns on rank ``rank`` of ``world``: the whole
    table at world 1, else rank ``rank``'s slice of equal slices."""
    return {"V": vocab_rows, "H": hidden, "START": None if world == 1 else rank * vocab_rows}
