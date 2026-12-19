"""The token embedding: the table's row at a token, the whole table's or one rank's slice of it.

    TokenEmbedding_v1{rows, width, start}   (token: 32 bits, table: rows x width bf16) -> width bf16
    EmbeddingPositionMask_v1{width}         (position: i64, x: width bf16) -> width bf16
    DraftEmbeddingNorm_v1{width, block, warps}
        (position: i64, embedding, previous, embedding_weight, previous_weight: width bf16, eps: f32) -> 2 width bf16

start None: the table is the whole vocabulary, and a token outside [0, rows) (a negative one included) selects 0x7FFF in every
column, `Gather_v1{rows, "bf16"}`'s fill. start s: the table is rows s .. s + rows - 1 of a vocabulary split over ranks, and a
token outside them selects +0, the row another rank holds; an all-reduce of the ranks' rows is the whole row. The reference is
`embedding_reference`. `EmbeddingPositionMask_v1` is x with every word +0 where the token's position is 0 (the MTP draft's
embedding of the first token), the whole i64 compared: signed position <= 0 and 0 <= position. `DraftEmbeddingNorm_v1` is
the MTP draft layer's input row (`_fused_eh_norm_kernel`): the masked embedding and the previous hidden row, each normed by
`RmsNorm_v1{width, "triton_block", block, warps}` with its own weight, side by side.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.types import Array

from operations.select.gather import Gather

__all__ = ["DraftEmbeddingNorm", "EmbeddingPositionMask", "TokenEmbedding", "launch"]

BF16 = Array(16, BL.BIT)
TOKEN = Array(32, BL.BIT)


def _gather(V: int):
    return bind(Gather, rows=V, format="bf16")


def _signature(S):
    if S.rows < 1 or S.width < 1 or (S.start is not None and not 0 <= S.start < 1 << 31):
        raise ValueError(f"TokenEmbedding: rows={S.rows} of width={S.width} from start={S.start} (None, or 0 <= start < 2^31)")
    return (("token", TOKEN), ("table", Array(S.rows, Array(S.width, BF16)))), Array(S.width, BF16)


def _body(B, S, token, table):
    """Column j is `Gather_v1{rows, "bf16"}` of column j of the table by the token (start s: by token - s, and +0 unless
    s <= token <= s + rows - 1)."""
    L, V, H = BF16.leaves, S.rows, S.width
    cols = Coll(Array(H, Array(V, BF16)), concat([strided_view(table, L * j, L, L * H, 1, L * V) for j in range(H)]))
    if S.start is None:
        return B.batch(_gather(V), token, cols, axes=(None, 0))
    local = B.call(EW.I32Add, token, B.call(SC.const_word(32, -S.start % (1 << 32))))
    ge = B.call(SC.I32Le, B.call(SC.const_word(32, S.start)), token)
    le = B.call(SC.I32Le, token, B.call(SC.const_word(32, S.start + V - 1)))
    row = B.batch(_gather(V), local, cols, axes=(None, 0))
    zero = B.call(SC.const_word(16, 0))
    lo = B.batch(SC.SelectBf16, ge, row, zero, axes=(None, 0, None))
    return B.batch(SC.SelectBf16, le, lo, zero, axes=(None, 0, None))


TokenEmbedding = CompositeDefinition("TokenEmbedding", 1, ("rows", "width", "start"), _signature, _body, doc=_body.__doc__,
                                     conformance="exact-model-tested")


def launch(vocab_rows: int, hidden: int, world: int, rank: int) -> dict:
    """The statics of a launch over a table of ``vocab_rows`` rows of ``hidden`` columns on rank ``rank`` of ``world``: the whole
    table at world 1, else rank ``rank``'s slice of equal slices."""
    return {"rows": vocab_rows, "width": hidden, "start": None if world == 1 else rank * vocab_rows}


def _mask(B, S, position, x):
    from verity.circuits.ops.boolean.versions import boolean_version
    from verity.circuits.ops.prims import const

    from operations.math.int import BitwiseAnd, SignedLessOrEqual

    zero = B.call(boolean_version(const(64, 0)))
    le = bind(SignedLessOrEqual, width=64)
    first = B.call(bind(BitwiseAnd, width=1), B.call(le, position, zero), B.call(le, zero, position))
    return B.batch(SC.SelectBf16, first, B.call(boolean_version(const(16, 0))), x, axes=(None, None, 0))


EmbeddingPositionMask = CompositeDefinition(
    "EmbeddingPositionMask", 1, ("width",), lambda S: ((("position", Array(64, BL.BIT)), ("x", Array(S.width, BF16))), Array(S.width, BF16)),
    _mask, doc="x with every word +0 where the whole i64 position is 0.", conformance="exact-model-tested")


def _draft_signature(S):
    row = Array(S.width, BF16)
    return ((("position", Array(64, BL.BIT)), ("embedding", row), ("previous", row), ("embedding_weight", row),
             ("previous_weight", row), ("eps", Array(32, BL.BIT))), Array(2 * S.width, BF16))


def _draft(B, S, position, e, p, ew, pw, eps):
    """`EmbeddingPositionMask_v1` of the embedding, normed with its weight, then the previous row normed with its own."""
    from operations.norm.rmsnorm import RmsNorm

    norm = bind(RmsNorm, width=S.width, routine="triton_block", block=S.block, warps=S.warps, residual=None)
    en = B.call(norm, B.call(bind(EmbeddingPositionMask, width=S.width), position, e), ew, eps)
    pn = B.call(norm, p, pw, eps)
    return Coll(Array(2 * S.width, BF16), concat([en.refs, pn.refs]))


DraftEmbeddingNorm = CompositeDefinition("DraftEmbeddingNorm", 1, ("width", "block", "warps"), _draft_signature, _draft,
                                         doc=_draft.__doc__, conformance="exact-model-tested")
