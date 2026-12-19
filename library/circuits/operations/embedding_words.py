"""The token embedding on words: `Embedding_v1{V, H}` (tok, table: V x H) -> H, one gather of the table's column j a word."""
from __future__ import annotations

from verity.circuits.refs import Coll, strided_view
from verity.circuits.types import Array

from operations.math.words import BF16, I32
from operations.select.gather_words import gather_bf16
from operations.unregistered import composite

__all__ = ["Embedding"]


@composite("Embedding", 1, ["V", "H"], lambda S: ((("tok", I32), ("table", Array(S.V, Array(S.H, BF16)))), Array(S.H, BF16)),
           conformance="exact-model-tested")
def Embedding(B, S, tok, table):
    columns = Coll(Array(S.H, Array(S.V, BF16)), strided_view(table, 0, S.V, 1, S.H, S.V * S.H))
    return B.batch(gather_bf16(S.V), tok, columns, axes=(None, 0))
