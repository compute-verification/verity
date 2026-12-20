"""[GLM-5.3] DSA's long row by table reads (`Registered.dsa_table_reads`), the two word Definitions its Program calls past
INDEX_TOPK keys in place of the rows network (`GatherSettings_v1`, `GatherRows_v1`):

    DsaTopKIndex_v2{N,TOPK}        (mask: Array<N, Value<1>>) -> Array<TOPK, Value<32>>
        `GatherRows_v1{rows=N, size=N, k=TOPK, width=1, word_bits=32, "butterfly"}` over the positions 0..N-1 at
        `GatherSettings_v1{size=N, k=TOPK}` of the mask: at a mask of TOPK members, as a counted mask past TOPK keys always is,
        slot j is the j-th member's position, the slot the rows network gives that member's history row
    DsaHistoryReads_v1{V,TOPK,H}   (tok: Array<TOPK, Value<32>>, hist: Array<V, Array<H, Value<16>>>) -> Array<TOPK, Array<H, Value<16>>>
        slot j is the history row at tok[j], `Embedding_v1{V,H}` per slot (0x7FFF words at a tok outside [0, V), which no index
        of a row of at most V keys holds)

So `DsaHistoryReads_v1` at `DsaTopKIndex_v2` of a counted mask of TOPK members is the row the rows network routes at that mask's
settings.  An indexer layer computes the index once per long row and an IndexShare layer reads its own history at it, so the
index and the reads are two Calls.  Serving cuts a reads Call into TOPK reads of the (request, layer) history table,
`EmbeddingRead_v2{V=2^17,H}` each, read j's ``tok`` wired to index output j.
"""
from __future__ import annotations

from operations.embedding_words import Embedding
from operations.math.words import BF16, BIT, I32
from operations.select import gather_reference
from operations.select.gather import GatherRows, GatherSettings
from verity.circuits.defs import bind, composite
from verity.circuits.ops.prims import const
from verity.circuits.population import word_of
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array

_INDEX_CONF = "reference-defined: a mask's members' positions in ascending order, the rows network's at its settings"
_READS_CONF = "reference-defined: an index into its operand"


def _refuse_index(b: dict) -> str | None:
    N, K = b.get("N"), b.get("TOPK")
    if N is not None and K is not None:
        try:
            gather_reference.check(N, K, "butterfly")
        except ValueError as e:
            return str(e)
    return None


def _refuse_reads(b: dict) -> str | None:
    bad = [k for k in ("V", "TOPK", "H") if b.get(k) is not None and b[k] < 1]
    return f"V, TOPK and H at least 1 ({', '.join(f'{k}={b[k]}' for k in bad)})" if bad else None


@composite("DsaTopKIndex", 2, ["N", "TOPK"], lambda S: ((("mask", Array(S.N, BIT)),), Array(S.TOPK, I32)), conformance=_INDEX_CONF,
           refuse=_refuse_index)
def DsaTopKIndex(B, S, mask):
    """The mask's members' positions, ascending: the concentrator at the mask's settings over the positions' bits, each routed
    row's 32 bits one word (`WordOf32_v1`, wiring)."""
    settings = B.call(bind(GatherSettings, size=S.N, k=S.TOPK), mask)
    bit = [B.call(const(1, v)).refs for v in (0, 1)]
    positions = Coll(Array(S.N, Array(1, Array(32, BIT))), concat([bit[j >> i & 1] for j in range(S.N) for i in range(32)]))
    rows = B.call(bind(GatherRows, rows=S.N, size=S.N, k=S.TOPK, width=1, word_bits=32, network="butterfly"), settings, positions)
    return B.batch(word_of(32), rows.reshape(Array(S.TOPK, Array(32, BIT))), axes=(0,))


@composite("DsaHistoryReads", 1, ["V", "TOPK", "H"],
           lambda S: ((("tok", Array(S.TOPK, I32)), ("hist", Array(S.V, Array(S.H, BF16)))), Array(S.TOPK, Array(S.H, BF16))),
           conformance=_READS_CONF, refuse=_refuse_reads)
def DsaHistoryReads(B, S, tok, hist):
    """TOPK reads of the history: slot j is ``hist[tok[j]]``."""
    return B.batch(bind(Embedding, V=S.V, H=S.H), tok, hist, axes=(0, None))


__all__ = ["DsaHistoryReads", "DsaTopKIndex"]
