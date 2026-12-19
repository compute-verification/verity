"""Greedy token selection on words: the first maximum of a row of bf16 logits, a NaN never taken.

    ArgmaxStep_v1                ((best, its index, i), x) -> the carry with x taken where x > best, and that index
    TokenSelect_v1{V}            (logits: V) -> the index: the scan of `ArgmaxStep_v1` from logits[0]
    TokenSelectChunkStep_v1      `ArgmaxStep_v1`'s function, each select's condition negated and its branches swapped, so
                                 that the else branch is the logit and the constant index and C steps lower linear in C
    TokenSelectChunk_v2{C}       (x: C) -> (best above -inf, its index in the chunk; (-inf, 0) when none)
    TokenSelectCombine_v2{V, C}  (logits[0], the V-chunks' best: n, their indices: n) -> `TokenSelect_v1`'s index
"""
from __future__ import annotations

from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import Bf16GtStrict, BitNot, I32Add, SelectBf16, SelectI32
from verity.circuits.refs import tuple_of
from verity.circuits.types import Array, Tuple

from operations.math.words import BF16, I32
from operations.unregistered import composite

__all__ = ["NEG_INF_BF16", "ArgmaxStep", "TokenSelect", "TokenSelectChunkStep", "TokenSelectChunkV2", "TokenSelectCombineV2",
           "chunks"]

NEG_INF_BF16 = 0xFF80
_CARRY = Tuple(BF16, I32, I32)


def chunks(V: int, C: int) -> list[tuple[int, int]]:
    """The V-chunks of a row of V logits: [cC, min(cC + C, V))."""
    if not 1 <= C <= V:
        raise ValueError(f"V-chunks of C = {C} logits of a row of V = {V} (1 <= C <= V)")
    return [(lo, min(lo + C, V)) for lo in range(0, V, C)]


def _step_signature(S):
    return (("carry", _CARRY), ("x", BF16)), Tuple(_CARRY, I32)


@composite("ArgmaxStep", 1, [], _step_signature, conformance="exact-model-tested")
def ArgmaxStep(B, S, carry, x):
    best, best_i, i = carry[0], carry[1], carry[2]
    gt = B.call(Bf16GtStrict, x, best)
    nb = B.call(SelectBf16, gt, x, best)
    ni = B.call(SelectI32, gt, i, best_i)
    return tuple_of(tuple_of(nb, ni, B.call(I32Add, i, B.call(const(32, 1)))), ni)


@composite("TokenSelect", 1, ["V"], lambda S: ((("logits", Array(S.V, BF16)),), I32), conformance="model-untested")
def TokenSelect(B, S, logits):
    init = tuple_of(logits[0], B.call(const(32, 0)), B.call(const(32, 1)))
    return B.scan(ArgmaxStep, init, xs=(logits[1:S.V],))[0][1]


@composite("TokenSelectChunkStep", 1, [], _step_signature, conformance="model-untested")
def TokenSelectChunkStep(B, S, carry, x):
    best, best_i, i = carry[0], carry[1], carry[2]
    keep = B.call(BitNot, B.call(Bf16GtStrict, x, best))
    nb = B.call(SelectBf16, keep, best, x)
    ni = B.call(SelectI32, keep, best_i, i)
    return tuple_of(tuple_of(nb, ni, B.call(I32Add, i, B.call(const(32, 1)))), ni)


@composite("TokenSelectChunk", 2, ["C"], lambda S: ((("x", Array(S.C, BF16)),), Tuple(BF16, I32)), conformance="model-untested")
def TokenSelectChunkV2(B, S, x):
    """The step's scan to x[C - 2] from (-inf, 0, 0), then the last logit's test alone."""
    init = tuple_of(B.call(const(16, NEG_INF_BF16)), B.call(const(32, 0)), B.call(const(32, 0)))
    c = B.scan(TokenSelectChunkStep, init, xs=(x[0:S.C - 1],))[0] if S.C > 1 else init
    keep = B.call(BitNot, B.call(Bf16GtStrict, x[S.C - 1], c[0]))
    return tuple_of(B.call(SelectBf16, keep, c[0], x[S.C - 1]), B.call(SelectI32, keep, c[1], c[2]))


def _combine_signature(S):
    n = len(chunks(S.V, S.C))
    return (("x0", BF16), ("best", Array(n, BF16)), ("idx", Array(n, I32))), I32


@composite("TokenSelectCombine", 2, ["V", "C"], _combine_signature, conformance="model-untested")
def TokenSelectCombineV2(B, S, x0, best, idx):
    n = len(chunks(S.V, S.C))
    run, run_i = x0, B.call(const(32, 0))
    for c in range(n):
        keep = B.call(BitNot, B.call(Bf16GtStrict, best[c], run))
        at = idx[c] if c == 0 else B.call(I32Add, idx[c], B.call(const(32, c * S.C)))
        run_i = B.call(SelectI32, keep, run_i, at)
        if c < n - 1:
            run = B.call(SelectBf16, keep, run, best[c])
    return run_i
