"""vLLM's `fused_moe_kernel` on words: one (token, slot) pair's product with its routed expert's weight.

    MoeExpertRow_v1{E, K}           (e: i32, slab: E x K bf16) -> slab[e], K bf16
    MoeExpertCoordinate_v1{E, K}    (x: K bf16, e, slab) -> bf16      `GemmCoordinate_v1` of x and slab[e]
    MoeExpertGemm_v1{E, K, N}       (x, e, w: E x N x K bf16) -> N bf16
    MoeExpertCoordinateW_v1{E, K}   (x, e, g: f32, slab) -> bf16      bf16(DotBf16_v1(x, slab[e]) * g), the routed weight g
    MoeExpertGemmW_v1{E, K, N}      (x, e, g, w) -> N bf16
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.ops.fp32 import F32Mul
from verity.circuits.ops.prims import F2fpBf16
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.types import Array

from operations.linear.matmul_words import DotBf16, GemmCoordinate
from operations.math.words import BF16, F32, I32
from operations.select.gather_words import gather_bf16
from operations.unregistered import composite

__all__ = ["MoeExpertCoordinate", "MoeExpertCoordinateW", "MoeExpertGemm", "MoeExpertGemmW", "MoeExpertRow"]


def _slab(S):
    return Array(S.E, Array(S.K, BF16))


def _weight(S):
    return Array(S.E, Array(S.N, Array(S.K, BF16)))


def _by_output(w: Coll, E: int, N: int, K: int) -> Coll:
    """``w[e][n][k]`` as ``[n][e][k]``, each output's slab."""
    return Coll(Array(N, Array(E, Array(K, BF16))), concat([strided_view(w, n * K, K, N * K, 1, E * K) for n in range(N)]))


@composite("MoeExpertRow", 1, ["E", "K"], lambda S: ((("e", I32), ("slab", _slab(S))), Array(S.K, BF16)))
def MoeExpertRow(B, S, e, slab):
    columns = Coll(Array(S.K, Array(S.E, BF16)), strided_view(slab, 0, S.E, 1, S.K, S.K * S.E))
    return B.batch(gather_bf16(S.E), e, columns, axes=(None, 0))


@composite("MoeExpertCoordinate", 1, ["E", "K"], lambda S: ((("x", Array(S.K, BF16)), ("e", I32), ("slab", _slab(S))), BF16))
def MoeExpertCoordinate(B, S, x, e, slab):
    return B.call(bind(GemmCoordinate, K=S.K), x, B.call(bind(MoeExpertRow, E=S.E, K=S.K), e, slab))


@composite("MoeExpertGemm", 1, ["E", "K", "N"],
           lambda S: ((("x", Array(S.K, BF16)), ("e", I32), ("w", _weight(S))), Array(S.N, BF16)))
def MoeExpertGemm(B, S, x, e, w):
    return B.batch(bind(MoeExpertCoordinate, E=S.E, K=S.K), x, e, _by_output(w, S.E, S.N, S.K), axes=(None, None, 0))


@composite("MoeExpertCoordinateW", 1, ["E", "K"],
           lambda S: ((("x", Array(S.K, BF16)), ("e", I32), ("g", F32), ("slab", _slab(S))), BF16))
def MoeExpertCoordinateW(B, S, x, e, g, slab):
    row = B.call(bind(MoeExpertRow, E=S.E, K=S.K), e, slab)
    return B.call(F2fpBf16, B.call(F32Mul, B.call(bind(DotBf16, K=S.K), x, row), g))


@composite("MoeExpertGemmW", 1, ["E", "K", "N"],
           lambda S: ((("x", Array(S.K, BF16)), ("e", I32), ("g", F32), ("w", _weight(S))), Array(S.N, BF16)))
def MoeExpertGemmW(B, S, x, e, g, w):
    return B.batch(bind(MoeExpertCoordinateW, E=S.E, K=S.K), x, e, g, _by_output(w, S.E, S.N, S.K), axes=(None, None, None, 0))
