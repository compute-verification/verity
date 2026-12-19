"""The batch-invariant linear on words: a row of ``x @ W^T`` as chains of the Ampere k16 step, and its bias as a second
node.

    DotBf16_v1{K}           the f32 accumulator after K/16 `AmpereBF16TcDot16` steps in ascending k from +0
    GemmCoordinate_v1{K}    one output word: ``cvt.rn.bf16.f32`` of the accumulator
    Gemm_v1{K, N}           (x: K, w: N x K) -> N words
    BiasAdd_v1{N}           ``aten.add`` of two bf16 rows, one f32 add a word
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.ops.fp32 import Bf16Add
from verity.circuits.ops.prims import ZERO32, AmpereBF16TcDot16, F2fpBf16
from verity.circuits.types import Array

from operations.math.words import BF16, F32
from operations.unregistered import composite

__all__ = ["BiasAdd", "DotBf16", "Gemm", "GemmCoordinate"]


@composite("DotBf16", 1, ["K"], lambda S: ((("x", Array(S.K, BF16)), ("w", Array(S.K, BF16))), F32),
           conformance="exact-model-tested")
def DotBf16(B, S, x, w):
    acc = B.call(ZERO32)
    for k in range(0, S.K - S.K % 16, 16):
        acc = B.call(AmpereBF16TcDot16, acc, x[k:k + 16], w[k:k + 16])
    return acc


@composite("GemmCoordinate", 1, ["K"], lambda S: ((("x", Array(S.K, BF16)), ("wrow", Array(S.K, BF16))), BF16),
           conformance="exact-model-tested")
def GemmCoordinate(B, S, x, wrow):
    return B.call(F2fpBf16, B.call(bind(DotBf16, K=S.K), x, wrow))


@composite("Gemm", 1, ["K", "N"], lambda S: ((("x", Array(S.K, BF16)), ("w", Array(S.N, Array(S.K, BF16)))), Array(S.N, BF16)),
           conformance="exact-model-tested")
def Gemm(B, S, x, w):
    return B.batch(bind(GemmCoordinate, K=S.K), x, w, axes=(None, 0))


@composite("BiasAdd", 1, ["N"], lambda S: ((("y", Array(S.N, BF16)), ("b", Array(S.N, BF16))), Array(S.N, BF16)),
           conformance="exact-model-tested")
def BiasAdd(B, S, y, b):
    return B.batch(Bf16Add, y, b, axes=(0, 0))
