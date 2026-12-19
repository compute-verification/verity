"""ATen's element-wise bf16 kernels on words, each computed in f32 and stored with one rounding.

    ResidualAdd_v1{N}            (x, r) -> N: ``aten.add``, one f32 add a word
    Bf16MulScalarTensor_v1{N}    (x: N, s: one word, a 0-d tensor's) -> N: ``bf16(f32(x_j) * f32(s))``, NaN 0x7FFF
"""
from __future__ import annotations

from verity.circuits.ops.fp32 import Bf16Add, F32Mul
from verity.circuits.ops.prims import Bf16ToF32, F2fpBf16
from verity.circuits.types import Array

from operations.math.words import BF16
from operations.unregistered import composite

__all__ = ["Bf16MulScalarTensor", "ResidualAdd"]


@composite("ResidualAdd", 1, ["N"], lambda S: ((("x", Array(S.N, BF16)), ("r", Array(S.N, BF16))), Array(S.N, BF16)),
           conformance="exact-model-tested")
def ResidualAdd(B, S, x, r):
    return B.batch(Bf16Add, x, r, axes=(0, 0))


@composite("Bf16MulScalarTensor", 1, ["N"], lambda S: ((("x", Array(S.N, BF16)), ("s", Array(1, BF16))), Array(S.N, BF16)),
           conformance="exact-model-tested")
def Bf16MulScalarTensor(B, S, x, s):
    xf = B.batch(Bf16ToF32, x, axes=(0,))
    return B.batch(F2fpBf16, B.batch(F32Mul, xf, B.call(Bf16ToF32, s[0]), axes=(0, None)), axes=(0,))
