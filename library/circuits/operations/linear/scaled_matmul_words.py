"""The block-scaled FP8 matmul on words: `ScaledMmFp8BlockCoordinate_v1{K, G}` (xq: K e4m3, sx: K/G f32, wrow: K e4m3,
sw: K/G f32) -> bf16. Per tile of G words in ascending order, the tile's G/32 `HopperE4m3QgmmaDot32` steps from +0, then
``acc = FFMA(tile, sx[b] * sw[b], acc)`` from +0; the output is ``cvt.rn.bf16.f32(acc)``."""
from __future__ import annotations

from verity.circuits.ops.fp32 import F32Fma, F32Mul
from verity.circuits.ops.prims import ZERO32, F2fpBf16, HopperE4m3QgmmaDot32
from verity.circuits.types import Array

from operations.math.words import BF16, E4M3, F32
from operations.unregistered import composite

__all__ = ["ScaledMmFp8BlockCoordinate"]


def _signature(S):
    scales = Array(S.K // S.G, F32)
    return (("xq", Array(S.K, E4M3)), ("sx", scales), ("wrow", Array(S.K, E4M3)), ("sw", scales)), BF16


@composite("ScaledMmFp8BlockCoordinate", 1, ["K", "G"], _signature, conformance="exact-model-tested")
def ScaledMmFp8BlockCoordinate(B, S, xq, sx, wrow, sw):
    if S.K % S.G or S.G % 32:
        raise ValueError(f"ScaledMmFp8BlockCoordinate: K a multiple of G and G of 32 (K={S.K}, G={S.G})")
    acc = B.call(ZERO32)
    for b in range(S.K // S.G):
        tile = B.call(ZERO32)
        for lo in range(b * S.G, (b + 1) * S.G, 32):
            tile = B.call(HopperE4m3QgmmaDot32, tile, xq[lo:lo + 32], wrow[lo:lo + 32])
        acc = B.call(F32Fma, tile, B.call(F32Mul, sx[b], sw[b]), acc)
    return B.call(F2fpBf16, acc)
