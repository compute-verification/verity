"""vLLM's CUDA `rotary_embedding_kernel` (NeoX) on words: a head's halves rotated by the bf16 cos/sin cache row
``cs = [cos | sin]``, each product pair one FFMA rounded to bf16.

    RopeOut_v1      (x, y, c, s) -> bf16(RN32(x c - y s))
    RopeOutAdd_v1   (x, y, c, s) -> bf16(RN32(y c + x s))
    RoPEHead_v1{D}          out[i] = RopeOut(x[i], x[i + D/2]), out[i + D/2] = RopeOutAdd(x[i], x[i + D/2])
    RoPE_v1{NHEADS, D}      every head by the one row
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.ops.fp32 import BF16_NAN_TORCH, bf16_to_f32_bits, f32_fma_bits, f32_mul_bits, f32_to_bf16_rn_bits
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array

from operations.math.words import BF16
from operations.unregistered import composite, primitive

__all__ = ["RoPE", "RoPEHead", "RopeOut", "RopeOutAdd"]

#: the cos/sin row is the GPU's: a rebuild of vLLM's cache on a CPU differs from it in some words
CONFORMANCE = "exact-model-tested; the cos/sin row is an input, the cache vLLM builds with CUDA's cosf and sinf"
_WORDS = [("x", BF16), ("y", BF16), ("c", BF16), ("s", BF16)]


def _rotate(a: int, b: int, c: int, s: int, sign: int) -> int:
    """bf16(fma(a, c, ±(b s))): a product of two bf16 words is exact in f32."""
    t = f32_mul_bits(bf16_to_f32_bits(b), bf16_to_f32_bits(s)) ^ sign
    return f32_to_bf16_rn_bits(f32_fma_bits(bf16_to_f32_bits(a), bf16_to_f32_bits(c), t), BF16_NAN_TORCH)


@primitive("RopeOut", 1, _WORDS, BF16, conformance="exact-model-tested")
def RopeOut(x: int, y: int, c: int, s: int) -> int:
    return _rotate(x, y, c, s, 0x80000000)


@primitive("RopeOutAdd", 1, _WORDS, BF16, conformance="exact-model-tested")
def RopeOutAdd(x: int, y: int, c: int, s: int) -> int:
    return _rotate(y, x, c, s, 0)


@composite("RoPEHead", 1, ["D"], lambda S: ((("x", Array(S.D, BF16)), ("cs", Array(S.D, BF16))), Array(S.D, BF16)),
           conformance=CONFORMANCE)
def RoPEHead(B, S, x, cs):
    half = S.D // 2
    operands = (x[0:half], x[half:S.D], cs[0:half], cs[half:S.D])
    low = B.batch(RopeOut, *operands, axes=(0, 0, 0, 0))
    high = B.batch(RopeOutAdd, *operands, axes=(0, 0, 0, 0))
    return Coll(Array(S.D, BF16), concat([low.refs, high.refs]))


@composite("RoPE", 1, ["NHEADS", "D"],
           lambda S: ((("x", Array(S.NHEADS, Array(S.D, BF16))), ("cs", Array(S.D, BF16))), Array(S.NHEADS, Array(S.D, BF16))),
           conformance=CONFORMANCE)
def RoPE(B, S, x, cs):
    return B.batch(bind(RoPEHead, D=S.D), x, cs, axes=(0, None))
