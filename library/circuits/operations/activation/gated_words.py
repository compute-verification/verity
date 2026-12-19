"""vLLM's CUDA gated activations on bf16 words, and the registered tables two of them read.

    SiluMulBf16_v1    (g, u) -> bf16(f32(bf16(silu(g))) * u), silu correctly rounded, NaN 0x7FC0
    SiluMul_v1{I}     (gu: 2 I) -> I, gate = gu[:I], up = gu[I:], a `SiluMulBf16_v1` each
    SiluMulBf16_v2    (g, u) -> bf16(f32(bf16(silu(g))) * (u + 0.0f)), silu as ``f / (1 + expf(-f))`` computes it, NaN 0x7FFF
    SiluMul_v2{I}     a `SiluMulBf16_v2` each
    TanhF32Rn_v1      RN32(tanh(x)), the stand-in for CUDA's tanhf
    GeluTanhMulBf16_v1  (g, u) -> bf16(f32(bf16(gelu_tanh(g))) * (u + 0.0f))
    GeluErfBf16_v1    the kernel's word of ``aten.gelu`` at each bf16 word, measured (`gelu_erf_words`)

The registered table `gelu_tanh_bf16` holds the activation word of every bf16 gate word (`gelu_tanh_bf16_words`); `tanh_rn`
holds RN32(tanh) on the words of [`TANH_RN_LO`, `TANH_RN_HI`), below which tanh is the identity and from which it is ±1
(`tanh_rn_entry`).
"""
from __future__ import annotations

from functools import cache

from verity.circuits.ops.fp32 import (
    BF16_NAN_F2FP,
    BF16_NAN_TORCH,
    bf16_gelu_tanh_bits,
    bf16_to_f32_bits,
    f32_add_bits,
    f32_mul_bits,
    f32_silu_bits,
    f32_tanh_bits,
    f32_to_bf16_rn_bits,
)
from verity.circuits.types import Array

from operations.activation.gated_reference import _silu_cuda_expf_f32 as silu_f32_bits
from operations.activation.gelu_erf_words import gelu_erf_words
from operations.math.words import BF16, F32
from operations.unregistered import composite, primitive

__all__ = ["TANH_RN_HI", "TANH_RN_LO", "GeluErfBf16", "GeluTanhMulBf16", "SiluMul", "SiluMulBf16", "SiluMulBf16V1", "SiluMulV1",
           "TanhF32Rn", "gelu_tanh_bf16_words", "silu_f32_bits", "tanh_rn_entry"]

TANH_RN_LO, TANH_RN_HI = 0x39B89BA3, 0x41102CB4
_GATE_UP = [("g", BF16), ("u", BF16)]


def _product(activation: int, u: int, plus_zero: bool, nan: int) -> int:
    """bf16(f32(activation) * f32(u)); with ``plus_zero`` the kernel's ``u + 0.0f`` first, which makes -0 +0."""
    uf = bf16_to_f32_bits(u)
    return f32_to_bf16_rn_bits(f32_mul_bits(bf16_to_f32_bits(activation), f32_add_bits(uf, 0) if plus_zero else uf), nan)


def _halves_signature(S):
    return (("gu", Array(2 * S.I, BF16)),), Array(S.I, BF16)


@primitive("SiluMulBf16", 1, _GATE_UP, BF16, conformance="exact-model-tested", tables=(("silu_bf16", "registered"),))
def SiluMulBf16V1(g: int, u: int) -> int:
    return _product(f32_to_bf16_rn_bits(f32_silu_bits(bf16_to_f32_bits(g)), BF16_NAN_TORCH), u, False, BF16_NAN_TORCH)


@composite("SiluMul", 1, ["I"], _halves_signature, conformance="exact-model-tested")
def SiluMulV1(B, S, gu):
    return B.batch(SiluMulBf16V1, gu[0:S.I], gu[S.I:2 * S.I], axes=(0, 0))


@primitive("SiluMulBf16", 2, _GATE_UP, BF16, conformance="exact-model-tested")
def SiluMulBf16(g: int, u: int) -> int:
    return _product(f32_to_bf16_rn_bits(silu_f32_bits(bf16_to_f32_bits(g)), BF16_NAN_F2FP), u, True, BF16_NAN_F2FP)


@composite("SiluMul", 2, ["I"], _halves_signature, conformance="exact-model-tested")
def SiluMul(B, S, gu):
    return B.batch(SiluMulBf16, gu[0:S.I], gu[S.I:2 * S.I], axes=(0, 0))


@primitive("TanhF32Rn", 1, [("x", F32)], F32, conformance="quarantine", tables=(("tanh_rn", "registered"),))
def TanhF32Rn(x: int) -> int:
    return f32_tanh_bits(x)


@primitive("GeluTanhMulBf16", 1, _GATE_UP, BF16, conformance="quarantine", tables=(("gelu_tanh_bf16", "registered"),))
def GeluTanhMulBf16(g: int, u: int) -> int:
    return _product(bf16_gelu_tanh_bits(g), u, True, BF16_NAN_F2FP)


@primitive("GeluErfBf16", 1, [("x", BF16)], BF16, conformance="quarantine", tables=(("gelu_erf_bf16", "registered"),))
def GeluErfBf16(x: int) -> int:
    return int(gelu_erf_words()[x & 0xFFFF])


@cache
def gelu_tanh_bf16_words() -> tuple[int, ...]:
    """The registered `gelu_tanh_bf16`, in index order."""
    return tuple(bf16_gelu_tanh_bits(g) for g in range(1 << 16))


def tanh_rn_entry(i: int) -> int:
    """`tanh_rn`'s entry ``i``: `TanhF32Rn_v1` at the region's word whose low 27 bits are ``i``, 0 where it has none."""
    word = 0x38000000 | i if (0x38000000 | i) >= TANH_RN_LO else 0x40000000 | i
    return f32_tanh_bits(word) if TANH_RN_LO <= word < TANH_RN_HI else 0
