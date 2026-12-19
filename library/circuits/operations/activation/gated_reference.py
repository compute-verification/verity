"""`gated.GatedActivation`'s reference on bf16 words in numpy: each routine's activation as a 65,536-word table of the gate word, then
``bf16_rn(f32(a) * f32(u))``."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from verity.circuits.ops import fp32 as W

from operations.activation.gelu_erf_words import gelu_erf_words

NAN_TORCH = W.BF16_NAN_TORCH
NAN_F2FP = W.BF16_NAN_F2FP
#: ln of the smallest real RN32 sends to +inf, (2 - 2^-24) 2^127
LN_F32_OVERFLOW = math.log((2.0 - 2.0 ** -24) * 2.0 ** 127)


def _silu_cuda_expf_f32(g: int) -> int:
    """``f / (1.0f + expf(-f))`` on an f32 word: NaN and -inf NaN, -0 kept, -0 where expf(-f) overflows."""
    c, v = W.f32_decode(g)
    if c in (2, -1):
        return W.F32_NAN
    if c == 1:
        return 0x7F800000
    if g == 0x80000000 or -float(v) >= LN_F32_OVERFLOW:
        return 0x80000000
    return W.f32_silu_bits(g)


def _silu_correctly_rounded_f32(g: int) -> int:
    c, v = W.f32_decode(g)
    if c == 0 and v == 0:
        return 0
    return W.f32_silu_bits(g)


_ACTIVATIONS = {
    ("silu", "correctly_rounded"): lambda g: W.f32_to_bf16_rn_bits(_silu_correctly_rounded_f32(W.bf16_to_f32_bits(g)), NAN_TORCH),
    ("silu", "cuda_expf"): lambda g: W.f32_to_bf16_rn_bits(_silu_cuda_expf_f32(W.bf16_to_f32_bits(g)), NAN_F2FP),
    ("gelu_tanh", "cuda"): W.bf16_gelu_tanh_bits,
}
#: (activation, routine) -> (the up word passes `+ 0.0f`, the product's NaN word)
_PRODUCT = {("silu", "correctly_rounded"): (False, NAN_TORCH), ("silu", "cuda_expf"): (True, NAN_F2FP), ("gelu_tanh", "cuda"): (True, NAN_F2FP),
            ("gelu_erf", "cuda"): (True, NAN_F2FP)}


@lru_cache(maxsize=None)
def activation_words(act: str, routine: str) -> np.ndarray:
    """The activation's bf16 word for each of the 65,536 bf16 gate words."""
    if (act, routine) == ("gelu_erf", "cuda"):
        return gelu_erf_words()
    f = _ACTIVATIONS[(act, routine)]
    out = np.fromiter((f(g) for g in range(1 << 16)), dtype=np.uint16, count=1 << 16)
    out.flags.writeable = False
    return out


def _bf16_rn(x: np.ndarray, nan: int) -> np.ndarray:
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(x), np.uint16(nan), r)


def gated_activation(act: str, routine: str, gate: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """``GatedActivation_v1{activation, routine, quantization=None}`` on bf16 words (uint16 arrays of one shape); without up, act(gate)."""
    a = activation_words(act, routine)[np.asarray(gate, dtype=np.uint16)]
    if up is None:
        return a
    plus_zero, nan = _PRODUCT[(act, routine)]
    u = np.asarray(up, dtype=np.uint16)
    if plus_zero:
        u = np.where(u == 0x8000, np.uint16(0), u)
    af = (a.astype(np.uint32) << 16).view(np.float32)
    uf = (u.astype(np.uint32) << 16).view(np.float32)
    with np.errstate(all="ignore"):
        return _bf16_rn(af * uf, nan)
