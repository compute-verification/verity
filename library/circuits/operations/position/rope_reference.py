"""`rope.RotaryEmbedding`'s reference on bf16 words in numpy, vectorised over rows."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import derived_rows as DR

SIGN = np.uint32(0x80000000)
#: the kernel's bf16 store of an f32 word
STORES = {"vllm": DR.bf16_rn_torch, "inductor": DR.f2fp_bf16}


def _normed(x: np.ndarray, weight: np.ndarray, eps: int, qk_norm: tuple[int, int, int]) -> np.ndarray:
    """``(x * rstd) * weight`` in f32, rstd by the inductor kernel's reduction, eps an f32 word."""
    from op_circuits.numerics.inductor_rows import rstd_rows

    D = x.shape[-1]
    xf = DR.bf16_to_f32_words(x.reshape(-1, D))
    e = float(np.array(eps, dtype=np.uint32).view(np.float32))
    XBLOCK, R0_BLOCK, NUM_WARPS = qk_norm
    rstd = rstd_rows(xf, N=D, EPS=e, XBLOCK=XBLOCK, R0_BLOCK=R0_BLOCK, NUM_WARPS=NUM_WARPS)
    return DR.mul_rn(DR.mul_rn(xf, rstd[:, None]), DR.bf16_to_f32_words(weight)).reshape(x.shape)


def _aten(x: np.ndarray, cs: np.ndarray) -> np.ndarray:
    from op_circuits.numerics import torch_kernels as TK

    R = x.shape[-1] // 2
    c, s = np.concatenate([cs[..., :R]] * 2, -1), np.concatenate([cs[..., R:]] * 2, -1)
    r = np.concatenate([x[..., R:] ^ np.uint16(0x8000), x[..., :R]], -1)
    return TK.bf16_add(TK.bf16_mul(x, c), TK.bf16_mul(r, s)).astype(np.uint16)


def rotary_embedding(x, cos_sin, *, pairing: str, routine: str, norm=None, weight=None, eps=None) -> np.ndarray:
    """x (..., heads, width) and cos_sin (..., width) bf16 words, the cache row broadcast over the heads
    -> (..., heads, width) bf16 words."""
    x, cs = np.asarray(x, dtype=np.uint16), np.asarray(cos_sin, dtype=np.uint16)
    R = x.shape[-1] // 2
    if routine == "aten":
        return _aten(x, cs[..., None, :])
    xf = DR.bf16_to_f32_words(x) if norm is None else _normed(x, np.asarray(weight, dtype=np.uint16), eps, norm)
    c, s = DR.bf16_to_f32_words(cs[..., None, :R]), DR.bf16_to_f32_words(cs[..., None, R:])
    store = STORES[routine]
    if pairing == "halves":
        a, b = xf[..., :R], xf[..., R:]
        return np.concatenate([store(DR.fma_rn(a, c, DR.mul_rn(b, s) ^ SIGN)), store(DR.fma_rn(b, c, DR.mul_rn(a, s)))], axis=-1)
    a, b = xf[..., 0::2], xf[..., 1::2]
    out = np.empty(x.shape, dtype=np.uint16)
    out[..., 0::2] = store(DR.fma_rn(a, c, DR.mul_rn(b, s) ^ SIGN))
    out[..., 1::2] = store(DR.fma_rn(a, s, DR.mul_rn(b, c)))
    return out
