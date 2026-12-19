"""`rope.RotaryEmbedding`'s reference on bf16 words in numpy, vectorised over rows."""
from __future__ import annotations

import numpy as np

from verity.circuits.kernels import tc as CK
from verity.circuits.ops import mufu as MW

from operations.math import arrays as A
from operations.position.rope import WARP, norm_layout

SIGN = np.uint32(0x80000000)
#: the kernel's bf16 store of an f32 word
STORES = {"vllm": lambda u: CK.f32_to_bf16_rn_batch(u)[0], "inductor": A.f2fp_bf16}


def _lane0(v: np.ndarray) -> np.ndarray:
    """Lane 0 of the xor butterfly of adds over v (rows, lanes)."""
    off = v.shape[1] // 2
    while off:
        v = A.add_rn(v[:, :off], v[:, off:2 * off])
        off //= 2
    return v[:, 0]


def _rstd(xf: np.ndarray, eps: int, norm: tuple[int, int, int]) -> np.ndarray:
    """``rsqrt.approx(sum(x^2) / width + eps)`` of each row of f32 words, the sum in the launch's order."""
    rows, width = xf.shape
    threads, chunks, vector = norm_layout(width, *norm)
    block = norm[1]
    acc = np.zeros((rows, block), np.uint32)
    for k in range(chunks):
        lo, hi = k * block, min(width, (k + 1) * block)
        acc[:, :hi - lo] = A.fma_rn(xf[:, lo:hi], xf[:, lo:hi], acc[:, :hi - lo])
    columns = acc.reshape(rows, threads, vector)
    s = columns[:, :, 0]
    for i in range(1, vector):
        s = A.add_rn(s, columns[:, :, i])
    lanes = min(threads, WARP)
    total = _lane0(_lane0(s.reshape(rows * (threads // lanes), lanes)).reshape(rows, threads // lanes))
    n = np.full(rows, np.float32(width).view(np.uint32), np.uint32)
    rcp = MW.mufu_rcp_words(MW.div_full_divisor_words(n), MW.table("rcp"))
    mean = A.mul_rn(MW.div_full_scale_a_words(total, n), rcp)
    return MW.rsqrt_approx_words(A.add_rn(mean, np.full(rows, eps, np.uint32)), MW.table("rsq"))


def _normed(x: np.ndarray, weight: np.ndarray, eps: int, norm: tuple[int, int, int]) -> np.ndarray:
    """``(x * rstd) * weight`` in f32, rstd by the inductor kernel's reduction, eps an f32 word."""
    xf = A.bf16_to_f32_words(x.reshape(-1, x.shape[-1]))
    return A.mul_rn(A.mul_rn(xf, _rstd(xf, eps, norm)[:, None]), A.bf16_to_f32_words(weight)).reshape(x.shape)


def _aten(x: np.ndarray, cs: np.ndarray) -> np.ndarray:
    R = x.shape[-1] // 2
    c, s = np.concatenate([cs[..., :R]] * 2, -1), np.concatenate([cs[..., R:]] * 2, -1)
    r = np.concatenate([x[..., R:] ^ np.uint16(0x8000), x[..., :R]], -1)
    return A.bf16_add(A.bf16_mul(x, c), A.bf16_mul(r, s)).astype(np.uint16)


def rotary_embedding(x, cos_sin, *, pairing: str, routine: str, norm=None, weight=None, eps=None) -> np.ndarray:
    """x (..., heads, width) and cos_sin (..., width) bf16 words, the cache row broadcast over the heads
    -> (..., heads, width) bf16 words."""
    x, cs = np.asarray(x, dtype=np.uint16), np.asarray(cos_sin, dtype=np.uint16)
    R = x.shape[-1] // 2
    if routine == "aten":
        return _aten(x, cs[..., None, :])
    xf = A.bf16_to_f32_words(x) if norm is None else _normed(x, np.asarray(weight, dtype=np.uint16), eps, norm)
    c, s = A.bf16_to_f32_words(cs[..., None, :R]), A.bf16_to_f32_words(cs[..., None, R:])
    store = STORES[routine]
    if pairing == "halves":
        a, b = xf[..., :R], xf[..., R:]
        return np.concatenate([store(A.fma_rn(a, c, A.mul_rn(b, s) ^ SIGN)), store(A.fma_rn(b, c, A.mul_rn(a, s)))], axis=-1)
    a, b = xf[..., 0::2], xf[..., 1::2]
    out = np.empty(x.shape, dtype=np.uint16)
    out[..., 0::2] = store(A.fma_rn(a, c, A.mul_rn(b, s) ^ SIGN))
    out[..., 1::2] = store(A.fma_rn(a, s, A.mul_rn(b, c)))
    return out
