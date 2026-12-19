"""`log_softmax`'s functions on bf16 (uint16) and f32 (uint32) words, rows on the first axis: torch's CUDA kernel's pieces in
its own order, every f32 NaN 0x7FFFFFFF; and the reference log-softmax."""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.numerics import torch_kernels as TK
from op_circuits.registry.ref_prims import f32_log_rn_bits
from operations import reference_numpy as RN

U32 = np.uint32
LOWEST = U32(0xFF7FFFFF)
LANES, VECTOR, SPAN = 32, 4, 4096


def _scalar(name: str, routine: str, x) -> np.ndarray:
    from operations.math import libdevice

    x = np.asarray(x, U32)
    out = evaluate_words(bind(getattr(libdevice, name), routine=routine), x.reshape(-1))
    return TK.canon(np.asarray(out, U32).reshape(x.shape))


def expf(x) -> np.ndarray:
    return _scalar("ExpF32", "cuda_expf", x)


def logf(x) -> np.ndarray:
    return _scalar("LogF32", "cuda_logf", x)


def tiles(x) -> np.ndarray:
    """Rows (R, width) as their 32 tiles (R, 32, width / 32): tile w is columns 4096k + 128w + c, in that order."""
    x = np.atleast_2d(np.asarray(x))
    R, width = x.shape
    return x.reshape(R, width // SPAN, LANES, 128).transpose(0, 2, 1, 3).reshape(R, LANES, -1)


def _threads(tile) -> np.ndarray:
    """A tile's logits (R, width / 32) as f32 (R, 32 threads, loads x 4) in each thread's order."""
    t = TK.f32(np.asarray(tile, np.uint16))
    return t.reshape(t.shape[0], -1, LANES, VECTOR).transpose(0, 2, 1, 3).reshape(t.shape[0], LANES, -1)


def tile_max(tile) -> np.ndarray:
    v = _threads(tile)
    m = np.full(v.shape[:2], LOWEST, U32)
    for i in range(v.shape[2]):
        m = TK.fmaxf(m, v[:, :, i])
    return TK.warp_reduce(m, TK.max_combine)


def tile_sum_exp(tile, tile_maxes) -> np.ndarray:
    v = _threads(tile)
    e = expf(TK.add(v, TK.neg(TK.warp_reduce(tile_maxes, TK.max_combine))[:, None, None]))
    s = np.zeros(v.shape[:2], U32)
    for i in range(v.shape[2]):
        s = TK.add(s, e[:, :, i])
    return TK.warp_reduce(s, TK.add)


def element(x, mx, ls) -> np.ndarray:
    return TK.add(TK.add(TK.f32(x), TK.neg(mx)), TK.neg(ls))


def reference_log_softmax(x, format: str) -> np.ndarray:
    xf = RN.widen(x, format)
    m = xf[..., 0]
    for i in range(1, xf.shape[-1]):
        m = RN.maximum(m, xf[..., i])
    d = RN.sub(xf, m[..., None])
    s = RN._sum(RN.exp(d))
    log = np.array([f32_log_rn_bits(int(v)) for v in np.ravel(s)], np.uint32).reshape(np.shape(s))
    return RN.narrow(RN.sub(d, log[..., None]), format)
