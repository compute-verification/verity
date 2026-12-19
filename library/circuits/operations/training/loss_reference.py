"""`loss`'s functions on bf16 (uint16) and f32 (uint32) words, rows on the first axis: torch's CUDA kernels in their own order,
every f32 NaN 0x7FFFFFFF and every bf16 rounding F2FP's; and the reference log-softmax."""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.numerics import torch_kernels as TK
from op_circuits.registry.ref_prims import f32_log_rn_bits
from operations import reference_numpy as RN

U32 = np.uint32
LOWEST = U32(0xFF7FFFFF)
NO_POSITION = U32(0xFFFFFFFF)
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


def row_end(tile_maxes, tile_sums, x_target) -> np.ndarray:
    """(R, 3): max, logsum, the target's log-probability."""
    mx, ls = TK.warp_reduce(tile_maxes, TK.max_combine), logf(TK.warp_reduce(tile_sums, TK.add))
    return np.stack([mx, ls, element(x_target, mx, ls)], 1)


def row(x, target) -> np.ndarray:
    x, t = np.atleast_2d(np.asarray(x, np.uint16)), np.asarray(target, U32).reshape(-1)
    width = x.shape[1]
    ts = tiles(x)
    m = np.stack([tile_max(ts[:, w]) for w in range(LANES)], 1)
    s = np.stack([tile_sum_exp(ts[:, w], m) for w in range(LANES)], 1)
    xt = np.where(t < width, x[np.arange(len(x)), np.minimum(t, width - 1)], 0x7FFF)
    return row_end(m, s, xt)


def nll_loss(log_probability, target, width: int, reduction: str) -> np.ndarray:
    """(R, 2): the loss and total_weight of each set of rows (R, rows)."""
    from operations.training.loss import nll_threads

    lp, t = np.atleast_2d(np.asarray(log_probability, U32)), np.atleast_2d(np.asarray(target, U32))
    R, rows = lp.shape
    T = nll_threads(rows)
    sh = np.zeros((R, T), U32)
    for i in range(rows):
        sh[:, i % T] = np.where(t[:, i] < width, TK.add(sh[:, i % T], TK.neg(lp[:, i])), sh[:, i % T])
    stride = T // 2
    while stride:
        sh[:, :stride] = TK.add(sh[:, :stride], sh[:, stride:2 * stride])
        stride //= 2
    tw = np.asarray((t < width).sum(1), np.float32).view(U32)
    return np.stack([TK.div(sh[:, 0], tw) if reduction == "mean" else sh[:, 0], tw], 1)


def nll_loss_backward(gradient, total_weight, reduction: str) -> np.ndarray:
    g = np.asarray(gradient, U32)
    return TK.neg(TK.div(g, np.asarray(total_weight, U32)) if reduction == "mean" else g)


def targets(target, gradient, width: int) -> np.ndarray:
    """(R, 33): the target's position in each tile (NO_POSITION where it isn't), then +0 + gradient (+0 if invalid)."""
    t, g = np.asarray(target, U32), np.asarray(gradient, U32)
    valid = t < width
    pos = np.full((len(t), LANES), NO_POSITION, U32)
    k, w, c = t >> 12, (t >> 7) & 31, t & 127
    rows = np.nonzero(valid)[0]
    pos[rows, w[rows]] = (128 * k + c)[rows]
    return np.concatenate([pos, np.where(valid, TK.add(U32(0), g), U32(0))[:, None]], 1)


def element_backward(x, hit, mx, ls, s, g) -> np.ndarray:
    go = np.where(np.asarray(hit, bool), np.asarray(g, U32), U32(0))
    return TK.bf16(TK.fma(TK.neg(expf(element(x, mx, ls))), s, go))


def row_backward(x, target, mx, ls, g) -> np.ndarray:
    x, t = np.atleast_2d(np.asarray(x, np.uint16)), np.asarray(target, U32).reshape(-1)
    width = x.shape[1]
    hit = (np.arange(width)[None, :] == t[:, None]) & (t < width)[:, None]
    s = targets(t, g, width)[:, LANES]
    col = lambda a: np.asarray(a, U32)[:, None]  # noqa: E731
    return element_backward(x, hit, col(mx), col(ls), col(s), col(g))


def reference_log_softmax(x, format: str) -> np.ndarray:
    xf = RN.widen(x, format)
    m = xf[..., 0]
    for i in range(1, xf.shape[-1]):
        m = RN.maximum(m, xf[..., i])
    d = RN.sub(xf, m[..., None])
    s = RN._sum(RN.exp(d))
    log = np.array([f32_log_rn_bits(int(v)) for v in np.ravel(s)], np.uint32).reshape(np.shape(s))
    return RN.narrow(RN.sub(d, log[..., None]), format)
