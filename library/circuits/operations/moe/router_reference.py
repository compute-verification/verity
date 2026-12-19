"""`router.ExpertRouter`'s reference in numpy: rows of logit words in, each row's (weights, ids) out."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import mufu

from operations.math import arrays as A
from operations.math.libdevice_words import nv_expf, sigmoid_accurate

U32 = np.uint32
ONE, HALF, NEG_INF, NAN_PTX = 0x3F800000, 0x3F000000, 0xFF800000, 0x7FFFFFFF
WARP_BUTTERFLY = (16, 8, 4, 2, 1)

_expf = np.frompyfunc(nv_expf, 1, 1)
_sigmoid = np.frompyfunc(sigmoid_accurate, 1, 1)
_tanh = np.frompyfunc(mufu.MufuTanh.evaluate, 1, 1)


def _f32(x: float) -> int:
    return int(np.float32(x).view(U32))


def _c(w: int, like) -> np.ndarray:
    return np.full(np.shape(like), w, dtype=U32)


def _is_nan(u) -> np.ndarray:
    return ((u & U32(0x7F800000)) == U32(0x7F800000)) & ((u & U32(0x7FFFFF)) != 0)


def _gpu_nan(u) -> np.ndarray:
    return np.where(_is_nan(u), U32(NAN_PTX), u).astype(U32)


def _add_ftz(a, b) -> np.ndarray:
    return _gpu_nan(A.ftz(A.add_rn(A.ftz(a), A.ftz(b))))


def _mul_ftz(a, b) -> np.ndarray:
    return _gpu_nan(A.ftz(A.mul_rn(A.ftz(a), A.ftz(b))))


def _rn(op, a, b) -> np.ndarray:
    with np.errstate(all="ignore"):
        return A.as_u32(op(A.as_f32(np.asarray(a, U32)), A.as_f32(np.asarray(b, U32))))


def _order_key(u) -> np.ndarray:
    """u's place in f32's order, +0 and -0 at one place."""
    u = np.asarray(u, U32)
    neg = ((u >> 31) == 1) & ((u & U32(0x7FFFFFFF)) != 0)
    return np.where(neg, ~u, u | U32(0x80000000)).astype(U32)


def _twiddle_key(u) -> np.ndarray:
    u = np.asarray(u, U32)
    return np.where(u >> 31, ~u, u | U32(0x80000000)).astype(U32)


def _fmaxf(a, b) -> np.ndarray:
    fa, fb = A.as_f32(a), A.as_f32(b)
    na, nb = np.isnan(fa), np.isnan(fb)
    big = np.where(fa > fb, a, np.where(fb > fa, b, np.where((a >> 31) == 0, a, b)))
    return np.where(na & nb, U32(NAN_PTX), np.where(na, b, np.where(nb, a, big))).astype(U32)


def _butterfly(op, lanes: list) -> np.ndarray:
    mask = len(lanes) // 2
    while mask >= 1:
        lanes = [op(lanes[t], lanes[t ^ mask]) for t in range(len(lanes))]
        mask //= 2
    return lanes[0]


def _lane0_sum(z: list, op) -> np.ndarray:
    """Lane 0's warp reduction of z (the other lanes +0), an add of a +0 lane dropped."""
    lanes: list = list(z) + [None] * (32 - len(z))
    for m in WARP_BUTTERFLY:
        lanes = [a if b is None else b if a is None else op(a, b) for a, b in ((lanes[t], lanes[t ^ m]) for t in range(32))]
    return lanes[0]


def _select(keys: np.ndarray, topk: int) -> np.ndarray:
    """Each row's topk experts by key descending, then lower expert first."""
    return np.argsort(-keys.astype(np.int64), axis=-1, kind="stable")[..., :topk]


def _probabilities(logits: np.ndarray, vpt: int) -> np.ndarray:
    x = A.bf16_to_f32_words(logits)
    E = x.shape[-1]
    threads = [x[..., t * vpt:(t + 1) * vpt] for t in range(E // vpt)]
    tmax = []
    for th in threads:
        m = th[..., 0]
        for j in range(1, vpt):
            m = _fmaxf(m, th[..., j])
        tmax.append(m)
    rmax = _butterfly(_fmaxf, tmax)
    ex = _expf(_rn(np.subtract, x, rmax[..., None])).astype(U32)
    tsum = []
    for t in range(E // vpt):
        s = _rn(np.add, _c(0, ex[..., 0]), ex[..., t * vpt])
        for j in range(1, vpt):
            s = _rn(np.add, s, ex[..., t * vpt + j])
        tsum.append(s)
    q = _rn(np.multiply, ex, _rn(np.divide, _c(ONE, tsum[0]), _butterfly(lambda a, b: _rn(np.add, a, b), tsum))[..., None])
    return np.where((q & U32(0x7F800000)) == U32(0x7F800000), U32(0), q).astype(U32)


def _softmax(logits, topk, renorm, vpt):
    p = _probabilities(logits, vpt)
    ids = _select(_order_key(p), topk)
    w = np.take_along_axis(p, ids, axis=-1)
    if renorm:
        acc = _rn(np.add, _c(0, w[..., 0]), w[..., 0])
        for k in range(1, topk):
            acc = _rn(np.add, acc, w[..., k])
        pos = A.as_f32(acc) > 0
        scale = _rn(np.divide, _c(ONE, acc), np.where(pos, acc, U32(ONE)))
        w = _rn(np.multiply, w, scale[..., None])
    return w, ids


def _sigmoid_bias(logits, bias, topk, scale, routine):
    x, b = np.asarray(logits, U32), np.broadcast_to(np.asarray(bias, U32), np.shape(logits))
    sig = _sigmoid(x).astype(U32)
    biased = _rn(np.add, b, sig)
    biased = np.where((biased & U32(0x7FFFFFFF)) == 0, U32(0), biased)
    finite = ((x & U32(0x7F800000)) != U32(0x7F800000)) & ((b & U32(0x7F800000)) != U32(0x7F800000))
    s = np.where(finite, biased, U32(NEG_INF)).astype(U32)
    ids = _select(_order_key(s), topk)
    w = np.take_along_axis(s, ids, axis=-1)
    v = np.take_along_axis(sig if routine == "vllm_block" else b, ids, axis=-1)
    fin = w != U32(NEG_INF)
    u = v if routine == "vllm_block" else _rn(np.subtract, w, v)
    z = np.where(fin, u, U32(0)).astype(U32)
    total = _rn(np.add, _lane0_sum([z[..., k] for k in range(topk)], lambda a, c: _rn(np.add, a, c)), _c(_f32(1e-20), z[..., 0]))
    q = _rn(np.divide, _c(_f32(scale), total), total)
    out = np.where(fin, _rn(np.multiply, z, q[..., None]), U32(0))
    even = _rn(np.divide, np.array([ONE], U32), np.array([_f32(float(topk))], U32))[0]
    return np.where(fin.any(axis=-1, keepdims=True), out, even).astype(U32), ids


def _trtllm(logits, bias, topk, scale):
    x, b = np.asarray(logits, U32), np.broadcast_to(np.asarray(bias, U32), np.shape(logits))
    sig = _gpu_nan(A.fma_ftz(_tanh(_mul_ftz(x, _c(HALF, x))).astype(U32), _c(HALF, x), _c(HALF, x)))
    key = _add_ftz(sig, b)
    ids = _select(_twiddle_key(key), topk)
    s = np.take_along_axis(sig, ids, axis=-1)
    total = _add_ftz(_lane0_sum([s[..., k] for k in range(topk)], _add_ftz), _c(_f32(1e-20), s[..., 0]))
    r = A.mufu_rcp_core(total, mufu.table("rcp"))
    return A.f2fp_bf16(_mul_ftz(_mul_ftz(s, _c(_f32(scale), s)), r[..., None])), ids


def expert_router(logits: np.ndarray, bias: np.ndarray | None = None, *, experts: int, k: int, score: str, renormalize: bool,
                  scale: float | None, routine: str, values_per_thread: int | None) -> tuple[np.ndarray, np.ndarray]:
    """``ExpertRouter_v1`` on rows of words ([.., experts] bf16 logits, or f32 logits and [experts] f32 bias): ([.., k] weight
    words, f32 or under "trtllm" bf16; [.., k] ids)."""
    if np.shape(logits)[-1] != experts:
        raise ValueError(f"expert_router: rows of {np.shape(logits)[-1]} logits, experts = {experts}")
    if score == "softmax":
        w, ids = _softmax(np.asarray(logits, np.uint16), k, renormalize, values_per_thread)
    elif routine == "trtllm":
        w, ids = _trtllm(logits, bias, k, scale)
    else:
        w, ids = _sigmoid_bias(logits, bias, k, scale, routine)
    return w, ids.astype(np.int32)
