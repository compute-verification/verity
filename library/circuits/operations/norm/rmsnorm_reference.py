"""`rmsnorm.RmsNorm`'s reference on words: each row's sum of squares in its kernel's order, its scale and its output words."""
from __future__ import annotations

import numpy as np

from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as MW

from operations.norm.rmsnorm import ROUTINES, TRITON_COLUMNS, TRITON_THREADS, VECTOR, WARP, _layout

ONE = 0x3F800000


def _f(b: int) -> int:
    return W.bf16_to_f32_bits(int(b))


def _add(a, b):
    return W.F32Add.evaluate(a, b)


def _mul(a, b):
    return W.F32Mul.evaluate(a, b)


def _fma(a, b, c):
    return W.F32Fma.evaluate(a, b, c)


def _add0(a, b):
    return b if a is None else a if b is None else _add(a, b)


def _chain(vals: list[int]) -> int:
    acc = _mul(vals[0], vals[0])
    for v in vals[1:]:
        acc = _fma(v, v, acc)
    return acc


def _pairs(vals: list[int]) -> int:
    acc = None
    for v0 in range(0, len(vals), VECTOR):
        sq = [_mul(v, v) for v in vals[v0:v0 + VECTOR]]
        part = None
        for j in range(0, VECTOR, 2):
            part = _add0(part, _add(sq[j], sq[j + 1]))
        acc = _add0(acc, part)
    return acc


def _warp_down(p: list[int]) -> int:
    lanes = dict(enumerate(p))
    for off in (1, 2, 4, 8, 16):
        lanes = {i: (_add(v, lanes[i + off]) if i + off in lanes else v) for i, v in lanes.items() if i % (2 * off) == 0}
    return lanes[0]


def _warp_xor(p: list[int]) -> int | None:
    lanes = [p[i] if i < len(p) else None for i in range(WARP)]
    for m in (16, 8, 4, 2, 1):
        lanes = [_add0(lanes[i], lanes[i ^ m]) for i in range(WARP)]
    return lanes[0]


def _halving(vals: list[int]) -> int:
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [_add(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


def _row(routine_name: str, block: int, warps, added: bool, x: list[int], w: list[int], eps: int) -> list[int]:
    routine, unit, _ = ROUTINES[routine_name]
    N = len(x)
    xf = [_f(v) for v in x]
    if routine == "block":
        lanes = []
        for regs in _layout(block, WARP * warps):
            v = [xf[i] if i < N else 0 for i in regs]
            lanes.append(_chain_triton(v))
        total = _halving([_halving(lanes[g:g + WARP]) for g in range(0, len(lanes), WARP)])
        n = W.bits_of(float(N))
        r = MW.RsqrtApprox.evaluate(_fma(MW.DivFullScaleA.evaluate(total, n), MW.DivFullRcp.evaluate(n), eps))
        return [W.f32_to_bf16_rn_bits(_mul(_mul(r, a), _f(b)), W.BF16_NAN_F2FP) for a, b in zip(xf, w)]
    if routine == "triton":
        partials = [_chain_triton(xf[c:c + TRITON_COLUMNS]) for c in range(0, N, TRITON_COLUMNS)]
        warps = [_warp_xor(partials[i:i + WARP]) for i in range(0, len(partials), WARP)]
        per = TRITON_THREADS // WARP
        total = None
        for c0 in range(0, len(warps), per):
            g = [warps[c0 + i] if c0 + i < len(warps) else None for i in range(per)]
            total = _add0(total, _add0(_add0(g[0], g[2]), _add0(g[1], g[3])))
        rms = MW.MufuSqrtFtz.evaluate(_fma(MW.DivFullRcp.evaluate(W.bits_of(float(N))), total, eps))
        inv = _mul(MW.DivFullScaleA.evaluate(ONE, rms), MW.DivFullRcp.evaluate(rms))
        return [W.f32_to_bf16_rn_bits(_mul(_mul(inv, a), _f(b)), W.BF16_NAN_F2FP) for a, b in zip(xf, w)]
    items = N // unit
    T = min(items, block)
    sum_ = _pairs if unit == VECTOR and added else _chain
    partials = [sum_([xf[unit * i + j] for i in range(t, items, T) for j in range(unit)]) for t in range(T)]
    total = None
    for i in range(0, T, WARP):
        total = _add0(total, _warp_down(partials[i:i + WARP]))
    s = MW.RsqrtApprox.evaluate(_add(W.F32Div.evaluate(total, W.bits_of(float(N))), eps))
    return [W.f32_to_bf16_rn_bits(_mul(_mul(a, s), _f(b)), W.BF16_NAN_F2FP) for a, b in zip(xf, w)]


def _chain_triton(v: list[int]) -> int:
    acc = _fma(v[0], v[0], _mul(v[1], v[1]))
    for e in v[2:]:
        acc = _fma(e, e, acc)
    return acc


def row_sum(p: np.ndarray, lanes: int) -> np.ndarray:
    """`Reduce.cuh`'s float4 sum of each row of p (rows, width) of f32 words at ``lanes`` threads, NaN 0x7FFFFFFF."""
    from op_circuits.numerics import torch_kernels as TK

    R, H = p.shape
    sums = []
    for lane in range(lanes):
        acc = [np.zeros(R, np.uint32) for _ in range(4)]
        for v in range(lane, H // 4, lanes):
            acc = [TK.add(a, p[:, 4 * v + i]) for i, a in enumerate(acc)]
        sums.append(TK.add(TK.add(TK.add(acc[0], acc[1]), acc[2]), acc[3]))
    off = lanes // 2
    while off:
        sums = [TK.add(sums[i], sums[i + off]) for i in range(off)]
        off //= 2
    return sums[0]


def _aten(block: int, x: np.ndarray, w: np.ndarray, eps: int):
    from op_circuits.numerics import torch_kernels as TK

    x32 = TK.f32(x)
    s = row_sum(TK.mul(x32, x32), block)
    v = TK.add(TK.mul(s, (np.float32(1) / np.float32(x.shape[1])).view(np.uint32)), np.uint32(eps))
    rstd = MW.rsqrt_approx_words(v, MW.table("rsq")).astype(np.uint32)
    normed = TK.bf16(TK.mul(x32, rstd[:, None]))
    return TK.bf16_mul(np.asarray(w)[None, :], normed).astype(np.uint16), normed.astype(np.uint16), rstd


def rms_norm(routine: str, block: int, x: np.ndarray, w: np.ndarray, eps: int, residual: np.ndarray | None = None,
             warps: int | None = None):
    """``RmsNorm_v1{width, routine, block, warps, residual}`` on rows of bf16 words ``x`` (shape (..., width)), the weights ``w``, the f32
    word ``eps``: y, or (y, residual') with ``residual``; under "aten", rows (rows, width) and (y, normed, rstd)."""
    if routine == "aten":
        return _aten(block, np.asarray(x, np.uint16), np.asarray(w, np.uint16), eps)
    x = np.asarray(x, np.uint16)
    rows = x.reshape(-1, x.shape[-1])
    if residual is not None:
        res = np.asarray(residual, np.uint16).reshape(rows.shape)
        rows = np.array([[W.Bf16AddF2fp.evaluate(int(a), int(b)) for a, b in zip(r, q)] for r, q in zip(rows, res)], np.uint16)
    y = np.array([_row(routine, block, warps, residual is not None, [int(v) for v in r], [int(v) for v in w], int(eps)) for r in rows], np.uint16)
    y = y.reshape(x.shape)
    return y if residual is None else (y, rows.reshape(x.shape))
