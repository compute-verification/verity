"""The gradients of `RmsNorm_v1{routine="aten"}`, torch's eager chain, through its autograd: the input's and the weight's.

    RmsNormBackward_v1{width, block}         (gradient, x, weight: width bf16, rstd: f32) -> width bf16
    RmsNormBackwardWeight_v1{rows, splits}   (gradient, normed: rows bf16) -> bf16, one column of the weight's gradient

`RmsNormBackward_v1` is one token's, each line one ATen kernel's (derivatives.yaml's formulas), rstd the forward's saved
``rsqrt`` and ``block`` the forward's lanes:

    g  = f32(bf16(f32(gradient) * f32(weight)))     mul's grad, then `_to_copy` back to f32
    gr = sum RN(g * f32(x))                         summed to rstd's shape: `Reduce.cuh`'s float4 order at block lanes
    gv = RN(RN(gr * -0.5) * RN(RN(rstd * rstd) * rstd))
    gp = RN(gv * f32(1.0 / width))                  mean's ``/ n``, the reciprocal in double
    dx = bf16(RN(RN(g * rstd) + RN(gp * RN(f32(x) * 2))))

`RmsNormBackwardWeight_v1` sums the products ``f32(bf16(gradient * normed))`` of one column over ``rows`` tokens by
`Reduce.cuh` along the slow dimension: a 32 x 4 block, four warps a column at ``splits`` CTAs, whose partials the last CTA
adds. Every NaN is 0x7FFF. `launch` binds the statics; the reference is `rmsnorm_backward_reference`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from operations.math.float import row_sum
from operations.norm.rmsnorm import ATEN_WIDTH, WARP, reduce_lanes

__all__ = ["RmsNormBackward", "RmsNormBackwardWeight", "column_splits", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
NAN, BF16_NAN = fp.F32_NAN_PTX, 0x7FFF
#: rows below which each warp sums its own columns, and a thread's rows from which a column takes more than one CTA
MIN_ROWS, ONE_BLOCK_ROWS = 64, 256


def _block(S) -> int:
    if not isinstance(S.width, int) or S.width < ATEN_WIDTH or S.width % 4:
        raise ValueError(f"RmsNormBackward: width {S.width} is whole float4s from {ATEN_WIDTH}")
    if not isinstance(S.block, int) or not 1 <= S.block <= WARP or S.block & (S.block - 1):
        raise ValueError(f"RmsNormBackward: block is its lanes, a power of two up to {WARP}, not {S.block}")
    return S.block


def _backward_signature(S):
    _block(S)
    row = Array(S.width, BF16)
    return (("gradient", row), ("x", row), ("weight", row), ("rstd", F32)), row


def _mul(C, a, b):
    return fp.f32_mul(C, a, b, nan_word=NAN)


def _constant(value: float) -> list:
    return fp.f32_const(int(np.float32(value).view(np.uint32)))


def _backward(C, gradient, x, weight, rstd, lanes: int):
    x32 = [fp.bf16_to_f32(v) for v in x]
    g = [fp.bf16_to_f32(fp.f32_to_bf16(C, _mul(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b)), BF16_NAN))
         for a, b in zip(gradient, weight, strict=True)]
    ga = [_mul(C, gi, rstd) for gi in g]
    gr = row_sum(C, [_mul(C, gi, xi) for gi, xi in zip(g, x32)], lanes)
    gv = _mul(C, _mul(C, gr, _constant(-0.5)), _mul(C, _mul(C, rstd, rstd), rstd))
    gp = _mul(C, gv, _constant(1.0 / len(x)))
    gb = [_mul(C, gp, _mul(C, xi, _constant(2.0))) for xi in x32]
    return [fp.f32_to_bf16(C, fp.f32_add(C, a, b, nan_word=NAN), BF16_NAN) for a, b in zip(ga, gb)]


RmsNormBackward = specialized(
    "RmsNormBackward", 1, ("width", "block"),
    lambda S: lambda C, *e: _backward(C, e[:S.width], e[S.width:2 * S.width], e[2 * S.width:3 * S.width],
                                                e[3 * S.width], _block(S)),
    _backward_signature,
    doc="g = f32(bf16(gradient * weight)); bf16(RN(g rstd) + RN(RN(RN(RN(gr -0.5) RN(RN(rstd rstd) rstd)) f32(1/width)) "
        "RN(2 f32(x)))), gr = sum RN(g f32(x)) in Reduce.cuh's float4 order at block lanes")


def _weight_signature(S):
    if not isinstance(S.splits, int) or S.splits < 1:
        raise ValueError(f"RmsNormBackwardWeight: splits is a count of CTAs, not {S.splits!r}")
    if not isinstance(S.rows, int) or S.rows < MIN_ROWS:
        raise ValueError(f"RmsNormBackwardWeight: {S.rows} rows: below {MIN_ROWS} each warp sums its own columns")
    col = Array(S.rows, BF16)
    return (("gradient", col), ("normed", col)), BF16


def column_sum(C, p, splits: int):
    """`Reduce.cuh`'s sum of one column's f32 words p at ``splits`` CTAs, ``+0`` its identity: thread y of CTA c (y < 4) reads rows
    y + 4c, then every 4 * splits, into accumulator i of four in turn, combined ((a0 + a1) + a2) + a3; `block_y_reduce` adds y2 to
    y0 and y3 to y1, then y1 to y0. With CTAs, the last block's thread y adds partials y, y + 4, .. to +0 and reduces again."""
    M, stride = len(p), 4 * splits
    zero = fp.f32_const(0)

    def add(a, b):
        return fp.f32_add(C, a, b, nan_word=NAN)

    def block_y(ys):
        return add(add(ys[0], ys[2]), add(ys[1], ys[3]))

    parts = []
    for c in range(splits):
        ys = []
        for y in range(4):
            idx, acc = y + 4 * c, [zero] * 4
            while idx + 3 * stride < M:
                acc = [add(a, p[idx + i * stride]) for i, a in enumerate(acc)]
                idx += 4 * stride
            for i in range(4):
                if idx >= M:
                    break
                acc[i] = add(acc[i], p[idx])
                idx += stride
            ys.append(add(add(add(acc[0], acc[1]), acc[2]), acc[3]))
        parts.append(block_y(ys))
    if splits == 1:
        return parts[0]
    ys = []
    for y in range(4):
        v = zero
        for j in range(y, splits, 4):
            v = add(v, parts[j])
        ys.append(v)
    return block_y(ys)



def _weight_build(S):
    def build(C, *e):
        p = [fp.bf16_to_f32(fp.f32_to_bf16(C, _mul(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b)), BF16_NAN))
             for a, b in zip(e[:S.rows], e[S.rows:], strict=True)]
        return fp.f32_to_bf16(C, column_sum(C, p, S.splits), BF16_NAN)
    return build


RmsNormBackwardWeight = specialized(
    "RmsNormBackwardWeight", 1, ("rows", "splits"), _weight_build, _weight_signature,
    doc="one column: bf16(sum f32(bf16(gradient * normed))) over rows tokens, Reduce.cuh's column order at splits CTAs")


def column_splits(rows: int, width: int, multiprocessors: int, threads: int) -> int:
    """CTAs a column of `Reduce.cuh`'s sum over ``rows`` of a (rows, width) bf16 tensor (vectorized along output, a 32 x 4
    block) on a device of ``multiprocessors`` with ``threads`` each; refuses a count the device's grid sets."""
    if width < ATEN_WIDTH or width % 4:
        raise ValueError(f"RmsNormBackwardWeight: width {width}: Reduce.cuh vectorizes along output from {ATEN_WIDTH} in fours")
    if rows < MIN_ROWS:
        raise ValueError(f"RmsNormBackwardWeight: {rows} rows: below {MIN_ROWS} each warp sums its own columns")
    per_thread = -(-rows // 4)
    if per_thread < ONE_BLOCK_ROWS:
        return 1
    by_grid = -(-(multiprocessors * (threads // 128)) // -(-(width // 4) // WARP))
    by_rows = -(-per_thread // 16)
    if by_grid < by_rows:
        raise ValueError(f"RmsNormBackwardWeight: {rows} rows of {width}: the CTA count is the device's grid ({by_grid})")
    return max(by_rows, -(-per_thread // ONE_BLOCK_ROWS))


def launch(*, rows: int, width: int, multiprocessors: int, threads: int) -> tuple[dict, dict]:
    """The statics of the two gradients of an "aten" RMS norm over ``rows`` tokens of ``width``, on a device of
    ``multiprocessors`` with ``threads`` each: (`RmsNormBackward_v1`'s, `RmsNormBackwardWeight_v1`'s)."""
    return ({"width": width, "block": reduce_lanes(width, rows)},
            {"rows": rows, "splits": column_splits(rows, width, multiprocessors, threads)})
