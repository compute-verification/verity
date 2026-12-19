"""The backward of `eager.EagerAttention`: one sequence's heads from dO.

    EagerAttentionBackward_v1{keys, heads, kv_heads, width}
        (do: keys x heads*width bf16, q, k, v as the forward's, y, p: the forward's softmax rows)
        -> (dq: keys x heads*width bf16, dk, dv: keys x kv_heads*width)

dP is dO's row against V's rows; `EagerAttentionBackwardSoftmaxRow_v1` gives each (row, head)'s score gradient dS; dV, dQ and dK
are the bmm's of Pᵀ's row against dOᵀ, dS's row against Kᵀ and dSᵀ's row against Qᵀ; `EagerAttentionBackwardHeadSum_v1` sums
the dK and dV of each KV head's query heads (none at heads = kv_heads). dq and dk are gradients of the rotary-embedded q and k.
`SoftmaxWarpBackward_v1` is torch's f32 warp softmax backward the row runs. The reference is `eager_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.attention.eager import (
    MAX_BACKWARD,
    MAX_REPEATS,
    STATICS,
    _NAN,
    add,
    bf16,
    bmm,
    checked,
    heads_of,
    lane_sums,
    lanes,
    mul,
    ranges,
    refuse,
    stack,
    transposes,
)
from operations.attention.flash import head_scale

__all__ = ["EagerAttentionBackward", "EagerAttentionBackwardHeadSum", "EagerAttentionBackwardSoftmaxRow", "SoftmaxWarpBackward"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)


def softmax_backward_gates(C, gs, ys):
    """`softmax_warp_backward` after ``tmp = g y``: the lane sums (padded with +0), then fma(-y, sum, tmp)."""
    tmp = [mul(C, g, y) for g, y in zip(gs, ys, strict=True)]
    total = lane_sums(C, lanes(tmp, 0))
    return [fp.f32_fma(C, fp.f32_neg(y), total, t, nan_word=_NAN) for y, t in zip(ys, tmp)]


def softmax_row_backward_gates(C, D, dps, ys):
    """The softmax backward of f32(dp) and the saved row, F2FP, then bf16(f32(.) D^-0.5): the score's gradient."""
    sc = fp.f32_const(head_scale(D))
    gi = softmax_backward_gates(C, [fp.bf16_to_f32(d) for d in dps], ys)
    return [bf16(C, mul(C, fp.bf16_to_f32(bf16(C, v)), sc)) for v in gi]


def head_sum_gates(C, R, D, gs):
    """Reduce.cuh's thread fold of each word's R inputs: four f32 accumulators from +0, input i into i mod 4, then ((a0 + a1)
    + a2) + a3, one F2FP."""
    out = []
    for i in range(D):
        acc = [fp.f32_const(0)] * 4
        for r in range(R):
            acc[r % 4] = add(C, acc[r % 4], fp.bf16_to_f32(gs[r * D + i]))
        total = acc[0]
        for a in acc[1:]:
            total = add(C, total, a)
        out.append(bf16(C, total))
    return out


_SOFTMAX = ranges(width=(1, MAX_BACKWARD))
_ROW = ranges(keys=(1, MAX_BACKWARD), width=(2, 1 << 16, True))
_HEAD_SUM = ranges(repeats=(2, MAX_REPEATS), width=(1, 1 << 20))


def _softmax_signature(S):
    checked(_SOFTMAX, S, "width")
    return (("g", Array(S.width, F32)), ("y", Array(S.width, F32))), Array(S.width, F32)


def _row_signature(S):
    checked(_ROW, S, "keys", "width")
    return (("dp", Array(S.keys, BF16)), ("y", Array(S.keys, F32))), Array(S.keys, BF16)


def _head_sum_signature(S):
    checked(_HEAD_SUM, S, "repeats", "width")
    return (("g", Array(S.repeats, Array(S.width, BF16))),), Array(S.width, BF16)


SoftmaxWarpBackward = EW.specialized(
    "SoftmaxWarpBackward", 1, ("width",), lambda S: lambda C, *w: softmax_backward_gates(C, w[:S.width], w[S.width:]),
    _softmax_signature, doc="torch's softmax_warp_backward on an f32 row: " + softmax_backward_gates.__doc__, refuse=_SOFTMAX)
EagerAttentionBackwardSoftmaxRow = EW.specialized(
    "EagerAttentionBackwardSoftmaxRow", 1, ("keys", "width"),
    lambda S: lambda C, *w: softmax_row_backward_gates(C, S.width, w[:S.keys], w[S.keys:]), _row_signature,
    doc=softmax_row_backward_gates.__doc__, refuse=_ROW)
EagerAttentionBackwardHeadSum = EW.specialized(
    "EagerAttentionBackwardHeadSum", 1, ("repeats", "width"), lambda S: lambda C, *w: head_sum_gates(C, S.repeats, S.width, w),
    _head_sum_signature, doc="The sum of the gradients of a KV head's repeats query heads: " + head_sum_gates.__doc__,
    refuse=_HEAD_SUM)


def _rows_of(ms: list[Coll]) -> Coll:
    """For each row index j, row j of each matrix of ms."""
    t = ms[0].type
    return Coll(Array(t.n, Array(len(ms), t.elem)), concat([m[j].refs for j in range(t.n) for m in ms]))


def _sum_heads(B, g: Coll, N: int, KVH: int, R: int, D: int) -> Coll:
    if R == 1:
        return g.reshape(Array(N, Array(KVH * D, BF16)))
    return B.batch(bind(EagerAttentionBackwardHeadSum, repeats=R, width=D),
                   g.reshape(Array(N * KVH, Array(R, Array(D, BF16)))), axes=(0,)).reshape(Array(N, Array(KVH * D, BF16)))


def _signature(S):
    if r := refuse({k: getattr(S, k) for k in STATICS}, MAX_BACKWARD):
        raise ValueError(f"EagerAttentionBackward: {r}")
    N, NH, D = S.keys, S.heads, S.width
    q, kv = Array(N, Array(NH * D, BF16)), Array(N, Array(S.kv_heads * D, BF16))
    y, p = Array(N, Array(NH, Array(N, F32))), Array(N, Array(NH, Array(N, BF16)))
    return (("do", q), ("q", q), ("k", kv), ("v", kv), ("y", y), ("p", p)), Tuple(q, kv, kv)


def _backward(B, S, do, q, k, v, y, p):
    N, NH, KVH, D = S.keys, S.heads, S.kv_heads, S.width
    R = NH // KVH
    dp = B.batch(bmm("dp", NH, N, D), do.reshape(Array(N, Array(NH, Array(D, BF16)))), heads_of(v, N, NH, KVH, D), axes=(0, None))
    ds = B.batch(bind(EagerAttentionBackwardSoftmaxRow, keys=N, width=D), dp.reshape(Array(N * NH, Array(N, BF16))),
                 y.reshape(Array(N * NH, Array(N, F32))), axes=(0, 0))
    by_head, qh, kvh = [h * N for h in range(NH)], [h * D for h in range(NH)], [g * D for g in range(KVH)]
    dv = B.batch(bmm("dv", NH, N, D), _rows_of(transposes(B, p, N, N, by_head, NH * N)),
                 stack(transposes(B, do, N, D, qh, NH * D), range(NH)), axes=(0, None))
    dq = B.batch(bmm("dq", NH, N, D), ds.reshape(Array(N, Array(NH, Array(N, BF16)))),
                 stack(transposes(B, k, N, D, kvh, KVH * D), [h // R for h in range(NH)]), axes=(0, None))
    dk = B.batch(bmm("dk", NH, N, D), _rows_of(transposes(B, ds, N, N, by_head, NH * N)),
                 stack(transposes(B, q, N, D, qh, NH * D), range(NH)), axes=(0, None))
    return tuple_of(dq.reshape(Array(N, Array(NH * D, BF16))), _sum_heads(B, dk, N, KVH, R, D), _sum_heads(B, dv, N, KVH, R, D))


EagerAttentionBackward = CompositeDefinition(
    "EagerAttentionBackward", 1, STATICS, _signature, _backward, doc="EagerAttention_v1's backward from dO: dQ, dK and dV",
    refuse=lambda b: refuse(b, MAX_BACKWARD))
