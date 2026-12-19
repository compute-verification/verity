"""Eager attention of one sequence, as transformers' eager attention computes it with torch on CUDA in bf16 at the scale
width^-0.5, saving what its backward reads.

    EagerAttention_v1{keys, heads, kv_heads, width}
        (q: keys x heads*width bf16, k, v: keys x kv_heads*width, n: keys u16 position)
        -> (o: keys x heads*width bf16, y: keys x heads x keys f32, p: keys x heads x keys bf16)

q and k arrive with the rotary embedding applied. Query head h reads KV head h // (heads / kv_heads). Per query row: the scores'
bmm over the heads (a batched `Matmul_v1`), `EagerAttentionSoftmaxRow_v1` on each head's row (row i sees n[i] keys): y the f32
softmax row, p its bf16 copy; then P's row against Vᵀ (`TransposeTile_v1` tiles). The row's softmax is `Softmax_v1`'s warp kernel
(`softmax.softmax_gates`). The backward is `eager_backward`; the reference is `eager_reference`.
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits, mux
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.ports import In, Ports
from verity.circuits.refs import Coll, concat, strided_view, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.transpose import TransposeTile
from operations.attention.flash import head_scale
from operations.linear.matmul import TRAINING_STEP, Matmul
from operations.softmax import softmax_gates

__all__ = ["EagerAttention", "EagerAttentionSoftmaxRow"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = Array(32, BIT)
U16 = Array(16, BIT)

#: the softmax kernels' row limits, and repeat_kv's most query heads a KV head
MAX_FORWARD, MAX_BACKWARD, MAX_REPEATS = 2048, 1024, 16
NEG_INF = 0xFF800000
#: ``torch.finfo(torch.bfloat16).min``, the mask's word for a key the query does not see
BF16_MIN = 0xFF7F
#: ``quiet_NaN()``, the softmax's output on a zero sum
QNAN = 0x7FC00000
#: a `TransposeTile_v1` tile's most rows and columns
TRANSPOSE_TILE = 128
#: the bmm's whose rows are width words against keys rows; the others' are keys words against width rows
OVER_WIDTH = ("qk", "dp")
NAN = fp.F32_NAN_PTX


def add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=NAN)


def mul(C, a, b):
    return fp.f32_mul(C, a, b, nan_word=NAN)


def bf16(C, x):
    return fp.f32_to_bf16(C, x, W.BF16_NAN_F2FP)


def softmax_row_gates(C, D, ss, n):
    """bf16(s D^-0.5), the bf16 mask add (+0 below n, finfo(bf16).min from n), the softmax in f32, and its bf16 copy."""
    sc = fp.f32_const(head_scale(D))
    xs = []
    for j, s in enumerate(ss):
        a = bf16(C, mul(C, fp.bf16_to_f32(s), sc))
        mask = mux(C, gt_u(C, n, const_bits(j, len(n))), const_bits(0, 16), const_bits(BF16_MIN, 16))
        xs.append(fp.bf16_to_f32(bf16(C, add(C, fp.bf16_to_f32(a), fp.bf16_to_f32(mask)))))
    y = softmax_gates(C, xs)
    return y + [bf16(C, v) for v in y]


def in_range(name: str, v, lo: int, hi: int, even: bool = False) -> str | None:
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi or (even and v % 2)):
        return f"{name} = {v!r} is outside {lo}..{hi}{' and even' if even else ''}"
    return None


def ranges(**limits):
    """A refusal over the statics ``limits`` names, each (least, most[, even])."""
    return lambda b: next((r for k, a in limits.items() if (r := in_range(k, b.get(k), *a))), None)


def checked(refuse, S, *names):
    if r := refuse({k: getattr(S, k) for k in names}):
        raise ValueError(r)


_ROW = ranges(keys=(1, MAX_FORWARD), width=(2, 1 << 16, True))
_POSITION = Ports(params={"n": In(kind="position")})


def _row_signature(S):
    checked(_ROW, S, "keys", "width")
    return (("s", Array(S.keys, BF16)), ("n", U16)), Tuple(Array(S.keys, F32), Array(S.keys, BF16))


EagerAttentionSoftmaxRow = EW.specialized(
    "EagerAttentionSoftmaxRow", 1, ("keys", "width"), lambda S: lambda C, *w: softmax_row_gates(C, S.width, w[:-1], w[-1]),
    _row_signature, doc="A row that sees n keys: " + softmax_row_gates.__doc__, refuse=_ROW, ports=_POSITION)


def transposes(B, x: Coll, R: int, C: int, bases, stride: int) -> list[Coll]:
    """The R x C matrices of bf16 words in x at word offsets ``bases``, each row ``stride`` words past the last, as their C x R
    transposes, by `TransposeTile_v1` tiles of at most TRANSPOSE_TILE square: one batch a tile shape."""
    L, T = BF16.leaves, TRANSPOSE_TILE
    rows = [(r, min(T, R - r)) for r in range(0, R, T)]
    cols = [(c, min(T, C - c)) for c in range(0, C, T)]
    out = {}
    for rn, cn in sorted({(rn, cn) for _, rn in rows for _, cn in cols}):
        at = [(m, r, c) for m in range(len(bases)) for r, n in rows for c, k in cols if (n, k) == (rn, cn)]
        tiles = Coll(Array(len(at), Array(rn, Array(cn, BF16))), concat(
            [strided_view(x, L * (bases[m] + r * stride + c), L * cn, L * stride, 1, L * rn * cn) for m, r, c in at]))
        y = B.batch(bind(TransposeTile, rows=rn, width=cn), tiles, axes=(0,))
        out.update({k: y[i] for i, k in enumerate(at)})
    return [Coll(Array(C, Array(R, BF16)), concat([out[(m, r, j - j % T)][j % T].refs for j in range(C) for r, _ in rows]))
            for m in range(len(bases))]


def bmm(op: str, heads: int, N: int, D: int) -> Any:
    """torch.bmm ``op``'s row over the heads at N tokens: a `Matmul_v1` batched over the heads, on the training k16 step."""
    depth, width = (D, N) if op in OVER_WIDTH else (N, D)
    return bind(Matmul, depth=depth, width=width, batch=heads, step=TRAINING_STEP, routine="tiled", output="bf16", bias=False)


def heads_of(x: Coll, N: int, NH: int, KVH: int, D: int) -> Coll:
    """Each query head's N rows of D words in x (N rows of KVH heads): head h reads KV head h // (NH / KVH)."""
    L, R = BF16.leaves, NH // KVH
    return Coll(Array(NH, Array(N, Array(D, BF16))),
                concat([strided_view(x, L * (h // R) * D, L * D, L * KVH * D, 1, L * N * D) for h in range(NH)]))


def stack(ms: list[Coll], picks) -> Coll:
    picks = list(picks)
    return Coll(Array(len(picks), ms[0].type), concat([ms[g].refs for g in picks]))


def refuse(b: dict, most: int) -> str | None:
    keys, heads, kv_heads, width = (b.get(n) for n in ("keys", "heads", "kv_heads", "width"))
    if r := in_range("keys", keys, 16, most) or in_range("heads", heads, 1, 1 << 10) or \
            in_range("kv_heads", kv_heads, 1, 1 << 10) or in_range("width", width, 16, 1 << 16):
        return r
    for name, n in (("keys", keys), ("width", width)):
        if n is not None and n % 16:
            return f"{name} = {n}: a multiple of 16, the bmm's k16 step"
    if heads is not None and kv_heads is not None and (heads % kv_heads or heads // kv_heads > MAX_REPEATS):
        return f"heads = {heads}: 1 to {MAX_REPEATS} times kv_heads = {kv_heads}"
    return None


STATICS = ("keys", "heads", "kv_heads", "width")


def _signature(S):
    if r := refuse({k: getattr(S, k) for k in STATICS}, MAX_FORWARD):
        raise ValueError(f"EagerAttention: {r}")
    N, NH, D = S.keys, S.heads, S.width
    q, kv = Array(N, Array(NH * D, BF16)), Array(N, Array(S.kv_heads * D, BF16))
    return ((("q", q), ("k", kv), ("v", kv), ("n", Array(N, U16))),
            Tuple(q, Array(N, Array(NH, Array(N, F32))), Array(N, Array(NH, Array(N, BF16)))))


def _eager(B, S, q, k, v, n):
    N, NH, KVH, D = S.keys, S.heads, S.kv_heads, S.width
    R = NH // KVH
    s = B.batch(bmm("qk", NH, N, D), q.reshape(Array(N, Array(NH, Array(D, BF16)))), heads_of(k, N, NH, KVH, D), axes=(0, None))
    ns = Coll(Array(N * NH, U16), concat([n[i].refs for i in range(N) for _ in range(NH)]))
    sm = B.batch(bind(EagerAttentionSoftmaxRow, keys=N, width=D), s.reshape(Array(N * NH, Array(N, BF16))), ns, axes=(0, 0))
    F, H = F32.leaves * N, BF16.leaves * N
    y = Coll(Array(N, Array(NH, Array(N, F32))), strided_view(sm, 0, F, F + H, 1, N * NH * F))
    p = Coll(Array(N, Array(NH, Array(N, BF16))), strided_view(sm, F, H, F + H, 1, N * NH * H))
    vt = transposes(B, v, N, D, [g * D for g in range(KVH)], KVH * D)
    o = B.batch(bmm("pv", NH, N, D), p, stack(vt, [h // R for h in range(NH)]), axes=(0, None))
    return tuple_of(o.reshape(Array(N, Array(NH * D, BF16))), y, p)


EagerAttention = CompositeDefinition(
    "EagerAttention", 1, STATICS, _signature, _eager,
    doc="Eager attention of one sequence's heads, forward: O and the softmax rows its backward reads",
    refuse=lambda b: refuse(b, MAX_FORWARD), ports=_POSITION)
