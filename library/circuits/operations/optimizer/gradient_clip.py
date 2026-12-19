"""Gradient-norm clipping, ``clip_grad_norm_(params, max_norm, foreach=True)`` on bf16 gradients, as torch's CUDA kernels
compute it: the norm over all parameters, the coefficient and the scaling. Every f32 NaN result is the GPU's
0x7FFFFFFF and every rounding to bf16 F2FP's (NaN 0x7FFF); nothing is flushed.

    GradientNormClip_v1{widths}  (gradients: one bf16 tensor per width, max_norm: f64) -> (bf16, the clipped tensors)

The gradients have the sizes ``widths``: each tensor's ``_foreach_norm`` (`GradientNormClipTensor_v1`),
``linalg.vector_norm`` of their stack (`GradientNormClipTotal_v1`), the coefficient (`GradientNormClipCoefficient_v1`) and ``_foreach_mul_`` by it (`Pointwise_v1`). A tensor's norm cuts it into
tiles of 65,536 elements, a CTA of 512 threads each (`GradientNormClipTile_v1`): tile element 2048j + c is lane c's j-th,
summed ``acc = fma(x, x, acc)`` from +0 (`GradientNormClipSquares_v1`); with ``vectorized`` (a multiple of 4 elements at an
aligned pointer) lane c is thread c / 4's accumulator c mod 4, else thread c mod 512's accumulator c / 512; each thread adds
its four (`GradientNormClipThread_v1`), then ``BlockReduceSum`` (each warp's halves tree, then warp 0's over the 16 warp sums
and 16 zeros). The tiles' partials are summed the same way (`GradientNormClipTensorSum_v1`), then sqrt.rn and bf16
(`SqrtF32ToBf16_v1`). The total is one CTA of ``reduce_kernel<512, 1>`` with four accumulators a thread
(`total_slots`), each thread's sum, the halves tree over ``block_width`` threads, sqrt.rn and bf16. Every partial is +0,
positive, +inf or 0x7FFFFFFF, so ``0 + v`` is v and a lane with no element is left out or is a +0 word.
The coefficient is ``clamp(max_norm / (t + 1e-6), max=1.0)``: a = bf16(f32(t) + f32(1e-6)), r = bf16(1 / f32(a)),
m = bf16(f32(r) * f32(max_norm)) (cvtsd2ss), 1.0 where m > 1, else m (a NaN kept).
The reference is `gradient_clip_reference`.
"""
from __future__ import annotations

from typing import Any, Callable

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, and_reduce, const_bits, mux, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.refs import Coll, array_of, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple, Type

from op_circuits.registry import host_f64 as H
from operations.math.float import WarpReduceF32
from operations.math.libdevice import SqrtF32ToBf16
from operations.pointwise import Pointwise

__all__ = ["GradientNormClip", "GradientNormClipCoefficient", "GradientNormClipSquares", "GradientNormClipTensor",
           "GradientNormClipTensorSum", "GradientNormClipThread", "GradientNormClipTile", "GradientNormClipTotal", "launch",
           "total_slots"]

BIT = BL.BIT
F64 = Array(64, BIT)
F32 = Array(32, BIT)
BF16 = Array(16, BIT)
NAN = fp.F32_NAN_PTX
BF16_NAN = W.BF16_NAN_F2FP
F32_ONE, BF16_ONE = 0x3F800000, 0x3F80
#: f32(1e-6), the clip's ``total_norm + 1e-6``
EPS_1E6 = 0x358637BD
TILE, THREADS, ACCUMULATORS, WARP = 65536, 512, 4, 32
LANES = THREADS * ACCUMULATORS
#: the most norms the total reduces in one CTA
TOTAL_MAX = 255 * THREADS
#: the most elements one accumulator of the total takes: 64 vectors' and a tail element
SQUARES_MAX = 65
WIDTH_MAX = 1 << 31
TILES_MAX = WIDTH_MAX // TILE


_WARP_SUM = bind(WarpReduceF32, operation="add")


def _refusal(k: str, v: Any, lo: int, hi: int) -> str | None:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        return f"{k} = {v!r} is outside {lo}..{hi}, the range of the kernel this is"
    return None


def _width(S: Any, k: str = "width", lo: int = 1, hi: int = WIDTH_MAX) -> int:
    v = getattr(S, k)
    if r := _refusal(k, v, lo, hi):
        raise ValueError(r)
    return v


def _vectorized(S: Any, k: str) -> bool:
    v, n = S.vectorized, getattr(S, k)
    if not isinstance(v, bool):
        raise ValueError(f"vectorized is a bool, not {v!r}")
    if v and n % ACCUMULATORS:
        raise ValueError(f"vectorized needs a multiple of 4, not {k} = {n}: such a tensor takes the strided path")
    return v


def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=NAN)


def _bf16(C, x):
    return fp.f32_to_bf16(C, x, BF16_NAN)


def sum_squares(C, xs):
    """``acc = fma(x, x, acc)`` from +0 over the f32 words xs in order, the first ``RN(x * x)``."""
    acc = fp.f32_mul(C, xs[0], xs[0], nan_word=NAN)
    for x in xs[1:]:
        acc = fp.f32_fma(C, x, x, acc, nan_word=NAN)
    return acc


def _fold(C, vals):
    acc = vals[0]
    for v in vals[1:]:
        acc = _add(C, acc, v)
    return acc


GradientNormClipSquares = specialized(
    "GradientNormClipSquares", 1, ("width",), lambda S: lambda C, *x: [sum_squares(C, [fp.bf16_to_f32(h) for h in x])],
    lambda S: ((("x", Array(_width(S, hi=SQUARES_MAX), BF16)),), F32),
    doc="acc = fma(x, x, acc) in f32 from +0 over width bf16 words in order, the first RN(x * x): a tile's lane or an "
        "accumulator of the total")
GradientNormClipThread = specialized(
    "GradientNormClipThread", 1, ("width",), lambda S: lambda C, *v: [_fold(C, list(v))],
    lambda S: ((("x", Array(_width(S, lo=2, hi=TILES_MAX // THREADS), F32)),), F32),
    doc="a thread's f32 sum of its width accumulators or tile partials in order, v0 + v1 + ...")


def _zeros(B, t: Type) -> Coll:
    z = B.call(BL.constant(0))
    return Coll(t, concat([z.refs] * t.leaves))


def _pad(B, v: Coll, n: int) -> Coll:
    """The f32 words of v and +0 words after them, n in all."""
    k = len(v)
    return v if k == n else Coll(Array(n, F32), concat([v.refs, _zeros(B, Array(n - k, F32)).refs]))


def _strided(B, x: Coll, n: int, width: int, fn: Callable[[int], Any]) -> Coll:
    """Member c < min(n, width) of the n elements of x: fn(J) on its J elements c, c + width, c + 2 width, ... in order, one
    batch over the members of each J; fn(J) None takes the element itself."""
    q, r = divmod(n, width)
    t = x.type.elem
    parts = []
    for J, lo, hi in ((q + 1, 0, r), (q, r, width)):
        if J == 0 or hi == lo:
            continue
        g = Coll(Array(J, Array(hi - lo, t)), concat([x[width * j + lo:width * j + hi].refs for j in range(J)]))
        f = fn(J)
        parts.append(g[0] if f is None else B.batch(f, g, axes=(1,)))
    return Coll(Array(min(n, width), F32), concat([p.refs for p in parts]))


def _thread(K: int) -> Any:
    return None if K == 1 else bind(GradientNormClipThread, width=K)


def _block_reduce_sum(B, v: Coll) -> Coll:
    """``BlockReduceSum`` at thread 0 over the first len(v) of 512 threads, the rest +0."""
    T = len(v)
    full, part = divmod(T, WARP)
    sums = []
    if full:
        sums.append(B.batch(_WARP_SUM, v[:WARP * full].reshape(Array(full, Array(WARP, F32))), axes=(0,)))
    if part:
        sums.append(B.call(_WARP_SUM, _pad(B, v[WARP * full:], WARP)).reshape(Array(1, F32)))
    return B.call(_WARP_SUM, _pad(B, Coll(Array(full + bool(part), F32), concat([s.refs for s in sums])), WARP))


def _tile(B, S, x):
    """The tile's f32 partial: each lane's squares, each thread's sum of its four lanes, ``BlockReduceSum``."""
    lanes = _strided(B, x, S.width, LANES, lambda J: bind(GradientNormClipSquares, width=J))
    P = len(lanes)
    if S.vectorized:
        threads = B.batch(bind(GradientNormClipThread, width=ACCUMULATORS),
                          lanes.reshape(Array(P // ACCUMULATORS, Array(ACCUMULATORS, F32))), axes=(0,))
    else:
        threads = _strided(B, lanes, P, THREADS, _thread)
    return _block_reduce_sum(B, threads)


def _tile_signature(S: Any):
    _vectorized(S, "width")
    return (("x", Array(_width(S, hi=TILE), BF16)),), F32


GradientNormClipTile = CompositeDefinition("GradientNormClipTile", 1, ("width", "vectorized"), _tile_signature, _tile,
                                           doc=_tile.__doc__, conformance="exact-model-tested")


def _tensor_sum(B, S, x):
    """The tensor's norm from its tiles' partials: thread t's o[t] + o[t + 512] + ..., ``BlockReduceSum``, the root."""
    return B.call(SqrtF32ToBf16, _block_reduce_sum(B, _strided(B, x, S.tiles, THREADS, _thread)))


GradientNormClipTensorSum = CompositeDefinition(
    "GradientNormClipTensorSum", 1, ("tiles",),
    lambda S: ((("x", Array(_width(S, "tiles", hi=TILES_MAX), F32)),), BF16), _tensor_sum, doc=_tensor_sum.__doc__,
    conformance="exact-model-tested")


def _tensor(B, S, x):
    """One tensor's bf16 L2 norm: each tile of 65536 (vectorized when width is a multiple of 4), then the tiles' sum."""
    N = S.width
    vectorized = N % ACCUMULATORS == 0
    F, rest = divmod(N, TILE)
    parts = []
    if F:
        parts.append(B.batch(bind(GradientNormClipTile, width=TILE, vectorized=vectorized),
                             x[:F * TILE].reshape(Array(F, Array(TILE, BF16))), axes=(0,)))
    if rest:
        parts.append(B.call(bind(GradientNormClipTile, width=rest, vectorized=vectorized), x[F * TILE:]).reshape(Array(1, F32)))
    n = F + bool(rest)
    return B.call(bind(GradientNormClipTensorSum, tiles=n), Coll(Array(n, F32), concat([p.refs for p in parts])))


GradientNormClipTensor = CompositeDefinition(
    "GradientNormClipTensor", 1, ("width",), lambda S: ((("x", Array(_width(S), BF16)),), BF16), _tensor,
    doc=_tensor.__doc__, conformance="exact-model-tested")


def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def total_slots(L: int) -> list[list[list[int]]]:
    """The elements of each of the total's threads' four accumulators, in the order each adds them: 4-vector reads at
    L >= 128 (block_width the last power of two of L / 4, at most 512; then the tail element L - L mod 4 + x into thread x's
    accumulator 0), below it thread x's elements x + block_width m into accumulator m mod 4."""
    vec = L >= 128
    bw = min(_last_pow2(L // ACCUMULATORS if vec else L), THREADS)
    slots: list[list[list[int]]] = [[[] for _ in range(ACCUMULATORS)] for _ in range(bw)]
    if vec:
        for v in range(L // ACCUMULATORS):
            for i in range(ACCUMULATORS):
                slots[v % bw][i].append(ACCUMULATORS * v + i)
        for x, e in enumerate(range(L - L % ACCUMULATORS, L)):
            slots[x][0].append(e)
    else:
        for e in range(L):
            slots[e % bw][e // bw % ACCUMULATORS].append(e)
    return slots


def _halves(B, v: Coll) -> Coll:
    """The halves tree over len(v) values, a power of two (``block_x_reduce``); past 32, the trees of the strided groups
    v[i + 32k] first."""
    n = len(v)
    if n == 1:
        return v[0]
    if n <= WARP:
        return B.call(_WARP_SUM, _pad(B, v, WARP))
    m = n // WARP
    g = v.reshape(Array(m, Array(WARP, F32)))
    groups = Coll(Array(WARP, Array(WARP, F32)), concat([_pad(B, g.take(1, i), WARP).refs for i in range(WARP)]))
    return B.call(_WARP_SUM, B.batch(_WARP_SUM, groups, axes=(0,)))


def _total(B, S, h):
    """``linalg.vector_norm(h, 2)`` of width bf16 norms in one CTA: each accumulator's squares (`total_slots`), each thread's
    sum of its four, the halves tree over the threads, the root."""
    slots = total_slots(S.width)
    by_len: dict[int, list[tuple[int, int]]] = {}
    for t, accs in enumerate(slots):
        for i, acc in enumerate(accs):
            by_len.setdefault(len(acc), []).append((t, i))
    acc_of: dict[tuple[int, int], Coll] = {}
    zero = _zeros(B, F32)
    for J, members in by_len.items():
        if J == 0:
            acc_of.update({m: zero for m in members})
            continue
        g = Coll(Array(len(members), Array(J, BF16)),
                 concat([h[e:e + 1].refs for t, i in members for e in slots[t][i]]))
        out = B.batch(bind(GradientNormClipSquares, width=J), g, axes=(0,))
        acc_of.update({m: out[k] for k, m in enumerate(members)})
    accs = Coll(Array(len(slots), Array(ACCUMULATORS, F32)),
                concat([acc_of[(t, i)].refs for t in range(len(slots)) for i in range(ACCUMULATORS)]))
    return B.call(SqrtF32ToBf16, _halves(B, B.batch(bind(GradientNormClipThread, width=ACCUMULATORS), accs,
                                                           axes=(0,))))


GradientNormClipTotal = CompositeDefinition(
    "GradientNormClipTotal", 1, ("width",), lambda S: ((("x", Array(_width(S, hi=TOTAL_MAX), BF16)),), BF16), _total,
    doc=_total.__doc__, conformance="exact-model-tested")


def clip_coefficient(C, t, max_norm):
    """``clamp(max_norm / (t + 1e-6), max=1.0)`` on the bf16 word t and the f64 word max_norm."""
    a = _bf16(C, fp.f32_add(C, fp.bf16_to_f32(t), fp.f32_const(EPS_1E6), nan_word=NAN))
    r = _bf16(C, fp.f32_div(C, fp.f32_const(F32_ONE), fp.bf16_to_f32(a), nan_word=NAN))
    k, _ = H.f64_to_f32(C, max_norm)
    m = _bf16(C, fp.f32_mul(C, fp.bf16_to_f32(r), k, nan_word=NAN))
    _, one_or_less = sub(C, list(m[:15]), const_bits(BF16_ONE + 1, 15), 15)
    _, not_nan = sub(C, list(m[:15]), const_bits(0x7F81, 15), 15)
    big = and_reduce(C, [NOT(m[15]), NOT(one_or_less), not_nan])
    return mux(C, big, const_bits(BF16_ONE, 16), list(m))


GradientNormClipCoefficient = definition(
    "GradientNormClipCoefficient", 1, clip_coefficient, (("total", BF16), ("max_norm", F64)), BF16,
    doc="a = bf16(f32(total) + f32(1e-6)), r = bf16(1 / f32(a)), m = bf16(f32(r) * f32(max_norm)) (cvtsd2ss), then "
        "clamp(max=1.0): 1.0 where m > 1, else m (a NaN kept)")


def _widths(S: Any) -> Tuple:
    v = S.widths
    if not isinstance(v, tuple) or not 1 <= len(v) <= TOTAL_MAX:
        raise ValueError(f"widths is a tuple of 1 to {TOTAL_MAX} tensor sizes, not {v!r}")
    for n in v:
        if r := _refusal("a width", n, 1, WIDTH_MAX):
            raise ValueError(r)
    return Tuple(*[Array(n, BF16) for n in v])


def _clip(B, S, g, max_norm):
    """Each tensor's norm, their total, the coefficient, each gradient times it -> (the total, the clipped gradients)."""
    norms = [B.call(bind(GradientNormClipTensor, width=n), g[i]) for i, n in enumerate(S.widths)]
    total = B.call(bind(GradientNormClipTotal, width=len(S.widths)), array_of(norms))
    coefficient = B.call(GradientNormClipCoefficient, total, max_norm)
    scale = [bind(Pointwise, width=n, operation="multiply", format="bf16", operand="bf16_scalar", output="bf16")
             for n in S.widths]
    return tuple_of(total, tuple_of(*[B.call(scale[i], g[i], coefficient) for i in range(len(S.widths))]))


GradientNormClip = CompositeDefinition(
    "GradientNormClip", 1, ("widths",), lambda S: ((("gradients", _widths(S)), ("max_norm", F64)), Tuple(BF16, _widths(S))),
    _clip, doc=_clip.__doc__, conformance="exact-model-tested")



def launch(widths: tuple[int, ...], *, dtype: str, device: str = "cuda", foreach: bool | None = True,
           norm_type: float = 2.0, error_if_nonfinite: bool = False) -> list[tuple[Any, dict]]:
    """The Definition and statics of one traced ``clip_grad_norm_``: ``widths`` the numel of each gradient in the parameters'
    order, ``dtype`` their dtype, the rest the call's arguments. A call this Definition is not refuses (``ValueError``)
    naming what differs."""
    if device != "cuda" or not foreach:
        raise ValueError(f"clip_grad_norm_ on {device!r}, foreach={foreach}: these are torch's CUDA foreach kernels")
    if norm_type != 2.0 or error_if_nonfinite:
        raise ValueError(f"clip_grad_norm_ with norm_type {norm_type}, error_if_nonfinite {error_if_nonfinite}: the clip is "
                         "the L2 norm's, never raising")
    if dtype != "bfloat16":
        raise ValueError(f"clip_grad_norm_ of {dtype} gradients: the clip is bf16's")
    return [(GradientNormClip, dict(widths=tuple(widths)))]
