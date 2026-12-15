"""vLLM's random sampling on CUDA as torch 2.13 runs it, as Boolean Definitions: ``logits.softmax(dim=-1, dtype=torch.float32)``
on f32 rows, each Definition the gates of the torch CUDA kernel, every NaN of an f32 operation the GPU's 0x7FFFFFFF, nothing
flushed. Torch's source was read at v2.15.0 (SoftMax.cu, PersistentSoftmax.cuh, block_reduce.cuh).

    SoftmaxF32MaxStep_v1               (m: F32, x: F32) -> Tuple<F32, F32>
    SoftmaxF32SumStep_v1               (s: F32, x: F32, mx: F32) -> Tuple<F32, F32>
    SoftmaxF32LaneMax_v1{KL,T}         (x: Array<KL, Array<4, F32>>, tail: Array<T, F32>) -> F32        (no tail at T = 0)
    SoftmaxF32LaneSum_v1{KL,T}         (x: Array<KL, Array<4, F32>>, tail: Array<T, F32>, mx: F32) -> F32
    SoftmaxF32Out_v1                   (x: F32, mx: F32, s: F32) -> F32
    SoftmaxF32Row_v1{V}                (x: Array<V, F32>) -> Array<V, F32>
    SoftmaxF32Rows_v1{R,V}             (x: Array<R, Array<V, F32>>) -> Array<R, Array<V, F32>>

**Which kernel.** ``softmax(x, -1, dtype=float32)`` on an f32 tensor is ``_softmax(x, -1, half_to_float=False)``, and
`host_softmax` picks the kernel from the row length V alone: past 2048 the persistent ``softmax_warp_forward`` is out, on CUDA
``use_fast_softmax`` is false, the block is ``SoftMaxForward_getBlockSize(V)`` = 1024 threads, the register kernel
``cunn_SoftMaxForwardReg`` needs fewer than 10 elements a thread (ceil(V / 1024) < 10), and the shared-memory kernel
``cunn_SoftMaxForwardSmem`` runs when the row and the reduction's 128 bytes fit in 48 KiB, ``128 + 4 V < 49152``, the row is
16-byte aligned and V % 4 == 0. What is left is ``cunn_SoftMaxForward<ILP = 4, float, float, float, SoftMaxForwardEpilogue>``,
one block a row, which these Definitions are, at V >= 12,256 with V % 4 == 0 (`V_MIN`): every row of a contiguous [R, V]
tensor is then 16-byte aligned, so ``ilpReduce``'s shift is 0. A misaligned row (a view starting off a 16-byte boundary) visits
its elements in another order, which no Definition here has. Only V = 154,880 was compared with a GPU's words; the other V
are read from the source.

**The order.** With last = V mod 4096 and KL = V div 4096, thread t folds the 4-vectors t, t + 1024, ..., t + 1024 (KL - 1),
the elements 4v .. 4v + 3 of each in order, then the tail elements V - last + t + 1024 m (m = 0, 1, ...) below V: thread t
has ceil(last / 1024) of them when t < last mod 1024 and one fewer otherwise, all ``last / 1024`` when 1024 divides last.
At V = 154,880 that is 37 vectors, then 4 tail elements for t < 256 and 3 for the rest.
- The max: each thread folds ``fmaxf`` (`F32Fmaxf_v1`: +0 over -0, a NaN operand yields the other) from -FLT_MAX in that
  order (`SoftmaxF32LaneMax`, a scan of `SoftmaxF32MaxStep`). ``BlockReduce`` is ``WarpReduce`` (``__shfl_down`` at
  16 .. 1, lane 0's ``s_l = op(s_l, s_{l+h})``) in each warp, then warp 0's ``WarpReduce`` over the 32 warps' values:
  `torch_loss.WarpReduceMax_v1` (``a < b ? b : a``) on each warp's 32 lanes, then once more. A thread's max is never a
  NaN, so neither is the row's; a row of -inf has max -FLT_MAX.
- The sum: each thread folds ``sum + expf(x - max)`` from +0 in the same order (`SoftmaxF32LaneSum`, a scan of
  `SoftmaxF32SumStep`), and `torch_loss.WarpReduceSum_v1` reduces it the same way. ``std::exp(float)`` is libdevice's
  accurate ``__nv_expf`` (`NvExpf_v2`'s gates), not ``__expf``; ``x - max`` is one FADD.
- The output: ``expf(x - max) / sum`` (`SoftmaxF32Out`), the epilogue recomputing the exponential, ``div.rn.f32``. A row of
  -inf has sum 0 and gives NaN, as does a row holding a NaN or +inf.

`SoftmaxF32Row{V}` is a row: the lanes' maxes in their two groups of threads (one when 1024 divides last), the trees, the
lanes' sums, the trees, then V outputs. `SoftmaxF32Rows{R,V}` batches it over R rows.
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.refs import Coll, Explicit, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from . import boolean_moe as BMOE
from .torch_attention import nv_expf
from .torch_loss import WarpReduceMax, WarpReduceSum

__all__ = ["SoftmaxF32LaneMax", "SoftmaxF32LaneSum", "SoftmaxF32MaxStep", "SoftmaxF32Out", "SoftmaxF32Row", "SoftmaxF32Rows",
           "SoftmaxF32SumStep", "softmax_groups"]

BIT = BL.BIT
F32 = Array(32, BIT)
_NAN = fp.F32_NAN_PTX
#: ``std::numeric_limits<float>::lowest()``, the max's start
LOWEST = 0xFF7FFFFF
LANES, ILP, THREADS = 32, 4, 1024
#: the elements one load of the block covers
SPAN = ILP * THREADS
#: the least row the block kernel runs at: ``128 + 4 V >= 49152`` keeps the shared-memory kernel out
V_MIN = 12256
_L = F32.leaves
_SOURCE = "read from torch v2.15.0's SoftMax.cu (host_softmax, cunn_SoftMaxForward<4>) and block_reduce.cuh"
_CONF = (f"model-untested: {_SOURCE}; its tests hold it word for word to torch_sampler_twins.softmax_rows on rows with NaN, "
         "±inf, ±0 and all -inf, and comparing that twin's words with torch.softmax's on a GPU at each V is the check that "
         "would establish the model")


def _inside(name: str) -> str:
    return f"model-untested: inside {name}; {_SOURCE}"


def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=_NAN)


def _max_step(C, m, x):
    m = BMOE._fmaxf(C, m, x)
    return [m, m]


def _sum_step(C, s, x, mx):
    s = _add(C, s, nv_expf(C, _add(C, x, fp.f32_neg(mx))))
    return [s, s]


def _out(C, x, mx, s):
    return fp.f32_div(C, nv_expf(C, _add(C, x, fp.f32_neg(mx))), s, nan_word=_NAN)


def _word(B, value: int) -> Coll:
    """The f32 word ``value`` as constant bits."""
    bits = [(value >> j) & 1 for j in range(32)]
    bit = {b: B.call(BL.constant(b)).refs[0] for b in set(bits)}
    return Coll(F32, Explicit(tuple(bit[b] for b in bits)))


def softmax_groups(V: int) -> list[tuple[int, int, int]]:
    """The threads of a row of V by their tail: (first thread, threads, tail elements each), one group when 1024 divides
    V mod 4096."""
    last = V % SPAN
    tail, r = -(-last // THREADS), last % THREADS
    return [(0, THREADS, tail)] if r == 0 else [(0, r, tail), (r, THREADS - r, tail - 1)]


def _refusal(k: str, v: Any, lo: int, hi: int, step: int = 1) -> str | None:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi or v % step:
        return (f"{k} = {v!r} is outside {lo}..{hi}{f' in steps of {step}' if step > 1 else ''}, "
                "the range of the kernel this is")
    return None


_RANGES = {"KL": (1, 1 << 20, 1), "T": (0, ILP, 1), "V": (V_MIN, 1 << 30, ILP), "R": (1, 1 << 20, 1)}


def _refuse(*keys):
    def refuse(b: dict) -> str | None:
        return next((r for k in keys if b.get(k) is not None and (r := _refusal(k, b[k], *_RANGES[k]))), None)
    return refuse


def _statics(S: Any, *keys) -> Any:
    for k in keys:
        if r := _refusal(k, getattr(S, k), *_RANGES[k]):
            raise ValueError(r)
    return S


def _lane_params(S) -> tuple:
    S = _statics(S, "KL", "T")
    return (("x", Array(S.KL, Array(ILP, F32))),) + ((("tail", Array(S.T, F32)),) if S.T else ())


def _lane_elements(S, w) -> Coll:
    return Coll(Array(S.KL * ILP + S.T, F32), concat([c.refs for c in w]))


SoftmaxF32MaxStep = definition(
    "SoftmaxF32MaxStep", 1, _max_step, (("m", F32), ("x", F32)), Tuple(F32, F32),
    doc="one element of a thread's max in cunn_SoftMaxForward<4>: fmaxf(m, x), twice (the carry and the scan's output)",
    conformance=_inside("SoftmaxF32LaneMax_v1"))
SoftmaxF32SumStep = definition(
    "SoftmaxF32SumStep", 1, _sum_step, (("s", F32), ("x", F32), ("mx", F32)), Tuple(F32, F32),
    doc="one element of a thread's sum in cunn_SoftMaxForward<4>: s + expf(x - mx) (FADD, NvExpf_v2's gates, FADD), twice",
    conformance=_inside("SoftmaxF32LaneSum_v1"))
SoftmaxF32Out = definition(
    "SoftmaxF32Out", 1, _out, (("x", F32), ("mx", F32), ("s", F32)), F32,
    doc="SoftMaxForwardEpilogue on one f32 element: expf(x - mx) / s (FADD, NvExpf_v2's gates, div.rn.f32)",
    conformance=_inside("SoftmaxF32Row_v1"))


def _lane_max(B, S, *w):
    return B.scan(SoftmaxF32MaxStep, _word(B, LOWEST), xs=(_lane_elements(S, w),))[0]


def _lane_sum(B, S, *w):
    return B.scan(SoftmaxF32SumStep, _word(B, 0), xs=(_lane_elements(S, w[:-1]),), shared=(w[-1],))[0]


SoftmaxF32LaneMax = CompositeDefinition(
    "SoftmaxF32LaneMax", 1, ("KL", "T"), lambda S: (_lane_params(S), F32), _lane_max,
    doc="one thread's max in cunn_SoftMaxForward<4>: fmaxf from -FLT_MAX over its KL 4-vectors, then its T tail elements, in "
        "order (a scan of SoftmaxF32MaxStep_v1)",
    conformance=_inside("SoftmaxF32Row_v1"), refuse=_refuse("KL", "T"))
SoftmaxF32LaneSum = CompositeDefinition(
    "SoftmaxF32LaneSum", 1, ("KL", "T"), lambda S: (_lane_params(S) + (("mx", F32),), F32), _lane_sum,
    doc="one thread's sum in cunn_SoftMaxForward<4>: sum + expf(x - mx) from +0 over its KL 4-vectors, then its T tail "
        "elements, in order (a scan of SoftmaxF32SumStep_v1)",
    conformance=_inside("SoftmaxF32Row_v1"), refuse=_refuse("KL", "T"))


def _lane_views(V: int, x: Coll, t0: int, n: int, tail: int) -> list[Coll]:
    """Threads t0 .. t0 + n - 1's elements of the row x, thread on axis 1: their 4-vectors (columns 4096k + 4(t0 + t) + j)
    and, when they have one, their tail (columns V - last + 1024m + t0 + t)."""
    KL = V // SPAN
    vec = Coll(Array(KL, Array(n, Array(ILP, F32))), strided_view(x, _L * ILP * t0, _L * ILP * n, _L * SPAN, 1, _L * ILP * n * KL))
    if not tail:
        return [vec]
    base = KL * SPAN + t0
    return [vec, Coll(Array(tail, Array(n, F32)), strided_view(x, _L * base, _L * n, _L * THREADS, 1, _L * n * tail))]


def _block(B, tree, lanes: list[Coll]) -> Coll:
    """``BlockReduce`` of the 1024 threads' values (in thread order): each warp's tree, then the tree of the 32."""
    v = Coll(Array(LANES, Array(LANES, F32)), concat([c.refs for c in lanes]))
    return B.call(tree, B.batch(tree, v, axes=(0,)))


def _row(B, S, x):
    V = _statics(S, "V").V
    KL = V // SPAN
    groups = [(_lane_views(V, x, t0, n, tail), tail) for t0, n, tail in softmax_groups(V)]
    m = [B.batch(bind(SoftmaxF32LaneMax, KL=KL, T=tail), *views, axes=(1,) * len(views)) for views, tail in groups]
    mx = _block(B, WarpReduceMax, m)
    s = [B.batch(bind(SoftmaxF32LaneSum, KL=KL, T=tail), *views, mx, axes=(1,) * len(views) + (None,)) for views, tail in groups]
    return B.batch(SoftmaxF32Out, x, mx, _block(B, WarpReduceSum, s), axes=(0, None, None))


def _row_type(S) -> Array:
    return Array(_statics(S, "V").V, F32)


SoftmaxF32Row = CompositeDefinition(
    "SoftmaxF32Row", 1, ("V",), lambda S: ((("x", _row_type(S)),), _row_type(S)), _row,
    doc="torch.softmax(x, -1, dtype=float32) on a 16-byte aligned f32 row of V >= 12,256 (V % 4 == 0) by "
        "cunn_SoftMaxForward<4>: SoftmaxF32LaneMax_v1 on each thread, WarpReduceMax_v1 on each warp and on the 32, "
        "SoftmaxF32LaneSum_v1 on each thread, WarpReduceSum_v1 likewise, then SoftmaxF32Out_v1 on each element",
    conformance=_CONF, refuse=_refuse("V"))


def _rows(B, S, x):
    return B.batch(bind(SoftmaxF32Row, V=S.V), x, axes=(0,))


def _rows_type(S) -> Array:
    return Array(_statics(S, "R").R, _row_type(S))


SoftmaxF32Rows = CompositeDefinition(
    "SoftmaxF32Rows", 1, ("R", "V"), lambda S: ((("x", _rows_type(S)),), _rows_type(S)), _rows,
    doc="torch.softmax(x, -1, dtype=float32) on a contiguous f32 [R, V] tensor (V >= 12,256, V % 4 == 0): SoftmaxF32Row_v1{V} "
        "on each row", conformance=_CONF, refuse=_refuse("R", "V"))


def row_cut(V: int) -> list[tuple[Any, int]]:
    """The calls of `SoftmaxF32Row_v1{V}`'s body, each Definition bound with how many of it: each group's lanes' maxes, the
    33 warp trees of the max, each group's lanes' sums, the 33 of the sum, and V outputs."""
    KL, groups = V // SPAN, softmax_groups(V)
    return ([(bind(SoftmaxF32LaneMax, KL=KL, T=t), n) for _, n, t in groups] + [(WarpReduceMax, LANES + 1)]
            + [(bind(SoftmaxF32LaneSum, KL=KL, T=t), n) for _, n, t in groups] + [(WarpReduceSum, LANES + 1)]
            + [(SoftmaxF32Out, V)])


def cut(t: Any) -> list[tuple[Any, int]]:
    """The units a binding of `SoftmaxF32Row_v1` or `SoftmaxF32Rows_v1` is cut into (`row_cut`, R times over the rows)."""
    b = t.bindings
    return [(u, n * int(b.get("R", 1))) for u, n in row_cut(int(b["V"]))]


#: the rows' units, by family: circuit-check holds each to the Flock block in the Call's place
CUTS = {"SoftmaxF32Row_v1": cut, "SoftmaxF32Rows_v1": cut}
