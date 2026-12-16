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

``torch.rand(N)`` / ``t.uniform_()`` and ``t.exponential_()`` on N f32 elements from a CUDA generator's state (seed, offset),
both circuit inputs (torch's Distributions.cu and DistributionTemplates.h, curand's curand_kernel.h and curand_philox4x32_x.h):

    CurandPhiloxKeys_v1                (seed: U64) -> Array<20, U32>                    the ten round keys (lo, hi)
    CurandCounters_v1{K}               (offset: U64) -> Array<K, U64>                    offset / 4 + k, k < K
    CurandPhilox_v1{W}                 (ctr: U64, idx: U32, keys: Array<20, U32>) -> Array<W, U32>     its first W words
    CurandUniform_v1                   (w: U32) -> F32                                   ``_curand_uniform``
    CurandRand_v1                      (w: U32) -> F32                                   `uniform_` on [0, 1)
    CurandExponential_v1               (w: U32) -> F32                                   `exponential_` at lambda 1
    CurandRandRow_v1{N,SMS,TPS}        (seed: U64, offset: U64) -> Array<N, F32>
    CurandExponentialRow_v1{N,SMS,TPS} (seed: U64, offset: U64) -> Array<N, F32>
    CurandOffsetAfter_v1{N,SMS,TPS}    (offset: U64) -> U64                              the generator's offset after the call

**The launch.** ``distribution_nullary_kernel`` runs grid = min(SMS (TPS div 256), ceil(N / 256)) blocks of 256 threads, T =
256 grid, SMS the device's multiprocessor count and TPS its threads per multiprocessor (public parameters), and takes
``philox_cuda_state(counter_offset)`` with counter_offset = 4 ceil(N / 4T): the call reads the generator's offset and moves it
on by counter_offset (`CurandOffsetAfter`). Thread idx runs ``curand_init(seed, idx, offset)``: counter (offset / 4 as two
words, idx, 0), key (seed lo, seed hi). Its call k of ``curand_uniform4`` is Philox4x32-10 at counter word 0 offset / 4 + k
(`CurandCounters`, 64 bits, `CurandPhilox`), and component ii of it is element idx + (4k + ii) T when that is below N.
- ``_curand_uniform(w)`` = ``w * 2^-32 + 2^-33`` after ``cvt.rn.f32.u32``: the product is exact, so the FMA is one FADD,
  in (0, 1] (`CurandUniform`).
- `uniform_` at [0, 1): u, and +0 at u = 1 (``rand == to ? from : rand``; times 1 plus 0 is exact) (`CurandRand`).
- `exponential_` at lambda 1: -log, log = -2^-24 where u >= 1 - 2^-24, else ``__logf(u)`` = ``RN(lg2.approx.f32(u) LN2)``,
  ``(-1 / lambda) * log`` a sign flip (`CurandExponential`). ``lg2.approx.f32`` is `boolean_sparse_mla_split.mufu_lg2`'s
  gates (`MufuLg2Ftz_v2`): u is normal, at least 2^-33, where the ftz and plain instructions agree.

Valid for: lambda 1 alone and [0, 1) alone; 1 <= N < 2^31 (past that torch splits the launch, each part with its own offset);
the generator's offset a multiple of 4, which torch keeps it (its two low bits are not read); and outside CUDA-graph capture,
whose offsets are relative to a device-side base. Only SMS = 132, TPS = 2048 (an H100) was compared with a GPU's words; other
SMS and TPS are read from the source.

``t.uniform_()`` on float64 (vLLM V1's uniform numbers for its drafts) is ``curand_uniform2_double``: two doubles a call of
curand4, so T and the threads' calls as above with 2 for 4 (counter_offset = 4 ceil(N / 2T)), element idx + (2k + ii) T of call
k's words 2ii and 2ii + 1:

    CurandUniformDouble_v1             (x: U32, y: U32) -> F64                           RN((x ^ (y << 21)) 2^-53 + 2^-54), +0 at 1
    CurandUniformDoubleRow_v1{N,SMS,TPS} (seed: U64, offset: U64) -> Array<N, F64>
    CurandOffsetAfterDouble_v1{N,SMS,TPS} (offset: U64) -> U64

``probs.div_(q).argmax(dim=-1)``, vLLM's random sample from the probabilities, q its exponential_() words:

    F32ArgmaxNanFirstLeaf_v1{G,FINAL}  (x: Array<G, F32>) -> candidate, or I32 when FINAL
    F32ArgmaxNanFirst_v1{V}            (x: Array<V, F32>) -> I32                         ``torch.argmax(x, -1)``
    F32DivArgmax_v1{V}                 (p: Array<V, F32>, q: Array<V, F32>) -> I32       ``(p / q).argmax(-1)``

The division of two CUDA f32 tensors is ``div.rn.f32``, subnormals kept, every NaN 0x7FFFFFFF: `F32Div_v4` on each element
(dividing by a CPU scalar is a multiply by its reciprocal instead, which nothing here models). ``argmax``'s ``GreaterOrNan``
takes a NaN over any number and, between equal values or two NaNs, the lower index, so its answer is one index whatever order
the reduction runs in: the first NaN if the row holds one, else the first maximum, +0 and -0 equal, 0 for a row of -inf or of
NaN. `F32ArgmaxNanFirst` computes it as `sampling_boolean`'s tree of groups of 64 (`F32ArgmaxMerge_v1` above the leaves), its
leaves keying a NaN above every number (`F32ArgmaxNanFirstLeaf`). Valid for 1 <= V <= 2^30, the index an i32 word (torch's
int64 has a zero high word); only V = 154,880 was compared with a GPU's indices.

vLLM V1's rejection sampler without draft probabilities (`v1/sample/rejection_sampler.py` at d9105ea80, NO_DRAFT_PROBS, f32 q):

    RecoveredScoreLeaf_v1{G}           (p: Array<G, F32>, inv_q: Array<G, F32>, d: I32, base: I32) -> Array<G, F32>
    RecoveredToken_v1{V}               (p: Array<V, F32>, inv_q: Array<V, F32>, d: I32) -> I32   sample_recovered_tokens_kernel
    F32PickLeaf_v1{G}                  (x: Array<G, F32>, d: I32, base: I32) -> F32
    XorWords_v1{N}                     (x: Array<N, F32>) -> F32
    F32AtIndex_v1{V}                   (x: Array<V, F32>, d: I32) -> F32                 x[d]
    RejectionRandomLoop_v1{K}          (p: Array<K, F32>, u: Array<K, F64>, d: Array<K, I32>, recovered: Array<K, I32>,
                                        bonus: I32) -> Array<K + 1, I32>
    RejectionRandomSample_v1{K,V}      (x: Array<K, Array<V, F32>>, u, d, recovered, bonus) -> Array<K + 1, I32>
                                                                                          rejection_random_sample_kernel

A draft's recovered token is the index of the largest ``p inv_q`` (mul.rn.f32) with p +0 at the draft's own token: the kernel
keeps each tile of 8192's first maximum and a later tile's only when larger, the first maximum of the row when it holds no
NaN; `RecoveredToken` is `F32ArgmaxNanFirst` of the scores, so a row with a NaN, where the kernel's reduction order decides,
need not agree. A draft is taken while ``target_prob / 1 >= u`` (the f32 promoted to f64, any NaN false; ``x / 1`` is x);
the drafts' target probabilities are read at the draft (`F32AtIndex`, a one-hot of d over each group of 64).

The same functions on words, for a circuit whose values are words (a fold's): each the Boolean Definition between `WordBits`
and `BitsWord`, which only wire, and the division as `F32Div_v2` on each element:

    SoftmaxF32RowWords_v1{V}           (x: Array<V, W32>) -> Array<V, W32>
    CurandExponentialRowWords_v1{N,SMS,TPS} (seed: W64, offset: W64) -> Array<N, W32>
    CurandOffsetAfterWords_v1{N,SMS,TPS}    (offset: W64) -> W64
    F32ArgmaxNanFirstWords_v1{V}       (x: Array<V, W32>) -> W32
    F32RowDiv_v1{V}                    (a: Array<V, W32>, b: Array<V, W32>) -> Array<V, W32>      ``a / b``
    F32RowDivBy_v1{V}                  (a: Array<V, W32>, t: W32) -> Array<V, W32>                ``a / t``, t a CUDA tensor's word
    F32RowReciprocal_v1{V}             (a: Array<V, W32>) -> Array<V, W32>                        ``a.reciprocal()`` = 1 / a
    CurandUniformDoubleRowWords_v1{N,SMS,TPS}, CurandOffsetAfterDoubleWords_v1{N,SMS,TPS}, RecoveredTokenWords_v1{V},
    RejectionRandomSampleWords_v1{K,V}     the Definitions above on words
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.refs import Coll, Explicit, concat, strided_view
from verity.circuits.boolean.forms import NOT, OR, ZERO, add, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.forms import ONE as ONE_BIT
from verity.circuits.ops.boolean.elementwise import F32DivV4, specialized
from verity.circuits.ops.boolean.scalar import f32_key, gt_u
from verity.circuits.ops.fp32 import F32DivV2
from verity.circuits.ops.prims import const
from verity.circuits.population import BitsWord, WordBits
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple, Value

from . import boolean_moe as BMOE
from . import sampling_boolean as SB
from .boolean_sparse_mla_split import mufu_lg2
from .gumbel_boolean import philox_round, stream_keys
from .torch_attention import nv_expf
from .torch_loss import WarpReduceMax, WarpReduceSum

__all__ = ["F32ArgmaxNanFirst", "F32ArgmaxNanFirstLeaf", "F32ArgmaxNanFirstWords", "F32DivArgmax", "F32RowDiv", "F32RowDivBy",
           "F32RowReciprocal", "CurandCounters", "CurandExponential", "CurandExponentialRow", "CurandExponentialRowWords",
           "CurandOffsetAfter", "CurandOffsetAfterWords", "CurandPhilox", "CurandPhiloxKeys", "SoftmaxF32RowWords", "words",
           "CurandRand", "CurandRandRow", "CurandUniform", "SoftmaxF32LaneMax", "SoftmaxF32LaneSum", "SoftmaxF32MaxStep",
           "SoftmaxF32Out", "SoftmaxF32Row", "SoftmaxF32Rows", "SoftmaxF32SumStep", "curand_groups", "curand_launch", "softmax_groups",
           "CurandOffsetAfterDouble", "CurandOffsetAfterDoubleWords", "CurandUniformDouble", "CurandUniformDoubleRow",
           "CurandUniformDoubleRowWords", "F32AtIndex", "F32PickLeaf", "RecoveredScoreLeaf", "RecoveredToken", "RecoveredTokenWords",
           "RejectionRandomSample", "RejectionRandomSampleWords", "RejectionRandomLoop", "XorWords"]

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


def _inside(name: str, source: str = _SOURCE) -> str:
    return f"model-untested: inside {name}; {source}"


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
    return _const_words(B, [value])[0]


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


_RANGES = {"KL": (1, 1 << 20, 1), "T": (0, ILP, 1), "V": (V_MIN, 1 << 30, ILP), "R": (1, 1 << 20, 1), "K": (1, 1 << 29, 1),
           "N": (1, (1 << 31) - 1, 1), "W": (1, 4, 1), "SMS": (1, 1024, 1), "TPS": (256, 4096, 1)}


#: the argmax's rows: its index an i32 of at most five levels of 64
_ARGMAX_RANGES = {**_RANGES, "V": (1, 1 << 30, 1)}


def _refuse(*keys, ranges: dict = _RANGES):
    def refuse(b: dict) -> str | None:
        return next((r for k in keys if b.get(k) is not None and (r := _refusal(k, b[k], *ranges[k]))), None)
    return refuse


def _statics(S: Any, *keys, ranges: dict = _RANGES) -> Any:
    for k in keys:
        if r := _refusal(k, getattr(S, k), *ranges[k]):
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


# --- curand ---------------------------------------------------------------------------------------------------------------------

U32 = F32
U64 = Array(64, BIT)
#: Philox's rounds, its key as (lo, hi) words a round
ROUNDS = 10
KEYS = Array(2 * ROUNDS, U32)
#: ``block_size_bound`` and ``curand4_engine_calls``
BLOCK, UNROLL = 256, 4
ONE, ONE_MINUS_HALF_EPS, HALF_EPS, TWO_POW_M33, LN2 = 0x3F800000, 0x3F7FFFFF, 0x33800000, 0x2F000000, 0x3F317218
_CURAND = ("read from torch v2.15.0's Distributions.cu, DistributionTemplates.h and TransformationHelper.h and curand's "
           "curand_kernel.h")
_CURAND_CONF = (f"model-untested: {_CURAND}; its tests hold it word for word to torch_sampler_twins' curand rows, and "
                "comparing that twin's words with the GPU's at each SMS, TPS and N is the check that would establish the model")


def curand_launch(N: int, SMS: int, TPS: int, unroll: int = UNROLL) -> tuple[int, int]:
    """``calc_execution_policy``: (T, counter_offset), T = 256 min(SMS (TPS div 256), ceil(N / 256)) threads and
    counter_offset = 4 ceil(N / (unroll T)), ``unroll`` the elements a thread writes a call (4 floats, 2 doubles)."""
    T = BLOCK * min(SMS * (TPS // BLOCK), -(-N // BLOCK))
    return T, UNROLL * -(-N // (unroll * T))


def _keys(C, seed):
    return [w for k in stream_keys(C, seed) for w in k]


def _philox(S):
    def build(C, ctr, idx, *keys):
        c = [list(ctr[:32]), list(ctr[32:]), list(idx), [ZERO] * 32]
        for r in range(ROUNDS - 1):
            c = philox_round(C, c, keys[2 * r], keys[2 * r + 1])
        # words 2 and 3 of the last round are its product A c0's, which no call reads below W = 3
        pa = None if S.W > 2 else [ZERO] * 64
        return philox_round(C, c, keys[-2], keys[-1], pa=pa)[:S.W]
    return build


def _uniform(C, w):
    # cvt.rn.f32.u32 times 2^-32 is one rounding of w at exponent 126 (w = 0 gives +0); the FMA's product is exact
    fw = fp.round_f32(C, ZERO, const_bits(126, 9), 0, list(w), ZERO, underflow=False)
    return fp.f32_add(C, fw, const_bits(TWO_POW_M33, 32), nan_word=_NAN)


def _rand(C, w):
    u = _uniform(C, w)
    one = and_reduce(C, [b if (ONE >> j) & 1 else NOT(b) for j, b in enumerate(u)])
    return [C.AND(NOT(one), b) for b in u]


def _exponential(C, w):
    u = _uniform(C, w)
    near_one = gt_u(C, u[:31], const_bits(ONE_MINUS_HALF_EPS - 1, 31))
    log = fp.f32_mul(C, mufu_lg2(C, u), const_bits(LN2, 32), nan_word=_NAN)
    return mux(C, near_one, const_bits(HALF_EPS, 32), fp.f32_neg(log))


def _counters(S):
    def build(C, offset):
        ctr = list(offset[2:]) + [ZERO, ZERO]
        return [add(C, ctr, const_bits(k, 64), width=64) for k in range(S.K)]
    return build


def _offset_after(S):
    def build(C, offset):
        return add(C, list(offset), const_bits(curand_launch(S.N, S.SMS, S.TPS)[1], 64), width=64)
    return build


CurandPhiloxKeys = definition(
    "CurandPhiloxKeys", 1, lambda C, seed: _keys(C, seed), (("seed", U64),), KEYS,
    doc="Philox4x32-10's round keys from curand_init's key (seed lo, seed hi): round r's (lo + r 0x9E3779B9, hi + r 0xBB67AE85) "
        "as words 2r, 2r + 1", conformance=_inside("CurandRandRow_v1 and CurandExponentialRow_v1", _CURAND))
CurandCounters = specialized(
    "CurandCounters", 1, ("K",), _counters, lambda S: ((("offset", U64),), Array(_statics(S, "K").K, U64)),
    doc="each thread's Philox counter words 0-1 at its calls k < K of curand_uniform4: offset / 4 + k (64 bits); the offset's "
        "two low bits are not read", refuse=_refuse("K"),
    conformance=_inside("CurandRandRow_v1 and CurandExponentialRow_v1", _CURAND))
CurandPhilox = specialized(
    "CurandPhilox", 1, ("W",), _philox,
    lambda S: ((("ctr", U64), ("idx", U32), ("keys", KEYS)), Array(_statics(S, "W").W, U32)),
    doc="the first W words of curand_Philox4x32_10 on the counter (ctr lo, ctr hi, idx, 0) under the round keys: ten rounds of "
        "(hi(B c2) ^ c1 ^ k0, B c2, hi(A c0) ^ c3 ^ k1, A c0), A = 0xD2511F53, B = 0xCD9E8D57", refuse=_refuse("W"),
    conformance=_inside("CurandRandRow_v1 and CurandExponentialRow_v1", _CURAND))
CurandUniform = definition(
    "CurandUniform", 1, _uniform, (("w", U32),), F32,
    doc="_curand_uniform: RN(f32(w) 2^-32 + 2^-33), f32(w) cvt.rn.f32.u32, in (0, 1]",
    conformance=_inside("CurandRand_v1 and CurandExponential_v1", _CURAND))
CurandRand = definition(
    "CurandRand", 1, _rand, (("w", U32),), F32,
    doc="uniform_ at [0, 1) from one curand word: CurandUniform_v1, +0 where it is 1", conformance=_CURAND_CONF)
CurandExponential = definition(
    "CurandExponential", 1, _exponential, (("w", U32),), F32,
    doc="exponential_ at lambda 1 from one curand word: u = CurandUniform_v1; 2^-24 where u >= 1 - 2^-24, else "
        "-RN(lg2.approx(u) LN2) (MufuLg2Ftz_v2's gates, mul.rn)", conformance=_CURAND_CONF)
CurandOffsetAfter = specialized(
    "CurandOffsetAfter", 1, ("N", "SMS", "TPS"), _offset_after,
    lambda S: ((("offset", U64),), U64),
    doc="a CUDA generator's Philox offset after one distribution_nullary_kernel call on N elements: offset + 4 ceil(N / 4T), "
        "T = 256 min(SMS (TPS div 256), ceil(N / 256))", refuse=_refuse("N", "SMS", "TPS"), conformance=_CURAND_CONF)


def curand_groups(N: int, SMS: int, TPS: int, unroll: int = UNROLL) -> list[list[tuple[int, int]]]:
    """For each call k of curand_uniform4 (curand_uniform2_double at ``unroll`` 2) that writes an element, its threads by how
    many of its components they write, in thread order: [(threads, components), ...]. Thread idx writes component ii while
    idx + (unroll k + ii) T < N."""
    T, steps = curand_launch(N, SMS, TPS, unroll)
    out = []
    for k in range(steps // UNROLL):
        left = N - unroll * k * T
        edges = [min(T, max(0, left - ii * T)) for ii in range(unroll)]
        out.append([(edges[w - 1] - (edges[w] if w < unroll else 0), w) for w in range(unroll, 0, -1)
                    if edges[w - 1] > (edges[w] if w < unroll else 0)])
    return out


def _curand_row(elem):
    def body(B, S, seed, offset):
        _statics(S, "N", "SMS", "TPS")
        groups = curand_groups(S.N, S.SMS, S.TPS)
        keys = B.call(CurandPhiloxKeys, seed)
        ctrs = B.call(bind(CurandCounters, K=len(groups)), offset)
        words = []
        for k, call in enumerate(groups):
            outs, t0 = [], 0
            for n, w in call:
                idx = _const_words(B, range(t0, t0 + n))
                outs.append((B.batch(bind(CurandPhilox, W=w), ctrs[k], idx, keys, axes=(None, 0, None)), n, w))
                t0 += n
            for ii in range(UNROLL):
                words += [strided_view(out, _L * ii, _L, _L * w, 1, _L * n) for out, n, w in outs if w > ii]
        return B.batch(elem, Coll(Array(S.N, U32), concat(words)), axes=(0,))
    return body


def _const_words(B, values) -> Coll:
    """The u32 words ``values`` as constant bits."""
    bits = [(v >> j) & 1 for v in values for j in range(32)]
    bit = {b: B.call(BL.constant(b)).refs[0] for b in set(bits)}
    return Coll(Array(len(bits) // 32, U32), Explicit(tuple(bit[b] for b in bits)))


def _row_sig(S):
    return (("seed", U64), ("offset", U64)), Array(_statics(S, "N", "SMS", "TPS").N, F32)


CurandRandRow = CompositeDefinition(
    "CurandRandRow", 1, ("N", "SMS", "TPS"), _row_sig, _curand_row(CurandRand),
    doc="torch.rand(N) / uniform_() on N f32 elements from a CUDA generator's (seed, offset), on SMS multiprocessors of TPS "
        "threads: CurandPhilox_v1 at each thread's calls that write an element, CurandRand_v1 on element idx + (4k + ii) T's word",
    refuse=_refuse("N", "SMS", "TPS"), conformance=_CURAND_CONF)
CurandExponentialRow = CompositeDefinition(
    "CurandExponentialRow", 1, ("N", "SMS", "TPS"), _row_sig, _curand_row(CurandExponential),
    doc="exponential_() at lambda 1 on N f32 elements from a CUDA generator's (seed, offset), on SMS multiprocessors of TPS "
        "threads: as CurandRandRow_v1 with CurandExponential_v1", refuse=_refuse("N", "SMS", "TPS"), conformance=_CURAND_CONF)


def curand_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a `CurandRandRow_v1` or `CurandExponentialRow_v1` binding's body, each Definition bound with how many."""
    from collections import Counter

    b = t.bindings
    N, groups = int(b["N"]), curand_groups(int(b["N"]), int(b["SMS"]), int(b["TPS"]))
    philox: Counter = Counter()
    for call in groups:
        for n, w in call:
            philox[w] += n
    elem = CurandRand if t.base_id == "CurandRandRow_v1" else CurandExponential
    return ([(CurandPhiloxKeys, 1), (bind(CurandCounters, K=len(groups)), 1)]
            + [(bind(CurandPhilox, W=w), n) for w, n in sorted(philox.items())] + [(elem, N)])


# --- uniform_ on float64 --------------------------------------------------------------------------------------------------------

F64 = U64
#: ``curand_uniform2_double``'s doubles a call of curand4 (``curand4_engine_calls / 2``)
DOUBLE = 2
F64_ONE = 0x3FF0000000000000


def _uniform_double(C, x, y):
    # z = x ^ (y << 21) has 53 bits and 2z + 1 = z 2^1 + 1 is the exact sum's numerator over 2^54: one rounding to a double
    z = [a ^ b for a, b in zip(list(x) + [ZERO] * 21, [ZERO] * 21 + list(y))]
    u = fp.round_fp(C, ZERO, const_bits(1022, 12), 0, [ONE_BIT] + z, ZERO, 11, 52, underflow=False)
    one = and_reduce(C, [b if (F64_ONE >> j) & 1 else NOT(b) for j, b in enumerate(u)])
    return [C.AND(NOT(one), b) for b in u]


def _double_row(B, S, seed, offset):
    _statics(S, "N", "SMS", "TPS")
    groups = curand_groups(S.N, S.SMS, S.TPS, DOUBLE)
    keys = B.call(CurandPhiloxKeys, seed)
    ctrs = B.call(bind(CurandCounters, K=len(groups)), offset)
    xs: list = []
    ys: list = []
    for k, call in enumerate(groups):
        outs, t0 = [], 0
        for n, c in call:
            idx = _const_words(B, range(t0, t0 + n))
            outs.append((B.batch(bind(CurandPhilox, W=2 * c), ctrs[k], idx, keys, axes=(None, 0, None)), n, c))
            t0 += n
        for ii in range(DOUBLE):
            xs += [strided_view(out, _L * 2 * ii, _L, _L * 2 * c, 1, _L * n) for out, n, c in outs if c > ii]
            ys += [strided_view(out, _L * (2 * ii + 1), _L, _L * 2 * c, 1, _L * n) for out, n, c in outs if c > ii]
    return B.batch(CurandUniformDouble, Coll(Array(S.N, U32), concat(xs)), Coll(Array(S.N, U32), concat(ys)), axes=(0, 0))


def _offset_after_double(S):
    def build(C, offset):
        return add(C, list(offset), const_bits(curand_launch(S.N, S.SMS, S.TPS, DOUBLE)[1], 64), width=64)
    return build


CurandUniformDouble = definition(
    "CurandUniformDouble", 1, _uniform_double, (("x", U32), ("y", U32)), F64,
    doc="uniform_ at [0, 1) on float64 from two curand words: _curand_uniform_double_hq, z = x ^ (y << 21) (53 bits) and "
        "RN(z 2^-53 + 2^-54), in (0, 1]; +0 where it is 1", conformance=_CURAND_CONF)
CurandUniformDoubleRow = CompositeDefinition(
    "CurandUniformDoubleRow", 1, ("N", "SMS", "TPS"),
    lambda S: ((("seed", U64), ("offset", U64)), Array(_statics(S, "N", "SMS", "TPS").N, F64)), _double_row,
    doc="uniform_() on N float64 elements from a CUDA generator's (seed, offset), on SMS multiprocessors of TPS threads: thread "
        "idx's call k of curand_uniform2_double is CurandPhilox_v1 at counter offset / 4 + k, and element idx + (2k + ii) T is "
        "CurandUniformDouble_v1 of its words 2ii and 2ii + 1", refuse=_refuse("N", "SMS", "TPS"), conformance=_CURAND_CONF)
CurandOffsetAfterDouble = specialized(
    "CurandOffsetAfterDouble", 1, ("N", "SMS", "TPS"), _offset_after_double, lambda S: ((("offset", U64),), U64),
    doc="a CUDA generator's Philox offset after uniform_ on N float64 elements: offset + 4 ceil(N / 2T), T as "
        "CurandOffsetAfter_v1's", refuse=_refuse("N", "SMS", "TPS"), conformance=_CURAND_CONF)


def double_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a `CurandUniformDoubleRow_v1` binding's body, each Definition bound with how many."""
    from collections import Counter

    b = t.bindings
    N, groups = int(b["N"]), curand_groups(int(b["N"]), int(b["SMS"]), int(b["TPS"]), DOUBLE)
    philox: Counter = Counter()
    for call in groups:
        for n, c in call:
            philox[2 * c] += n
    return ([(CurandPhiloxKeys, 1), (bind(CurandCounters, K=len(groups)), 1)]
            + [(bind(CurandPhilox, W=w), n) for w, n in sorted(philox.items())] + [(CurandUniformDouble, N)])


# --- argmax ---------------------------------------------------------------------------------------------------------------------

I32 = F32
G, GB = SB.G, SB.GB
_ARGMAX = "read from torch v2.15.0's ReduceArgMaxKernel.cu and SharedReduceOps.h (ArgMaxOps, GreaterOrNan)"
_ARGMAX_CONF = (f"model-untested: {_ARGMAX}; its tests hold it to torch_sampler_twins.argmax_rows and that twin to CPU "
                "torch.argmax on rows of NaN, ±inf, ±0, ties and all -inf, and comparing the twin with CUDA torch.argmax at each V "
                "is the check that would establish the model")


def _nan_first_leaf(C, S, *xs):
    cands = []
    for x in xs:
        nan, key = f32_key(C, x)
        cands.append(([C.AND(NOT(nan), k) for k in key] + [nan], []))
    return SB._out(*SB._best(C, cands), S.FINAL)


def _nan_first_leaf_sig(S):
    if not 1 <= S.G <= G or S.FINAL not in (0, 1):
        raise ValueError(f"a group has 1..{G} members and FINAL in (0, 1), not G={S.G}, FINAL={S.FINAL}")
    return (("x", Array(S.G, F32)),), (I32 if S.FINAL else SB.candidate(GB, 32))


F32ArgmaxNanFirstLeaf = specialized(
    "F32ArgmaxNanFirstLeaf", 1, ("G", "FINAL"), lambda S: lambda C, *x: _nan_first_leaf(C, S, *x), _nan_first_leaf_sig,
    doc="The best of G f32 words as an F32ArgmaxMerge_v1 candidate under torch's argmax order: its top bit the word's NaN bit, "
        "its key `scalar.f32_key` (+0 and -0 one key) and 0 for a NaN, so a NaN is above every number and the first of equal "
        "keys wins; FINAL its index as an i32", conformance=_inside("F32ArgmaxNanFirst_v1", _ARGMAX))


def argmax_units(V: int) -> list[list[tuple[Any, int]]]:
    """For each level of the tree over V words (`sampling_boolean.levels`), its groups' Definitions bound, each with how many:
    the full groups of G, then the remainder."""
    n = SB.levels(V)
    out = []
    for L in range(len(n) - 1):
        final = int(L == len(n) - 2)
        full, rem = divmod(n[L], G)

        def member(g):
            return bind(F32ArgmaxNanFirstLeaf, G=g, FINAL=final) if L == 0 else bind(SB.F32ArgmaxMerge, G=g, IW=GB * L, FINAL=final)
        out.append([(member(G), full)] * bool(full) + [(member(rem), 1)] * bool(rem))
    return out


def _argmax(B, S, x):
    n = SB.levels(_statics(S, "V", ranges=_ARGMAX_RANGES).V)
    c = x
    for L, units in enumerate(argmax_units(S.V)):
        outs, at = [], 0
        for d, k in units:
            g = int(d.bindings["G"])
            T = c.type.elem
            if g == G:
                outs.append(B.batch(d, Coll(Array(k, Array(G, T)), c[at:at + k * G].refs), axes=(0,)))
            else:
                outs.append(B.call(d, c[at:at + g]))
            at += k * g
        c = Coll(I32 if L == len(n) - 2 else Array(n[L + 1], SB.candidate(GB * (L + 1), 32)), concat([o.refs for o in outs]))
    return c


def _div_argmax(B, S, p, q):
    return B.call(bind(F32ArgmaxNanFirst, V=S.V), B.batch(F32DivV4, p, q, axes=(0, 0)))


def _argmax_row(S) -> Array:
    return Array(_statics(S, "V", ranges=_ARGMAX_RANGES).V, F32)


F32ArgmaxNanFirst = CompositeDefinition(
    "F32ArgmaxNanFirst", 1, ("V",), lambda S: ((("x", _argmax_row(S)),), I32), _argmax,
    doc="torch.argmax(x, -1) on an f32 row of V on CUDA, as an i32 word (torch's int64 below 2^31): the first index of a NaN "
        "when the row holds one, else the first index of the maximum, +0 and -0 equal, 0 for a row of -inf or of NaN; a tree of "
        "groups of 64 (F32ArgmaxNanFirstLeaf_v1, then F32ArgmaxMerge_v1), any order giving the same index",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_ARGMAX_CONF)
F32DivArgmax = CompositeDefinition(
    "F32DivArgmax", 1, ("V",), lambda S: ((("p", _argmax_row(S)), ("q", _argmax_row(S))), I32), _div_argmax,
    doc="vLLM's random_sample on one row of V: probs.div_(q).argmax(-1), q the row's exponential_() words; F32Div_v4 on each "
        "element (div.rn.f32 of two CUDA tensors, subnormals kept, every NaN 0x7FFFFFFF), then F32ArgmaxNanFirst_v1{V}",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_ARGMAX_CONF)


def argmax_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a `F32ArgmaxNanFirst_v1` or `F32DivArgmax_v1` binding's body, each Definition bound with how many."""
    V = int(t.bindings["V"])
    units = [u for level in argmax_units(V) for u in level]
    return units + [(F32DivV4, V)] * (t.base_id == "F32DivArgmax_v1")


# --- vLLM V1's rejection sampler, NO_DRAFT_PROBS --------------------------------------------------------------------------------

_REJECTION = "read from vLLM d9105ea80's v1/sample/rejection_sampler.py (sample_recovered_tokens_kernel, rejection_random_sample_kernel)"
_REJECTION_CONF = (f"model-untested: {_REJECTION}; its tests hold it to torch_sampler_twins.recovered_tokens and accept_random, "
                   "and comparing those twins with the Triton kernels' outputs is the check that would establish the model")
#: the index bits one group of G = 64 decodes
_GROUP_BITS = (G - 1).bit_length()


def _match(C, g: int, d, base) -> list:
    """For i < g, whether d == base + i, as i32 words: d - base has no bit at or above the group's and its low bits are i."""
    t, _ = sub(C, list(d), list(base), 32)
    lo = t[:_GROUP_BITS]
    inside = NOT(or_reduce(C, t[_GROUP_BITS:]))
    return [C.AND(inside, and_reduce(C, [b if (i >> j) & 1 else NOT(b) for j, b in enumerate(lo)])) for i in range(g)]


def _group_sig(S, *rows: str, ret: Any = None) -> tuple:
    if not 1 <= S.G <= G:
        raise ValueError(f"a group has 1..{G} members, not G={S.G}")
    return tuple((r, Array(S.G, F32)) for r in rows) + (("d", I32), ("base", I32)), (Array(S.G, F32) if ret is None else ret)


def _score_leaf(S):
    def build(C, *xs):
        p, iq, (d, base) = xs[:S.G], xs[S.G:2 * S.G], xs[2 * S.G:]
        return [fp.f32_mul(C, [C.AND(NOT(m), b) for b in pi], qi, nan_word=_NAN)
                for m, pi, qi in zip(_match(C, S.G, d, base), p, iq)]
    return build


def _pick_leaf(S):
    def build(C, *xs):
        x, (d, base) = xs[:S.G], xs[S.G:]
        out = [ZERO] * 32
        for m, xi in zip(_match(C, S.G, d, base), x):
            out = [o ^ C.AND(m, b) for o, b in zip(out, xi)]
        return out
    return build


def _xor_words(S):
    def build(C, *xs):
        out = [ZERO] * 32
        for x in xs:
            out = [o ^ b for o, b in zip(out, x)]
        return out
    return build


def _f64_of_f32(C, x):
    """The float64 word of an f32 word, exactly: a finite one through `fp.round_fp` (a subnormal normalized), ±inf and NaN with
    the exponent all ones and the mantissa moved up."""
    m, e, s = list(x[:23]), list(x[23:31]), x[31]
    e_any, special = or_reduce(C, e), and_reduce(C, e)
    e_eff = [e[0] ^ NOT(e_any)] + e[1:]
    finite = fp.round_fp(C, s, add(C, e_eff, const_bits(896, 12), width=12), 0, m + [e_any], s, 11, 52, underflow=False)
    return mux(C, special, [ZERO] * 29 + m + [ONE_BIT] * 11 + [s], finite)


def _f64_key(C, x):
    """`scalar.f32_key` of a float64 word: (nan, a 64-bit key whose unsigned order is the values' order, +0 and -0 one key)."""
    m, e, s = x[:52], x[52:63], x[63]
    e_any, m_any = or_reduce(C, e), or_reduce(C, m)
    nan = C.AND(and_reduce(C, e), m_any)
    neg = C.AND(s, OR(C, e_any, m_any))
    return nan, [b ^ neg for b in x[:63]] + [NOT(neg)]


def _accept(S):
    def build(C, *xs):
        K = S.K
        p, u, d, rec, bonus = xs[:K], xs[K:2 * K], xs[2 * K:3 * K], xs[3 * K:4 * K], xs[4 * K]
        rejected, out = ZERO, []
        for j in range(K):
            nan_p, kp = _f64_key(C, _f64_of_f32(C, p[j]))
            nan_u, ku = _f64_key(C, u[j])
            taken = C.AND(C.AND(NOT(d[j][31]), NOT(OR(C, nan_p, nan_u))), NOT(gt_u(C, ku, kp)))
            live = NOT(rejected)
            out.append(mux(C, live, mux(C, taken, d[j], rec[j]), const_bits(0xFFFFFFFF, 32)))
            rejected = OR(C, rejected, C.AND(live, NOT(taken)))
        return out + [mux(C, rejected, const_bits(0xFFFFFFFF, 32), bonus)]
    return build


def _accept_sig(S):
    K = _statics(S, "K").K
    return (("p", Array(K, F32)), ("u", Array(K, F64)), ("d", Array(K, I32)), ("recovered", Array(K, I32)), ("bonus", I32)), \
        Array(K + 1, I32)


RecoveredScoreLeaf = specialized(
    "RecoveredScoreLeaf", 1, ("G",), _score_leaf, lambda S: _group_sig(S, "p", "inv_q"),
    doc="one group of sample_recovered_tokens_kernel's scores: RN(p_i inv_q_i) (mul.rn.f32, every NaN 0x7FFFFFFF), p_i +0 where "
        "base + i is the draft d", conformance=_inside("RecoveredToken_v1", _REJECTION))
F32PickLeaf = specialized(
    "F32PickLeaf", 1, ("G",), _pick_leaf, lambda S: _group_sig(S, "x", ret=F32),
    doc="x_i where base + i == d, else +0 (the xor of the members a one-hot of d keeps)", conformance=_inside("F32AtIndex_v1", _REJECTION))
XorWords = specialized(
    "XorWords", 1, ("N",), _xor_words, lambda S: ((("x", Array(_statics(S, "N").N, F32)),), F32),
    doc="the xor of N 32-bit words (no AND)", refuse=_refuse("N"), conformance=_inside("F32AtIndex_v1", _REJECTION))
RejectionRandomLoop = specialized(
    "RejectionRandomLoop", 1, ("K",), _accept, _accept_sig, refuse=_refuse("K"),
    doc="rejection_random_sample_kernel's loop for one request of K drafts, NO_DRAFT_PROBS: draft j is taken while every "
        "earlier one was, d_j >= 0 and float64(p_j) >= u_j (no NaN); the first one not taken gives recovered_j and ends the "
        "row; with none rejected slot K holds the bonus; every other slot -1", conformance=_REJECTION_CONF)


def _groups(V: int) -> list[tuple[int, int]]:
    """(members, groups) of a row of V in groups of G: the full ones, then the remainder."""
    full, rem = divmod(V, G)
    return [(G, full)] * bool(full) + [(rem, 1)] * bool(rem)


def _grouped(B, leaf, V: int, rows: list[Coll], d: Coll) -> list[Coll]:
    outs, at = [], 0
    for g, k in _groups(V):
        bases = _const_words(B, range(at, at + k * g, g))
        if k > 1:
            outs.append(B.batch(bind(leaf, G=g), *(Coll(Array(k, Array(g, F32)), r[at:at + k * g].refs) for r in rows), d, bases,
                                axes=(0,) * len(rows) + (None, 0)))
        else:
            outs.append(B.call(bind(leaf, G=g), *(r[at:at + g] for r in rows), d, bases[0]))
        at += k * g
    return outs


def _recovered(B, S, p, iq, d):
    V = _statics(S, "V", ranges=_ARGMAX_RANGES).V
    scores = _grouped(B, RecoveredScoreLeaf, V, [p, iq], d)
    return B.call(bind(F32ArgmaxNanFirst, V=V), Coll(Array(V, F32), concat([s.refs for s in scores])))


def _at_index(B, S, x, d):
    V = _statics(S, "V", ranges=_ARGMAX_RANGES).V
    picks = _grouped(B, F32PickLeaf, V, [x], d)
    if len(picks) == 1 and _groups(V)[0][1] == 1:
        return picks[0]
    n = sum(k for _, k in _groups(V))
    return B.call(bind(XorWords, N=n), Coll(Array(n, F32), concat([q.refs for q in picks])))


def _random(B, S, x, u, d, rec, bonus):
    _statics(S, "K")
    p = B.batch(bind(F32AtIndex, V=S.V), x, d, axes=(0, 0))
    return B.call(bind(RejectionRandomLoop, K=S.K), p, u, d, rec, bonus)


RecoveredToken = CompositeDefinition(
    "RecoveredToken", 1, ("V",), lambda S: ((("p", _argmax_row(S)), ("inv_q", _argmax_row(S)), ("d", I32)), I32), _recovered,
    doc="sample_recovered_tokens_kernel for one draft, NO_DRAFT_PROBS: the index of the maximum of p inv_q over a row of V, p "
        "+0 at the draft d (RecoveredScoreLeaf_v1 in groups of 64), as F32ArgmaxNanFirst_v1{V}. On a row with no NaN that is "
        "the kernel's answer (the first maximum within each tile of 8192 and the first tile holding it); on a row with a NaN "
        "the kernel's tl.max decides by its own reduction order, which this need not match",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_REJECTION_CONF)
F32AtIndex = CompositeDefinition(
    "F32AtIndex", 1, ("V",), lambda S: ((("x", _argmax_row(S)), ("d", I32)), F32), _at_index,
    doc="x[d] of an f32 row of V, +0 for d outside 0..V-1: F32PickLeaf_v1 in groups of 64, then XorWords_v1 over the groups",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_inside("RejectionRandomSample_v1", _REJECTION))
RejectionRandomSample = CompositeDefinition(
    "RejectionRandomSample", 1, ("K", "V"),
    lambda S: ((("x", Array(_statics(S, "K").K, _argmax_row(S))), ("u", Array(S.K, F64)), ("d", Array(S.K, I32)),
                ("recovered", Array(S.K, I32)), ("bonus", I32)), Array(S.K + 1, I32)), _random,
    doc="rejection_random_sample_kernel for one sampled request of K drafts, NO_DRAFT_PROBS, against its K target rows x of V: "
        "p_j = x_j[d_j] (F32AtIndex_v1; a draft at or past V reads past its row in the kernel, outside this), then "
        "RejectionRandomLoop_v1{K}", refuse=_refuse("K", "V", ranges=_ARGMAX_RANGES), conformance=_REJECTION_CONF)


def _pick_units(V: int) -> list[tuple[Any, int]]:
    units = [(bind(F32PickLeaf, G=g), k) for g, k in _groups(V)]
    n = sum(k for _, k in _groups(V))
    return units + [(bind(XorWords, N=n), 1)] * (n > 1)


def rejection_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a `RecoveredToken_v1`, `F32AtIndex_v1` or `RejectionRandomSample_v1` binding's body, each Definition bound with
    how many."""
    V = int(t.bindings["V"])
    if t.base_id == "RecoveredToken_v1":
        return [(bind(RecoveredScoreLeaf, G=g), k) for g, k in _groups(V)] + argmax_cut(bind(F32ArgmaxNanFirst, V=V))
    if t.base_id == "F32AtIndex_v1":
        return _pick_units(V)
    K = int(t.bindings["K"])
    return [(d, n * K) for d, n in _pick_units(V)] + [(bind(RejectionRandomLoop, K=K), 1)]


# --- on words -------------------------------------------------------------------------------------------------------------------


def _leaf_width(t: Any) -> int:
    while not isinstance(t, Value):
        t = t.elem if isinstance(t, Array) else t.fields[0]
    return t.w


def _bits(B, x: Coll, t: Any) -> Coll:
    """The words ``x`` as the Boolean type ``t`` holds them, each word's bits least significant first."""
    w = _leaf_width(BL.word_type(t))
    out = B.batch(bind(WordBits, W=w), Coll(Array(t.leaves // w, Value(w)), x.refs), axes=(0,))
    return Coll(t, out.refs)


def _words(B, y: Coll, t: Any) -> Coll:
    """The bits ``y`` of Boolean type ``t`` as its words."""
    wt = BL.word_type(t)
    w = _leaf_width(wt)
    out = B.batch(bind(BitsWord, W=w), Coll(Array(t.leaves // w, Array(w, BIT)), y.refs), axes=(0,))
    return Coll(wt, out.refs)


def words(defn: CompositeDefinition) -> CompositeDefinition:
    """``defn``'s function on words: each operand's words as bits (`WordBits`), ``defn``, each result word (`BitsWord`)."""
    def at(S):
        return bind(defn, **{k: getattr(S, k) for k in defn.statics})

    def signature(S):
        params, ret = at(S).signature()
        return tuple((k, BL.word_type(t)) for k, t in params), BL.word_type(ret)

    def body(B, S, *xs):
        d = at(S)
        params, ret = d.signature()
        return _words(B, B.call(d, *(_bits(B, x, t) for x, (_, t) in zip(xs, params))), ret)
    return CompositeDefinition(f"{defn.name}Words", 1, defn.statics, signature, body,
                               doc=f"{defn.id} on words: its operands' bits (WordBits), {defn.id}, its result's words (BitsWord)",
                               refuse=defn.refuse, conformance=defn.conformance)


SoftmaxF32RowWords = words(SoftmaxF32Row)
CurandExponentialRowWords = words(CurandExponentialRow)
CurandOffsetAfterWords = words(CurandOffsetAfter)
F32ArgmaxNanFirstWords = words(F32ArgmaxNanFirst)
CurandUniformDoubleRowWords = words(CurandUniformDoubleRow)
CurandOffsetAfterDoubleWords = words(CurandOffsetAfterDouble)
RecoveredTokenWords = words(RecoveredToken)
RejectionRandomSampleWords = words(RejectionRandomSample)

W32 = Value(32)
_ONE = 0x3F800000
_DIV = "read from torch v2.15.0's BinaryDivTrueKernel.cu and UnaryFractionKernels.cu (div_true_kernel_cuda, reciprocal_kernel_cuda)"
_DIV_CONF = f"model-untested: {_DIV}; its tests hold it to F32Div_v2 on each element"


def _word_row(S) -> Array:
    return Array(_statics(S, "V", ranges=_ARGMAX_RANGES).V, W32)


F32RowDiv = CompositeDefinition(
    "F32RowDiv", 1, ("V",), lambda S: ((("a", _word_row(S)), ("b", _word_row(S))), _word_row(S)),
    lambda B, S, a, b: B.batch(F32DivV2, a, b, axes=(0, 0)),
    doc="a / b of two f32 CUDA tensors of V elements: F32Div_v2 (div.rn.f32, subnormals kept, every NaN 0x7FFFFFFF) on each",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_DIV_CONF)
F32RowDivBy = CompositeDefinition(
    "F32RowDivBy", 1, ("V",), lambda S: ((("a", _word_row(S)), ("t", W32)), _word_row(S)),
    lambda B, S, a, t: B.batch(F32DivV2, a, t, axes=(0, None)),
    doc="a / t of an f32 CUDA tensor of V elements by an f32 CUDA tensor's one element broadcast: F32Div_v2 on each (a CPU "
        "scalar t is a multiply by its reciprocal instead, which this is not)",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_DIV_CONF)
F32RowReciprocal = CompositeDefinition(
    "F32RowReciprocal", 1, ("V",), lambda S: ((("a", _word_row(S)),), _word_row(S)),
    lambda B, S, a: B.batch(F32DivV2, B.call(const(32, _ONE)), a, axes=(None, 0)),
    doc="a.reciprocal() of an f32 CUDA tensor of V elements: 1 / a, F32Div_v2 on each",
    refuse=_refuse("V", ranges=_ARGMAX_RANGES), conformance=_DIV_CONF)


def _words_cut(cut_of):
    def cut_words(t: Any) -> list[tuple[Any, int]]:
        """The calls of the Boolean Definition's body a words binding wraps (its wiring has no gates)."""
        return cut_of(bind(_INNER[t.base_id], **t.bindings))
    return cut_words


_INNER = {"SoftmaxF32RowWords_v1": SoftmaxF32Row, "CurandExponentialRowWords_v1": CurandExponentialRow,
          "F32ArgmaxNanFirstWords_v1": F32ArgmaxNanFirst, "CurandUniformDoubleRowWords_v1": CurandUniformDoubleRow,
          "RecoveredTokenWords_v1": RecoveredToken, "RejectionRandomSampleWords_v1": RejectionRandomSample}


def div_cut(t: Any) -> list[tuple[Any, int]]:
    """The calls of a row division's body: F32Div_v2 on each element."""
    return [(F32DivV2, int(t.bindings["V"]))]


#: the rows' units, by family: circuit-check holds each to the Flock block in the Call's place
CUTS = {"SoftmaxF32Row_v1": cut, "SoftmaxF32Rows_v1": cut, "CurandRandRow_v1": curand_cut, "CurandExponentialRow_v1": curand_cut,
        "F32ArgmaxNanFirst_v1": argmax_cut, "F32DivArgmax_v1": argmax_cut, "SoftmaxF32RowWords_v1": _words_cut(cut),
        "CurandExponentialRowWords_v1": _words_cut(curand_cut), "F32ArgmaxNanFirstWords_v1": _words_cut(argmax_cut),
        "F32RowDiv_v1": div_cut, "F32RowDivBy_v1": div_cut, "F32RowReciprocal_v1": div_cut, "CurandUniformDoubleRow_v1": double_cut,
        "RecoveredToken_v1": rejection_cut, "F32AtIndex_v1": rejection_cut, "RejectionRandomSample_v1": rejection_cut,
        "CurandUniformDoubleRowWords_v1": _words_cut(double_cut), "RecoveredTokenWords_v1": _words_cut(rejection_cut),
        "RejectionRandomSampleWords_v1": _words_cut(rejection_cut)}
