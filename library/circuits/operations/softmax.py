"""torch's softmax of an f32 row, ``softmax(x, -1, dtype=float32)``, by the kernel torch launches for its width.

    Softmax_v1{width}  (logits: width f32) -> width f32

Up to 2,048 it is ``softmax_warp_forward`` (`SoftmaxWarp_v1`): each lane's max folds ``m > e ? m : e`` from its first element,
an xor butterfly takes the warp's, e = expf(x - m), the sums from +0 per lane then the butterfly, and ``sum == 0 ? qNaN : e /
sum``. From 12,256 on (a multiple of 4) it is ``cunn_SoftMaxForward<4>``: each of 1024 threads folds ``fmaxf`` from -FLT_MAX
over its 4-vectors t, t + 1024, ... then its tail elements (`SoftmaxLane_v1{vectors, tail, fold}`, a scan of
`SoftmaxStep_v1{fold}`), each warp's tree and the 32 warps' (`WarpReduceF32_v1`), then likewise the sum of ``expf(x - max)``,
then ``expf(x - max) / sum`` an element (`SoftmaxElement_v1`). Widths between are refused. Its gradient is `softmax_backward`;
the reference is `softmax_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, const_bits, mux, or_reduce
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean.mufu import mufu_ex2
from verity.circuits.ops.boolean.softmax import f32_gt
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry.boolean_moe import nv_expf_in, nv_expf_out
from operations.math.float import WarpReduceF32, fmaxf
from operations.sample import random as P

__all__ = ["WARP_MAX", "Softmax", "SoftmaxElement", "SoftmaxLane", "SoftmaxStep", "SoftmaxWarp", "add_f32", "lane_sums",
           "softmax_gates", "softmax_groups", "warp_lanes"]

BIT = BL.BIT
F32 = Array(32, BIT)
NEG_INF, QNAN = 0xFF800000, 0x7FC00000
#: the warp kernel's widest row
WARP_MAX = 2048


# --- the warp kernel: softmax_warp_forward ---------------------------------------------------------------------------------------

_WARP_MAX = bind(WarpReduceF32, operation="max")
_WARP_SUM = bind(WarpReduceF32, operation="add")


def add_f32(C, a, b):
    return fp.f32_add(C, a, b, nan_word=fp.F32_NAN_PTX)


def _warp_expf(C, x):
    f, L = nv_expf_in(C, x)
    return nv_expf_out(C, mufu_ex2(C, f), L)


def warp_lanes(xs, pad):
    """A row of N in a warp of min(P, 32) lanes, P the least power of two >= N: lane l holds x_{l + i lanes}, ``pad`` past N."""
    p = 1 << (len(xs) - 1).bit_length()
    ws = min(p, 32)
    return [[xs[l + i * ws] if l + i * ws < len(xs) else const_bits(pad, 32) for i in range(p // ws)] for l in range(ws)]


def _tree_sum(C, s):
    """The butterfly's sum, as lane 0 makes it: lane l's word and lane l + h's, h = lanes / 2 .. 1."""
    while len(s) > 1:
        h = len(s) // 2
        s = [add_f32(C, s[l], s[l + h]) for l in range(h)]
    return s[0]


def lane_sums(C, lanes):
    sums = []
    for e in lanes:
        s = fp.f32_const(0)
        for v in e:
            s = add_f32(C, s, v)
        sums.append(s)
    return _tree_sum(C, sums)


def softmax_gates(C, xs):
    """`softmax_warp_forward`: each lane's max folds ``m > e ? m : e`` from its first element, the xor butterfly ``a < b ? b :
    a`` with a its own, so each lane keeps its own max; e = expf(x - m); the sums from +0 per lane, then the butterfly; out
    ``sum == 0 ? qNaN : e / sum``."""
    el = warp_lanes(xs, NEG_INF)
    m = []
    for e in el:
        v = e[0]
        for x in e[1:]:
            v = mux(C, f32_gt(C, v, x)[0], v, x)
        m.append(v)
    off = len(m) // 2
    while off:
        m = [mux(C, f32_gt(C, m[l ^ off], m[l])[0], m[l ^ off], m[l]) for l in range(len(m))]
        off //= 2
    ex = [[_warp_expf(C, add_f32(C, x, fp.f32_neg(m[l]))) for x in e] for l, e in enumerate(el)]
    total = lane_sums(C, ex)
    zero = NOT(or_reduce(C, total[:31]))
    ws = len(el)
    return [mux(C, zero, const_bits(QNAN, 32), fp.f32_div(C, ex[j % ws][j // ws], total, nan_word=fp.F32_NAN_PTX))
            for j in range(len(xs))]



def _warp_signature(S):
    if isinstance(S.width, bool) or not isinstance(S.width, int) or not 1 <= S.width <= WARP_MAX:
        raise ValueError(f"SoftmaxWarp: width in [1, {WARP_MAX}], not {S.width!r}")
    return (("x", Array(S.width, F32)),), Array(S.width, F32)


SoftmaxWarp = EW.specialized("SoftmaxWarp", 1, ("width",), lambda S: lambda C, *xs: softmax_gates(C, xs), _warp_signature,
                             doc="torch's softmax_warp_forward on an f32 row: " + softmax_gates.__doc__)


# --- the block kernel: cunn_SoftMaxForward<4> ------------------------------------------------------------------------------------

LOWEST = 0xFF7FFFFF
THREADS, VECTOR = 1024, 4
SPAN = VECTOR * THREADS
SOFTMAX_MIN = 12256
_L = F32.leaves
_TORCH = ("model-untested: read from torch v2.15.0's SoftMax.cu (cunn_SoftMaxForward<4>) and block_reduce.cuh; held word for "
          "word to `stochastic_reference`")


def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=fp.F32_NAN_PTX)


def _expf(C, x):
    from op_circuits.registry.torch_attention import nv_expf

    return nv_expf(C, x)


def _step(C, S, acc, x, *mx):
    if S.fold == "max":
        acc = fmaxf(C, acc, x)
    else:
        acc = _add(C, acc, _expf(C, _add(C, x, fp.f32_neg(mx[0]))))
    return [acc, acc]


def _step_signature(S):
    if S.fold not in ("max", "sum"):
        raise ValueError(f"SoftmaxStep: fold is max or sum, not {S.fold!r}")
    return ((("acc", F32), ("x", F32)) + ((("max", F32),) if S.fold == "sum" else ())), Tuple(F32, F32)


SoftmaxStep = part("SoftmaxStep", ("fold",), _step_signature, _step,
                   "One element of a thread's fold: fmaxf(acc, x), or acc + expf(x - max) (FADD, libdevice expf, FADD); twice.",
                   conformance=_TORCH)
SoftmaxElement = part("SoftmaxElement", (), lambda S: ((("x", F32), ("max", F32), ("sum", F32)), F32),
                      lambda C, S, x, mx, s: fp.f32_div(C, _expf(C, _add(C, x, fp.f32_neg(mx))), s, nan_word=fp.F32_NAN_PTX),
                      "The epilogue on one element: expf(x - max) / sum (div.rn.f32).", conformance=_TORCH)


def _lane_signature(S):
    if S.fold not in ("max", "sum") or not (1 <= S.vectors and 0 <= S.tail <= VECTOR):
        raise ValueError(f"SoftmaxLane: fold max or sum, vectors >= 1, tail 0..4 (got {S.fold!r}, {S.vectors}, {S.tail})")
    ins = (("x", Array(S.vectors, Array(VECTOR, F32))),) + ((("tail", Array(S.tail, F32)),) if S.tail else ())
    return ins + ((("max", F32),) if S.fold == "sum" else ()), F32


def _softmax_lane(B, S, *w):
    xs = w if S.fold == "max" else w[:-1]
    row = Coll(Array(S.vectors * VECTOR + S.tail, F32), concat([c.refs for c in xs]))
    start = P._thread_words(B, [LOWEST if S.fold == "max" else 0])[0]
    step = bind(SoftmaxStep, fold=S.fold)
    if S.fold == "max":
        return B.scan(step, start, xs=(row,))[0]
    return B.scan(step, start, xs=(row,), shared=(w[-1],))[0]


SoftmaxLane = CompositeDefinition("SoftmaxLane", 1, ("vectors", "tail", "fold"), _lane_signature, _softmax_lane,
                                  doc="One thread's fold over its 4-vectors then its tail elements, in order: a scan of "
                                      "SoftmaxStep_v1 from -FLT_MAX (max) or +0 (sum).", conformance=_TORCH)


def softmax_groups(width: int) -> list[tuple[int, int, int]]:
    """The threads by their tail: (first thread, threads, tail elements each)."""
    last = width % SPAN
    tail, r = -(-last // THREADS), last % THREADS
    return [(0, THREADS, tail)] if r == 0 else [(0, r, tail), (r, THREADS - r, tail - 1)]


def _views(width: int, x: Coll, t0: int, n: int, tail: int) -> list[Coll]:
    vectors = width // SPAN
    vec = Coll(Array(vectors, Array(n, Array(VECTOR, F32))),
               strided_view(x, _L * VECTOR * t0, _L * VECTOR * n, _L * SPAN, 1, _L * VECTOR * n * vectors))
    if not tail:
        return [vec]
    return [vec, Coll(Array(tail, Array(n, F32)), strided_view(x, _L * (vectors * SPAN + t0), _L * n, _L * THREADS, 1, _L * n * tail))]


def _block(B, S, x):
    """Each thread's max (`SoftmaxLane_v1`), the warps' trees, each thread's sum, the trees, then `SoftmaxElement_v1`."""
    
    vectors = S.width // SPAN
    groups = [(_views(S.width, x, t0, n, tail), tail) for t0, n, tail in softmax_groups(S.width)]

    def block(tree, lanes):
        v = Coll(Array(32, Array(32, F32)), concat([c.refs for c in lanes]))
        return B.call(tree, B.batch(tree, v, axes=(0,)))

    m = [B.batch(bind(SoftmaxLane, vectors=vectors, tail=t, fold="max"), *v, axes=(1,) * len(v)) for v, t in groups]
    mx = block(_WARP_MAX, m)
    s = [B.batch(bind(SoftmaxLane, vectors=vectors, tail=t, fold="sum"), *v, mx, axes=(1,) * len(v) + (None,)) for v, t in groups]
    return B.batch(SoftmaxElement, x, mx, block(_WARP_SUM, s), axes=(0, None, None))


# --- the operation ------------------------------------------------------------------------------------------------------------

def _signature(S):
    w = S.width
    if isinstance(w, bool) or not isinstance(w, int) or not (1 <= w <= WARP_MAX or (SOFTMAX_MIN <= w <= 1 << 30 and w % VECTOR == 0)):
        raise ValueError(f"Softmax: width in [1, {WARP_MAX}] (the warp kernel) or in [{SOFTMAX_MIN}, 2^30], a multiple of 4 (the "
                         f"block kernel), not {w!r}")
    return (("logits", Array(w, F32)),), Array(w, F32)


def _softmax(B, S, x):
    """`SoftmaxWarp_v1` up to `WARP_MAX`, else the block kernel: each thread's max (`SoftmaxLane_v1`), the warps' trees, each
    thread's sum, the trees, then `SoftmaxElement_v1`."""
    if S.width <= WARP_MAX:
        return B.call(bind(SoftmaxWarp, width=S.width), x)
    return _block(B, S, x)


Softmax = CompositeDefinition("Softmax", 1, ("width",), _signature, _softmax, doc=_softmax.__doc__, conformance=_TORCH)
