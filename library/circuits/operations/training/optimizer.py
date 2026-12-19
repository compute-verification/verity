"""The optimizer step of training and its gradient-norm clip, on f32 optimizer state and bf16 gradients, as torch's CUDA foreach
kernels compute them; every f32 NaN result is the GPU's 0x7FFFFFFF and every rounding to bf16 F2FP's (NaN 0x7FFF); nothing
is flushed.

    AdamWStep_v1{width, contraction, copy}  (parameter, gradient, first_moment, second_moment: width f32, scalars: 7 f32)
                                            -> (width f32, width f32, width f32[, width bf16])
    AdamWStepScalars_v1                     (learning_rate, beta1, beta2, eps, weight_decay: f64, step: f32)
                                            -> (7 f32, f32, bit)
    SgdStep_v1{width, contraction}          (parameter, gradient: width f32, alpha: f32) -> width f32
    SgdStepScalar_v1                        (learning_rate: f64) -> (f32, bit)
    GradientNormClip_v1{widths}             (gradients: one bf16 tensor per width, max_norm: f64) -> (bf16, the clipped tensors)

**AdamW.** ``torch.optim.AdamW(foreach=True)``'s step (not capturable, fused, amsgrad or maximize) on one run of ``width``
elements of one tensor, each line one foreach kernel:

1. ``p1 = RN(p * a)``                                       ``_foreach_mul_(params, 1 - lr * weight_decay)``
2. ``m1 = lerp(m, g, w)``, ``d = RN(g - m)``:               ``_foreach_lerp_(exp_avgs, grads, 1 - beta1)``
   ``|w| < 0.5 ? m + w * d : g - d * RN(1 - w)``
3. ``v1 = RN(v * b2)``                                      ``_foreach_mul_(exp_avg_sqs, beta2)``
4. ``v2 = c2 == 1 ? fma(g, g, v1) : fma(c2, RN(g * g), v1)``  ``_foreach_addcmul_(exp_avg_sqs, grads, grads, 1 - beta2)``
5. ``dd = RN(RN(sqrt.rn(v2) / s2) + e)``                    ``_foreach_sqrt``, ``_foreach_div_``, ``_foreach_add_(.., eps)``
6. ``p2 = fma(st, RN(m1 / dd), p1)``                        ``_foreach_addcdiv_(params, exp_avgs, denom, step_size)``

-> (p2, m1, v2), with ``copy`` "bf16" also ``bf16_rn(p2)`` (``param.copy_(master)``). ``contraction`` is step 2's, the one
nvcc chooses: "fma" reads its branches as ``fma(w, d, m)`` and ``fma(-d, RN(1 - w), g)``, "mul_add" as ``RN(m + RN(w * d))``
and ``RN(g - RN(d * RN(1 - w)))``. Steps 4 and 6 are explicit ``std::fma``. Step 1 always multiplies: at weight decay 0
the scalars give a = 1.0, and ``RN(p * 1) = p`` but for a NaN, which step 6 makes 0x7FFFFFFF either way.

``scalars`` is (a, w, b2, c2, s2, e, st) = (f32(1 - lr * weight_decay), f32(1 - beta1), f32(beta2), f32(1 - beta2),
f32((1 - beta2 ** t) ** 0.5), f32(eps), f32((lr / (1 - beta1 ** t)) * -1)), the kernels' ``Scalar::to<float>()`` of the host's
Python floats, which `AdamWStepScalars_v1` computes once a step in CPython's f64 arithmetic (glibc's ``pow``): t = RN(step + 1)
in f32, ``1 - beta ** t`` for each beta (`AdamWStepScalarsBiasCorrection_v1`), ``bc2 ** 0.5`` (`PowHalfF64_v1`), and the seven
words (`AdamWStepScalarsWords_v1`); its bit is the conjunction of what would make torch or CPython raise instead.

**SGD.** ``torch.optim.SGD(foreach=True)`` at momentum 0 and weight decay 0: ``p + alpha * g``, ``alpha = f32(-lr)``
(`SgdStepScalar_v1`), "fma" one FFMA, "mul_add" ``RN(p + RN(alpha * g))``.

**The clip.** ``clip_grad_norm_(params, max_norm, foreach=True)`` on bf16 gradients of the sizes ``widths``: each tensor's
``_foreach_norm`` (`GradientNormClipTensor_v1`), ``linalg.vector_norm`` of their stack (`GradientNormClipTotal_v1`), the
coefficient (`GradientNormClipCoefficient_v1`) and ``_foreach_mul_`` by it (`Pointwise_v1`). A tensor's norm cuts it into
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
"""
from __future__ import annotations

from typing import Any, Callable

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, OR, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.sqrt import f32_sqrt_rn
from verity.circuits.refs import Coll, array_of, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple, Type

from op_circuits.registry import host_f64 as H
from op_circuits.registry.torch_loss import WarpReduceSum
from operations.math.libdevice import PowHalfF64, SqrtF32ToBf16
from operations.pointwise import Pointwise

__all__ = ["AdamWStep", "AdamWStepScalars", "AdamWStepScalarsBiasCorrection", "AdamWStepScalarsWords", "CONTRACTIONS",
           "GradientNormClip", "GradientNormClipCoefficient", "GradientNormClipSquares",
           "GradientNormClipTensor", "GradientNormClipTensorSum", "GradientNormClipThread", "GradientNormClipTile",
           "GradientNormClipTotal", "SCALARS", "SgdStep", "SgdStepScalar", "launch", "total_slots"]

BIT = BL.BIT
F32 = Array(32, BIT)
F64 = Array(64, BIT)
BF16 = Array(16, BIT)
NAN = fp.F32_NAN_PTX
BF16_NAN = W.BF16_NAN_F2FP
F32_ONE, BF16_ONE = 0x3F800000, 0x3F80
HALF = 0x3F000000
HALF64 = 0x3FE0000000000000
#: f32(1e-6), the clip's ``total_norm + 1e-6``
EPS_1E6 = 0x358637BD
#: the order of `AdamWStep_v1`'s scalars
SCALARS = ("a", "w", "b2", "c2", "s2", "e", "st")
CONTRACTIONS = ("fma", "mul_add")
COPIES = (None, "bf16")
TILE, THREADS, ACCUMULATORS, WARP = 65536, 512, 4, 32
LANES = THREADS * ACCUMULATORS
#: the most norms the total reduces in one CTA
TOTAL_MAX = 255 * THREADS
#: the most elements one accumulator of the total takes: 64 vectors' and a tail element
SQUARES_MAX = 65
WIDTH_MAX = 1 << 31
TILES_MAX = WIDTH_MAX // TILE


# --- the AdamW and SGD steps -----------------------------------------------------------------------------------------------

def _eq(C, x, value: int):
    return and_reduce(C, [b if (value >> i) & 1 else NOT(b) for i, b in enumerate(x)])


def lerp(C, m, g, w, contraction: str):
    """Lerp.h's ``lerp(m, g, w)`` in f32: ``|w| < 0.5 ? m + w (g - m) : g - (g - m)(1 - w)``."""
    d = fp.f32_sub(C, g, m, nan_word=NAN)
    _, small = sub(C, list(w[:31]), const_bits(HALF, 31), 31)
    om = fp.f32_sub(C, fp.f32_const(F32_ONE), w, nan_word=NAN)
    if contraction == "fma":
        # one FFMA either way, its operands chosen by the branch: (w, d, m) or (-d, 1 - w, g)
        x = mux(C, small, list(w), fp.f32_neg(d))
        y = mux(C, small, d, om)
        z = mux(C, small, list(m), list(g))
        return fp.f32_fma(C, x, y, z, nan_word=NAN)
    lo = fp.f32_add(C, m, fp.f32_mul(C, w, d, nan_word=NAN), nan_word=NAN)
    hi = fp.f32_sub(C, g, fp.f32_mul(C, d, om, nan_word=NAN), nan_word=NAN)
    return mux(C, small, lo, hi)


def adamw_element(C, p, g, m, v, k, contraction: str):
    """One element's (p2, m1, v2), k the scalars in `SCALARS` order."""
    a, w, b2, c2, s2, e, st = k
    p1 = fp.f32_mul(C, p, a, nan_word=NAN)
    m1 = lerp(C, m, g, w, contraction)
    v1 = fp.f32_mul(C, v, b2, nan_word=NAN)
    one = _eq(C, c2, F32_ONE)
    gg = fp.f32_mul(C, g, g, nan_word=NAN)
    v2 = fp.f32_fma(C, mux(C, one, list(g), list(c2)), mux(C, one, list(g), gg), v1, nan_word=NAN)
    r = fp.f32_div(C, f32_sqrt_rn(C, v2), s2, nan_word=NAN)
    dd = fp.f32_add(C, r, e, nan_word=NAN)
    q = fp.f32_div(C, m1, dd, nan_word=NAN)
    p2 = fp.f32_fma(C, st, q, p1, nan_word=NAN)
    return p2, m1, v2


def sgd_element(C, p, g, alpha, contraction: str):
    if contraction == "fma":
        return fp.f32_fma(C, alpha, g, p, nan_word=NAN)
    return fp.f32_add(C, p, fp.f32_mul(C, alpha, g, nan_word=NAN), nan_word=NAN)


def _width(S: Any, k: str = "width", lo: int = 1, hi: int = WIDTH_MAX) -> int:
    v = getattr(S, k)
    if r := _refusal(k, v, lo, hi):
        raise ValueError(r)
    return v


def _contraction(S: Any) -> str:
    if S.contraction not in CONTRACTIONS:
        raise ValueError(f"contraction is one of {CONTRACTIONS}, not {S.contraction!r}")
    return S.contraction


def _adamw_build(S: Any):
    n, contraction, copy = _width(S), _contraction(S), S.copy

    def build(C, *e):
        p, g, m, v, k = e[:n], e[n:2 * n], e[2 * n:3 * n], e[3 * n:4 * n], e[4 * n:]
        outs = [adamw_element(C, *row, k, contraction) for row in zip(p, g, m, v, strict=True)]
        res = [o[0] for o in outs] + [o[1] for o in outs] + [o[2] for o in outs]
        if copy == "bf16":
            res += [fp.f32_to_bf16(C, o[0], BF16_NAN) for o in outs]
        return res
    return build


def _adamw_signature(S: Any):
    n = _width(S)
    _contraction(S)
    if S.copy not in COPIES:
        raise ValueError(f"copy is one of {COPIES}, not {S.copy!r}")
    row = Array(n, F32)
    outs = (row, row, row) + ((Array(n, BF16),) if S.copy == "bf16" else ())
    return ((("parameter", row), ("gradient", row), ("first_moment", row), ("second_moment", row),
             ("scalars", Array(len(SCALARS), F32))), Tuple(*outs))


def _sgd_build(S: Any):
    n, contraction = _width(S), _contraction(S)
    return lambda C, *e: [sgd_element(C, p, g, e[2 * n], contraction) for p, g in zip(e[:n], e[n:2 * n], strict=True)]


def _sgd_signature(S: Any):
    _contraction(S)
    row = Array(_width(S), F32)
    return (("parameter", row), ("gradient", row), ("alpha", F32)), row


AdamWStep = specialized(
    "AdamWStep", 1, ("width", "contraction", "copy"), _adamw_build, _adamw_signature,
    doc="AdamW(foreach=True)'s step of width f32 elements: p1 = RN(p a); m1 = lerp(m, g, w), contracted as contraction says; "
        "v2 = fma(c2, RN(g g), RN(v b2)), fma(g, g, ..) at c2 = 1; p2 = fma(st, RN(m1 / RN(RN(sqrt.rn(v2) / s2) + e)), p1) "
        "-> (p2, m1, v2[, bf16_rn(p2) with copy 'bf16'])")
SgdStep = specialized(
    "SgdStep", 1, ("width", "contraction"), _sgd_build, _sgd_signature,
    doc="SGD(foreach=True)'s step of width f32 elements at momentum and weight decay 0: p + alpha g, fma(alpha, g, p) at "
        "contraction 'fma', RN(p + RN(alpha g)) at 'mul_add'")


# --- the steps' host scalars -----------------------------------------------------------------------------------------------

def _nonneg(C, x):
    """Python's ``0.0 <= x`` for an f64 word."""
    X = H.unpack(C, x)
    return C.AND(NOT(X.nan), OR(C, NOT(X.s), X.zero))


def _beta_ok(C, b):
    """AdamW's ``0.0 <= beta < 1.0``."""
    return C.AND(H.u_less(C, b[:63], H.F64_ONE), OR(C, NOT(b[63]), H.unpack(C, b).zero))


def _whole(C, t):
    """The f32 word t is a finite integer of at least 1."""
    e = t[23:31]
    amt, below = sub(C, e, const_bits(127, 8), 8)
    frac = fp.shl(C, list(t[:23]), amt)
    return and_reduce(C, [NOT(t[31]), NOT(below), NOT(and_reduce(C, e)), NOT(or_reduce(C, frac))])


def _one_minus_pow(C, beta, y):
    """``1 - beta ** y`` for 0 <= beta < 1 and y >= 1: 1 at beta zero or subnormal and where glibc's main path finds the power
    below e^-512."""
    p, big = H.pow_main(C, beta, y)
    one = OR(C, NOT(H.unpack(C, beta).e_nz), big)
    return mux(C, one, H.c64(H.F64_ONE), H.f64_sub(C, H.c64(H.F64_ONE), p))


def bias_corrections(C, b1, b2, step):
    """``(bc1, bc2, t, ok)``: t = RN(step + 1), ``1 - beta ** float(t)`` for each beta, ``ok`` both betas in [0, 1) and t a
    finite integer of at least 1."""
    t = fp.f32_add(C, step, fp.f32_const(F32_ONE))
    y = H.f32_to_f64(C, t)
    ok = and_reduce(C, [_beta_ok(C, b1), _beta_ok(C, b2), _whole(C, t)])
    return _one_minus_pow(C, b1, y), _one_minus_pow(C, b2, y), t, ok


def scalar_words(C, lr, b1, b2, eps, wd, bc1, s2, ok1, ok2):
    """``(k, ok)``: the seven f32 words in `SCALARS` order, and ``ok1 & ok2`` with AdamW's ``0 <= lr, eps, weight_decay``,
    ``bc1 != 0`` and no cast past FLT_MAX (``c10::checked_convert``)."""
    one = H.c64(H.F64_ONE)
    wd0 = H.unpack(C, wd).zero
    vals = [H.f64_sub(C, one, H.f64_mul(C, lr, wd)), H.f64_sub(C, one, b1), b2, H.f64_sub(C, one, b2), s2, eps,
            H.f64_neg(H.f64_div(C, lr, bc1))]
    words, refused = zip(*(H.f64_to_f32(C, v) for v in vals))
    k = [mux(C, wd0, fp.f32_const(F32_ONE), words[0])] + list(words[1:])
    refused = [C.AND(NOT(wd0), refused[0])] + list(refused[1:])
    ok = and_reduce(C, [ok1, ok2, _nonneg(C, lr), _nonneg(C, eps), _nonneg(C, wd), NOT(H.unpack(C, bc1).zero)]
                    + [NOT(r) for r in refused])
    return k, ok


def sgd_scalar(C, lr):
    """``(f32(-lr), ok)``: ``ok`` is SGD's ``not lr < 0.0`` and the cast not refused."""
    X = H.unpack(C, lr)
    alpha, refused = H.f64_to_f32(C, H.f64_neg(lr))
    return alpha, C.AND(NOT(C.AND(X.s, NOT(OR(C, X.zero, X.nan)))), NOT(refused))


K = Array(len(SCALARS), F32)

AdamWStepScalarsBiasCorrection = definition(
    "AdamWStepScalarsBiasCorrection", 1,
    lambda C, b1, b2, step: (lambda r: [r[0], r[1], r[2], [r[3]]])(bias_corrections(C, b1, b2, step)),
    (("beta1", F64), ("beta2", F64), ("step", F32)), Tuple(F64, F64, F32, BIT),
    doc="t = RN(step + 1) (f32) and (1 - beta1 ** t, 1 - beta2 ** t) with CPython's ** (glibc pow, FMA variant); ok = "
        "0 <= betas < 1 and t a finite integer >= 1")
AdamWStepScalarsWords = definition(
    "AdamWStepScalarsWords", 1,
    lambda C, lr, b1, b2, eps, wd, bc1, s2, ok1, ok2: (lambda r: [*r[0], [r[1]]])(
        scalar_words(C, lr, b1, b2, eps, wd, bc1, s2, ok1[0], ok2[0])),
    (("learning_rate", F64), ("beta1", F64), ("beta2", F64), ("eps", F64), ("weight_decay", F64), ("bias_correction1", F64),
     ("bias_correction2_root", F64), ("bias_ok", BIT), ("root_ok", BIT)), Tuple(K, BIT),
    doc="Scalar::to<float> of (1 - lr wd, or 1.0 at wd = 0; 1 - beta1; beta2; 1 - beta2; the root; eps; (lr / bc1) * -1); "
        "ok = both oks, 0 <= lr, eps, wd, bc1 != 0 and no cast refused")
SgdStepScalar = definition(
    "SgdStepScalar", 1, lambda C, lr: (lambda r: [r[0], [r[1]]])(sgd_scalar(C, lr)), (("learning_rate", F64),),
    Tuple(F32, BIT), doc="SGD's alpha Scalar::to<float>(-lr); ok = not lr < 0 and the cast not refused")


def _scalars_signature(S: Any):
    return ((("learning_rate", F64), ("beta1", F64), ("beta2", F64), ("eps", F64), ("weight_decay", F64), ("step", F32)),
            Tuple(K, F32, BIT))


def _scalars(B, S, lr, beta1, beta2, eps, wd, step):
    """`AdamWStepScalarsBiasCorrection_v1`, `PowHalfF64_v1` of bc2, `AdamWStepScalarsWords_v1` -> (the scalars, the
    incremented step, ok)."""
    bc = B.call(AdamWStepScalarsBiasCorrection, beta1, beta2, step)
    s2 = B.call(bind(PowHalfF64, routine="glibc"), bc[1])
    out = B.call(AdamWStepScalarsWords, lr, beta1, beta2, eps, wd, bc[0], s2[0], bc[3], s2[1])
    return tuple_of(out[0], bc[2], out[1])


AdamWStepScalars = CompositeDefinition("AdamWStepScalars", 1, (), _scalars_signature, _scalars, doc=_scalars.__doc__,
                                       conformance="exact-model-tested")


# --- the gradient-norm clip ------------------------------------------------------------------------------------------------

def _refusal(k: str, v: Any, lo: int, hi: int) -> str | None:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        return f"{k} = {v!r} is outside {lo}..{hi}, the range of the kernel this is"
    return None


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
        sums.append(B.batch(WarpReduceSum, v[:WARP * full].reshape(Array(full, Array(WARP, F32))), axes=(0,)))
    if part:
        sums.append(B.call(WarpReduceSum, _pad(B, v[WARP * full:], WARP)).reshape(Array(1, F32)))
    return B.call(WarpReduceSum, _pad(B, Coll(Array(full + bool(part), F32), concat([s.refs for s in sums])), WARP))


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
        return B.call(WarpReduceSum, _pad(B, v, WARP))
    m = n // WARP
    g = v.reshape(Array(m, Array(WARP, F32)))
    groups = Coll(Array(WARP, Array(WARP, F32)), concat([_pad(B, g.take(1, i), WARP).refs for i in range(WARP)]))
    return B.call(WarpReduceSum, B.batch(WarpReduceSum, groups, axes=(0,)))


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


# --- the launch rule -------------------------------------------------------------------------------------------------------

#: the elements of one `AdamWStep_v1` or `SgdStep_v1` block: a run of one tensor
STEP_WIDTH = 64


def launch(operation: str, widths: tuple[int, ...], *, dtype: str, device: str = "cuda", foreach: bool | None = True,
           fused: bool | None = None, capturable: bool = False, amsgrad: bool = False, maximize: bool = False,
           differentiable: bool = False, momentum: float = 0.0, weight_decay: float = 0.0, copy_dtype: str | None = None,
           ) -> list[tuple[Any, dict]]:
    """The Definitions and statics of one traced optimizer call, in the order the step calls them: ``operation`` is
    "torch.optim.AdamW", "torch.optim.SGD" or "torch.nn.utils.clip_grad_norm_", ``widths`` the numel of each parameter's
    tensor, ``dtype`` its gradients' and state's dtype ("float32" for the optimizers, "bfloat16" for the clip), ``copy_dtype``
    the dtype of a parameter the step's result is copied into (``param.copy_(master)``), the rest the call's flags. A call
    these Definitions are not refuses (``ValueError``) naming what differs."""
    if device != "cuda":
        raise ValueError(f"{operation} on {device!r}: these are torch's CUDA foreach kernels")
    if not foreach or fused:
        raise ValueError(f"{operation} with foreach={foreach}, fused={fused}: these are the foreach kernels")
    if operation == "torch.nn.utils.clip_grad_norm_":
        if dtype != "bfloat16":
            raise ValueError(f"clip_grad_norm_ of {dtype} gradients: the clip is bf16's")
        return [(GradientNormClip, dict(widths=tuple(widths)))]
    flags = dict(capturable=capturable, amsgrad=amsgrad, maximize=maximize, differentiable=differentiable)
    if on := [k for k, v in flags.items() if v]:
        raise ValueError(f"{operation} with {', '.join(on)}: not this step")
    if dtype != "float32":
        raise ValueError(f"{operation} on {dtype} state: the step is f32's")
    if bad := [n for n in widths if n % STEP_WIDTH]:
        raise ValueError(f"{operation}: tensors of {bad} elements are no multiple of {STEP_WIDTH}, one block's run")
    # nvcc contracts by default (-fmad=true): the lerp's and SGD's multiply-adds are FFMAs
    contraction = "fma"
    if operation == "torch.optim.AdamW":
        if copy_dtype not in (None, "bfloat16"):
            raise ValueError(f"AdamW copied into a {copy_dtype} parameter: the copy is bf16's")
        copy = "bf16" if copy_dtype == "bfloat16" else None
        return [(AdamWStepScalars, {}), (AdamWStep, dict(width=STEP_WIDTH, contraction=contraction, copy=copy))]
    if operation == "torch.optim.SGD":
        if momentum or weight_decay or copy_dtype is not None:
            raise ValueError(f"SGD with momentum {momentum}, weight decay {weight_decay}, copy {copy_dtype}: the step is "
                             "momentum 0, weight decay 0, no copy")
        return [(SgdStepScalar, {}), (SgdStep, dict(width=STEP_WIDTH, contraction=contraction))]
    raise ValueError(f"no optimizer {operation!r}: torch.optim.AdamW, torch.optim.SGD, torch.nn.utils.clip_grad_norm_")
