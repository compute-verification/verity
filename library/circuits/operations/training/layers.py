"""A transformer layer's training kernels as torch's CUDA kernels compute them in bf16 with f32 opmath: layer norm, the RMS
norm's forward with the values its backward reads and its two gradients, the rotary embedding's forward and gradient, and
SiLU's gradient.

    LayerNorm_v1{width}                      (x, weight, bias: width bf16, eps: f32) -> width bf16
    RmsNormForward_v1{width, lanes}          (x, weight: width bf16, eps: f32) -> (y, normed: width bf16, rstd: f32)
    RmsNormBackward_v1{width, lanes}         (gradient, x, weight: width bf16, rstd: f32) -> width bf16
    RmsNormWeightGradient_v1{rows, blocks}   (gradient, normed: rows bf16) -> bf16
    RotaryEmbeddingForward_v1{width}         (x, cos_sin: width bf16) -> width bf16
    RotaryEmbeddingBackward_v1{width}        (gradient, cos_sin: width bf16) -> width bf16
    SiluBackward_v1{width, math}             (gradient, x: width bf16) -> width bf16

`LayerNorm_v1` is one row of `vectorized_layer_norm_kernel<bf16, float>`: each of 128 threads folds its four-wide vectors
into a Welford triple, the warps combine by ``shfl_down`` at 16 .. 1, then warps 2 and 3 into 0 and 1, then 1 into 0;
``rstd = rsqrt.approx(var + eps)`` and ``y = bf16(fma(f32(weight), rstd * (x - mean), f32(bias)))``. The counts are static, so
every ``1 / count`` is an exact f32 constant.

`RmsNormForward_v1` is one token of ``w * (x.float() * rsqrt(x.float().pow(2).mean(-1) + eps)).to(bf16)``, each step one ATen
kernel: the sum of squares in `Reduce.cuh`'s float4 order at ``lanes`` threads (`RmsNormForwardVariance_v1`, with the mean's
factor RN(1 / width) and the add of eps), ``rsqrt.approx``, then ``normed = bf16(f32(x) * rstd)`` and ``y = bf16(f32(weight) *
f32(normed))`` (`RmsNormForwardOutput_v1`). ``normed`` and ``rstd`` are what the gradients read. `RmsNormBackward_v1` is the
input's gradient through that chain's autograd, `RmsNormWeightGradient_v1` one column of the weight's: the M products
``bf16(gradient * normed)`` summed by `Reduce.cuh` over the slow dimension at ``blocks`` CTAs a column.

`RotaryEmbeddingForward_v1` is HF's ``q * cos + rotate_half(q) * sin`` on one head, each product a bf16 multiply and the sum a
bf16 add; `RotaryEmbeddingBackward_v1` its gradient, -0 sums as +0. `SiluBackward_v1` is `silu_backward_kernel`'s
``s = 1 / (1 + expf(-x))``, ``gradient * s * (1 + x * (1 - s))``, expf `__nv_expf` around MUFU.EX2 (`SiluBackwardReduction_v1`,
then `SiluBackwardOutput_v1`); ``math`` "fma" reads ``1 + x * (1 - s)`` as one FFMA, "mul_add" as an FMUL then an FADD.

SiLU's forward is `GatedActivation_v1{activation="silu", routine="cuda_expf", gated=False}`, and F.linear's three products
(the forward, the input's gradient and the weight's) are `Matmul_v1` rows: `launch` binds each. Every NaN of an f32 step is
0x7FFFFFFF and of a bf16 one 0x7FFF. The reference is `layers_reference`.
"""
from __future__ import annotations

from math import prod
from typing import Any, Sequence

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry import torch_attention as TA
from op_circuits.registry import torch_train as TT
from op_circuits.registry.boolean_moe import nv_expf_in

__all__ = ["LayerNorm", "RmsNormBackward", "RmsNormForward", "RmsNormForwardOutput", "RmsNormForwardVariance",
           "RmsNormWeightGradient", "RotaryEmbeddingBackward", "RotaryEmbeddingForward", "SiluBackward", "SiluBackwardOutput",
           "SiluBackwardReduction", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
BYTE = Array(8, BL.BIT)
NAN = fp.F32_NAN_PTX
BF16_NAN = 0x7FFF
WARP = 32
MATHS = ("fma", "mul_add")


def _count(name: str, v: Any, least: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise ValueError(f"{name} is an int, at least {least}, not {v!r}")
    return v


# --- layer norm ------------------------------------------------------------------------------------------------------------

#: elements a vector load reads, and the kernel's warps of 32 threads
VECTOR, WARPS = 4, 4
THREADS = WARP * WARPS


def _p() -> dict[str, Any]:
    from op_circuits.registry import prims as P
    from op_circuits.registry.b1 import ZERO32

    return {k: boolean_version(v) for k, v in dict(cvt=P.Bf16ToF32, fma=P.F32Fma, mul=P.F32Mul, add=P.F32Add, div=P.F32Div,
                                                    rsqrt=P.RsqrtApprox, store=P.F2fpBf16, zero=ZERO32).items()}


def _constant(B, x: float) -> Coll:
    from op_circuits.registry.b1 import f32c

    return B.call(boolean_version(f32c(float(np.float32(x)))))


class _Welford:
    __slots__ = ("mean", "sigma2", "count")

    def __init__(self, mean, sigma2, count: int) -> None:
        self.mean, self.sigma2, self.count = mean, sigma2, count


def _sub(B, p, a, b):
    """``a - b`` as fma(b, -1, a): one rounding, FADD's word."""
    return B.call(p["fma"], b, _constant(B, -1.0), a)


def _online(B, p, st: _Welford, v) -> _Welford:
    count = st.count + 1
    rcp = _constant(B, np.float32(1.0) / np.float32(count))
    delta = _sub(B, p, v, st.mean)
    mean = B.call(p["fma"], delta, rcp, st.mean)
    return _Welford(mean, B.call(p["fma"], delta, _sub(B, p, v, mean), st.sigma2), count)


def _combine(B, p, zero, b: _Welford, a: _Welford) -> _Welford:
    """``cuWelfordCombine(b, a)``, the kernel's own operand first; ``nA * mA + nB * mB`` is fma(nA, mA, nB * mB) and the
    variance's last product is fused into its add, as nvcc contracts them."""
    count = a.count + b.count
    if count == 0:
        return _Welford(zero, zero, 0)
    coef = np.float32(1.0) / np.float32(count)
    na, nb = _constant(B, np.float32(a.count) * coef), _constant(B, np.float32(b.count) * coef)
    delta = _sub(B, p, b.mean, a.mean)
    mean = B.call(p["fma"], na, a.mean, B.call(p["mul"], nb, b.mean))
    s = B.call(p["add"], a.sigma2, b.sigma2)
    ddc = B.call(p["mul"], B.call(p["mul"], delta, delta), _constant(B, a.count))
    return _Welford(mean, B.call(p["fma"], ddc, nb, s), count)


def _layer_norm_signature(S):
    if _count("width", S.width) % VECTOR:
        raise ValueError(f"LayerNorm: width {S.width} is not whole {VECTOR}-wide vectors")
    row = Array(S.width, BF16)
    return (("x", row), ("weight", row), ("bias", row), ("eps", F32)), row


def _layer_norm(B, S, x, weight, bias, eps):
    """Each thread's Welford fold, the warps' and the block's combines, ``rsqrt.approx(var + eps)``, then each output word."""
    p, N = _p(), S.width
    xf = B.batch(p["cvt"], x, axes=(0,))
    zero = B.call(p["zero"])
    threads = []
    for t in range(THREADS):
        st = _Welford(zero, zero, 0)
        for i in range(t, N // VECTOR, THREADS):
            for j in range(VECTOR):
                st = _online(B, p, st, xf[VECTOR * i + j])
        threads.append(st)
    warps = []
    for w in range(WARPS):
        lanes = threads[WARP * w:WARP * (w + 1)]
        for offset in (16, 8, 4, 2, 1):
            lanes = [_combine(B, p, zero, lanes[i], lanes[i + offset]) if i + offset < WARP else lanes[i] for i in range(WARP)]
        warps.append(lanes[0])
    top = _combine(B, p, zero, _combine(B, p, zero, warps[0], warps[2]), _combine(B, p, zero, warps[1], warps[3]))
    var = B.call(p["div"], top.sigma2, _constant(B, N))
    rstd = B.call(p["rsqrt"], B.call(p["add"], var, eps))
    wf = B.batch(p["cvt"], weight, axes=(0,))
    bf = B.batch(p["cvt"], bias, axes=(0,))
    outs = [B.call(p["store"], B.call(p["fma"], wf[j], B.call(p["mul"], rstd, _sub(B, p, xf[j], top.mean)), bf[j]))
            for j in range(N)]
    return Coll(Array(N, BF16), concat([o.refs for o in outs]))


LayerNorm = CompositeDefinition("LayerNorm", 1, ("width",), _layer_norm_signature, _layer_norm, doc=_layer_norm.__doc__,
                                conformance="exact-model-tested")


# --- RMS norm --------------------------------------------------------------------------------------------------------------

def _lanes(S) -> int:
    H, lanes = _count("width", S.width), _count("lanes", S.lanes)
    if H < 128 or H % 4:
        raise ValueError(f"RmsNorm: width {H}: Reduce.cuh vectorizes along input only from 128 inputs in whole float4s")
    if lanes > WARP or lanes & (lanes - 1):
        raise ValueError(f"RmsNorm: lanes is a power of two up to {WARP}, not {lanes}")
    return lanes


def _variance(C, x, eps, lanes: int):
    x32 = [fp.bf16_to_f32(v) for v in x]
    s = TT.row_sum(C, [fp.f32_mul(C, a, a, nan_word=NAN) for a in x32], lanes)
    mean = fp.f32_mul(C, s, fp.f32_const(TT.mean_factor(len(x))), nan_word=NAN)
    return fp.f32_add(C, mean, list(eps), nan_word=NAN)


def _variance_signature(S):
    _lanes(S)
    return (("x", Array(S.width, BF16)), ("eps", F32)), F32


RmsNormForwardVariance = specialized(
    "RmsNormForwardVariance", 1, ("width", "lanes"),
    lambda S: lambda C, *e: [_variance(C, e[:S.width], e[S.width], _lanes(S))], _variance_signature,
    doc="RN(RN(sum RN(f32(x)^2) * RN(1 / width)) + eps), the sum in Reduce.cuh's float4 order at lanes threads")


def _output_signature(S):
    row = Array(_count("width", S.width), BF16)
    return (("x", row), ("weight", row), ("rstd", F32)), Tuple(row, row)


RmsNormForwardOutput = specialized(
    "RmsNormForwardOutput", 1, ("width",), lambda S: lambda C, *e: TT.rmsnorm_out(C, e[:S.width], e[S.width:2 * S.width],
                                                                                    e[2 * S.width]),
    _output_signature, doc="(y, normed): normed = bf16(RN(f32(x) * rstd)), y = bf16(RN(f32(weight) * f32(normed)))")


def _forward_signature(S):
    _lanes(S)
    row = Array(S.width, BF16)
    return (("x", row), ("weight", row), ("eps", F32)), Tuple(row, row, F32)


def _forward(B, S, x, weight, eps):
    """`RmsNormForwardVariance_v1`, ``rsqrt.approx``, then `RmsNormForwardOutput_v1`; (y, normed, rstd)."""
    rstd = B.call(MU.RsqrtApprox, B.call(bind(RmsNormForwardVariance, width=S.width, lanes=S.lanes), x, eps))
    o = B.call(bind(RmsNormForwardOutput, width=S.width), x, weight, rstd)
    return tuple_of(o[0], o[1], rstd)


RmsNormForward = CompositeDefinition("RmsNormForward", 1, ("width", "lanes"), _forward_signature, _forward,
                                     doc=_forward.__doc__, conformance="exact-model-tested")


def _backward_signature(S):
    _lanes(S)
    row = Array(S.width, BF16)
    return (("gradient", row), ("x", row), ("weight", row), ("rstd", F32)), row


RmsNormBackward = specialized(
    "RmsNormBackward", 1, ("width", "lanes"),
    lambda S: lambda C, *e: TT.rmsnorm_backward(C, e[:S.width], e[S.width:2 * S.width], e[2 * S.width:3 * S.width],
                                                e[3 * S.width], _lanes(S)),
    _backward_signature,
    doc="g = f32(bf16(gradient * weight)); bf16(RN(g rstd) + RN(RN(RN(RN(gr -0.5) RN(RN(rstd rstd) rstd)) f32(1/width)) "
        "RN(2 f32(x)))), gr = sum RN(g f32(x)) in Reduce.cuh's float4 order at lanes threads")


def _weight_signature(S):
    _count("blocks", S.blocks)
    if _count("rows", S.rows) < 64:
        raise ValueError(f"RmsNormWeightGradient: {S.rows} rows: below 64 rows each warp sums its own columns")
    col = Array(S.rows, BF16)
    return (("gradient", col), ("normed", col)), BF16


def _weight_build(S):
    def build(C, *e):
        p = [fp.bf16_to_f32(fp.f32_to_bf16(C, fp.f32_mul(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b), nan_word=NAN), BF16_NAN))
             for a, b in zip(e[:S.rows], e[S.rows:], strict=True)]
        return fp.f32_to_bf16(C, TT.column_sum(C, p, S.blocks), BF16_NAN)
    return build


RmsNormWeightGradient = specialized(
    "RmsNormWeightGradient", 1, ("rows", "blocks"), _weight_build, _weight_signature,
    doc="one column: bf16(sum f32(bf16(gradient * normed))) over rows tokens, Reduce.cuh's column order at blocks CTAs")


# --- the rotary embedding ----------------------------------------------------------------------------------------------------

def _rope_signature(first: str):
    def signature(S):
        if _count("width", S.width, 2) % 2:
            raise ValueError(f"RotaryEmbedding: the head width {S.width} is even")
        row = Array(S.width, BF16)
        return ((first, row), ("cos_sin", row)), row
    return signature


RotaryEmbeddingForward = specialized(
    "RotaryEmbeddingForward", 1, ("width",), lambda S: lambda C, *w: TA.rope_hf(C, w[:S.width], w[S.width:]),
    _rope_signature("x"), doc="bf16(f32(bf16(x_j c_j)) + f32(bf16(r_j s_j))), r = cat(-x2, x1)")
RotaryEmbeddingBackward = specialized(
    "RotaryEmbeddingBackward", 1, ("width",), lambda S: lambda C, *w: TA.rope_hf_backward(C, w[:S.width], w[S.width:]),
    _rope_signature("gradient"), doc="bf16(gradient * cos) plus rotate_half's transpose of bf16(gradient * sin), -0 as +0")


# --- SiLU's gradient ---------------------------------------------------------------------------------------------------------

def _reduction_signature(S):
    n = _count("width", S.width)
    return (("x", Array(n, BF16)),), Tuple(Array(n, F32), Array(n, BYTE))


def _reduction(S):
    def build(C, *x):
        fl = [nv_expf_in(C, fp.f32_neg(fp.bf16_to_f32(v))) for v in x]
        return [f for f, _ in fl] + [s for _, s in fl]
    return build


SiluBackwardReduction = specialized(
    "SiluBackwardReduction", 1, ("width",), _reduction, _reduction_signature,
    doc="expf(-f32(x))'s argument reduction up to its MUFU.EX2: the ex2 operands, then the scale bytes")


def _math(S) -> bool:
    if S.math not in MATHS:
        raise ValueError(f"SiluBackward: math is one of {MATHS}, not {S.math!r}")
    return S.math == "fma"


def _silu_output_signature(S):
    n = _count("width", S.width)
    _math(S)
    row = Array(n, BF16)
    return (("gradient", row), ("x", row), ("exponent", Array(n, F32)), ("scale", Array(n, BYTE))), row


SiluBackwardOutput = specialized(
    "SiluBackwardOutput", 1, ("width", "math"),
    lambda S: lambda C, *a: [TT.silu_backward_out(C, a[i], a[S.width + i], a[2 * S.width + i], a[3 * S.width + i], _math(S))
                             for i in range(S.width)],
    _silu_output_signature, doc="s = RN(1 / RN(1 + e 2^(scale - 127))), bf16(RN(RN(gradient s) (1 + x RN(1 - s))))")


def _silu_signature(S):
    _math(S)
    row = Array(_count("width", S.width), BF16)
    return (("gradient", row), ("x", row)), row


def _silu_backward(B, S, gradient, x):
    """`SiluBackwardReduction_v1` of x, MUFU.EX2 on each operand, then `SiluBackwardOutput_v1`."""
    fl = B.call(bind(SiluBackwardReduction, width=S.width), x)
    e = B.batch(MU.MufuEx2Ftz, fl[0], axes=(0,))
    return B.call(bind(SiluBackwardOutput, width=S.width, math=S.math), gradient, x, e, fl[1])


SiluBackward = CompositeDefinition("SiluBackward", 1, ("width", "math"), _silu_signature, _silu_backward,
                                   doc=_silu_backward.__doc__, conformance="exact-model-tested")


# --- the launch rule -----------------------------------------------------------------------------------------------------------

def _last_pow2(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def reduce_lanes(width: int, rows: int) -> int:
    """`Reduce.cuh`'s block width for an f32 sum over the contiguous last dimension of ``rows`` rows of ``width``: the
    lanes of one row; refuses a launch that reduces through shared memory or splits a row across warps."""
    if width < 128 or width % 4:
        raise ValueError(f"launch: width {width}: Reduce.cuh vectorizes along input only from 128 inputs in whole float4s")
    cap = 512
    d0, d1 = min(_last_pow2(width // 4), cap), min(_last_pow2(rows), cap)
    height = min(d1, cap // min(d0, WARP))
    lanes = min(d0, cap // height)
    if lanes > WARP:
        raise ValueError(f"launch: width {width} at {rows} rows: a row of {lanes} threads reduces through shared memory first")
    if -(-width // lanes) >= min(height * 16, 256):
        raise ValueError(f"launch: width {width} at {rows} rows: the row is split across warps")
    return lanes


def column_blocks(rows: int, width: int, multiprocessors: int, threads: int) -> int:
    """CTAs a column of `Reduce.cuh`'s sum over ``rows`` of a (rows, width) bf16 tensor (vectorized along output, a 32 x 4
    block) on a device of ``multiprocessors`` with ``threads`` each; refuses a count the device's grid sets."""
    if width < 128 or width % 4:
        raise ValueError(f"launch: width {width}: Reduce.cuh vectorizes along output only from 128 columns in fours")
    if rows < 64:
        raise ValueError(f"launch: {rows} rows: below 64 rows each warp sums its own columns")
    per_thread = -(-rows // 4)
    if per_thread < 256:
        return 1
    by_grid = -(-(multiprocessors * (threads // 128)) // -(-(width // 4) // WARP))
    by_rows = -(-per_thread // 16)
    if by_grid < by_rows:
        raise ValueError(f"launch: {rows} rows of {width}: the CTA count is the device's grid ({by_grid}), not the rows'")
    return max(by_rows, -(-per_thread // 256))


#: F.linear's product by the layouts of its mm's operands, as autograd lays them out: x @ W^T, dY @ W, dY^T @ X
LINEAR_ROLES = {("row", "col"): "fwd", ("row", "row"): "dX", ("col", "row"): "dW"}
_LINEAR_DIMS = {"fwd": lambda m, k, n: (m, k, n), "dX": lambda m, k, n: (m, n, k), "dW": lambda m, k, n: (k, n, m)}


def _matmul(shapes, layouts, cc) -> tuple[Any, dict]:
    from op_circuits.registry import cublas_bf16 as CB

    from operations.linear import matmul as MM

    (m, k), (_, n) = shapes
    role = LINEAR_ROLES.get(tuple(layouts))
    if role is None:
        raise ValueError(f"launch: mm operand layouts {tuple(layouts)} are none of F.linear's products ({LINEAR_ROLES})")
    if tuple(cc) != CB.TRAIN_CC:
        raise ValueError(f"launch: cc {tuple(cc)} has no captured cuBLAS routes (only {CB.TRAIN_CC})")
    route = CB.train_route(role, *_LINEAR_DIMS[role](m, k, n))
    return MM.Matmul, MM.launch_statics(route, depth=k, width=n, step=CB.TRAIN_DOT, output="bf16")


def launch(operation: str, shapes: Sequence[Sequence[int]], dtypes: Sequence[str], *, layouts: Sequence[str] = (),
           cc: Sequence[int] = (), multiprocessors: int = 0, threads: int = 0) -> tuple[Any, dict]:
    """The Definition and statics a traced training operation binds, from its operands' ``shapes`` and ``dtypes`` (bf16
    only), the mm's operand ``layouts`` ("row" or "col") and the device's compute capability ``cc``, ``multiprocessors``
    and ``threads`` a multiprocessor. A product over rows binds one row; the caller batches it.

        "aten.native_layer_norm"   (x, weight, bias)       LayerNorm_v1
        "rms_norm"                 (x, weight)             RmsNormForward_v1
        "rms_norm_backward"        (gradient, x, weight)   RmsNormBackward_v1
        "rms_norm_weight_backward" (gradient, normed)      RmsNormWeightGradient_v1, both (rows, width)
        "rotary_embedding"         (x, cos_sin)            RotaryEmbeddingForward_v1 (and its "_backward")
        "aten.silu"                (x,)                    GatedActivation_v1
        "aten.silu_backward"       (gradient, x)           SiluBackward_v1 (FFMA)
        "aten.mm"                  (a, b)                  Matmul_v1 of each of a's rows: F.linear's forward or gradients"""
    shapes = [tuple(int(d) for d in s) for s in shapes]
    if any(d != "bf16" for d in dtypes) or not shapes:
        raise ValueError(f"launch: {operation} on {tuple(dtypes)}: only bf16 operands have Definitions")
    width, rows = shapes[0][-1], prod(shapes[0][:-1])
    if operation == "aten.native_layer_norm":
        if len(shapes) != 3 or shapes[1] != (width,) or shapes[2] != (width,):
            raise ValueError(f"launch: layer norm takes x, weight and bias over the last dimension, not {shapes}")
        if width % VECTOR or width > 1 << 24:
            raise ValueError(f"launch: layer norm of width {width} is not the vectorized kernel's")
        return LayerNorm, {"width": width}
    if operation in ("rms_norm", "rms_norm_backward"):
        f = RmsNormForward if operation == "rms_norm" else RmsNormBackward
        return f, {"width": width, "lanes": reduce_lanes(width, rows)}
    if operation == "rms_norm_weight_backward":
        if not multiprocessors or not threads:
            raise ValueError("launch: the weight's gradient needs the device's multiprocessors and threads")
        return RmsNormWeightGradient, {"rows": rows, "blocks": column_blocks(rows, width, multiprocessors, threads)}
    if operation in ("rotary_embedding", "rotary_embedding_backward"):
        f = RotaryEmbeddingForward if operation == "rotary_embedding" else RotaryEmbeddingBackward
        return f, {"width": width}
    if operation == "aten.silu":
        from operations.activation import gated

        return gated.GatedActivation, {"width": width, "activation": "silu", "routine": "cuda_expf", "gated": False,
                                       "quantization": None}
    if operation == "aten.silu_backward":
        return SiluBackward, {"width": width, "math": "fma"}
    if operation == "aten.mm":
        return _matmul(shapes, layouts, cc)
    raise ValueError(f"launch: no training Definition of {operation!r}")
