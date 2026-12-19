"""Layer norm of one bf16 row with a weight and a bias: ``y = bf16(weight * (x - mean) * rsqrt(var + eps) + bias)``.

    LayerNorm_v1{width}   (x, weight, bias: width bf16, eps: f32) -> width bf16

One row of `vectorized_layer_norm_kernel<bf16, float>`: each of 128 threads folds its four-wide vectors into a Welford triple,
the warps combine by ``shfl_down`` at 16 .. 1, then warps 2 and 3 into 0 and 1, then 1 into 0; ``rstd = rsqrt.approx(var +
eps)`` and ``y = bf16(fma(f32(weight), rstd * (x - mean), f32(bias)))``. The counts are static, so every ``1 / count`` is an
exact f32 constant. `launch` binds the statics; the reference is `layer_reference`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition
from verity.circuits.ops.boolean import cast as BCAST
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.refs import Coll, concat
from verity.circuits.types import Array

from operations.math.words import f32c

__all__ = ["LayerNorm", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
#: elements a vector load reads, a warp's threads, and the block's warps
VECTOR, WARP, WARPS = 4, 32, 4
THREADS = WARP * WARPS


def _constant(B, x: float) -> Coll:
    return B.call(boolean_version(f32c(float(np.float32(x)))))


class _Welford:
    __slots__ = ("mean", "sigma2", "count")

    def __init__(self, mean, sigma2, count: int) -> None:
        self.mean, self.sigma2, self.count = mean, sigma2, count


def _sub(B, a, b):
    """``a - b`` as fma(b, -1, a): one rounding, FADD's word."""
    return B.call(EW.F32Fma, b, _constant(B, -1.0), a)


def _online(B, st: _Welford, v) -> _Welford:
    count = st.count + 1
    rcp = _constant(B, np.float32(1.0) / np.float32(count))
    delta = _sub(B, v, st.mean)
    mean = B.call(EW.F32Fma, delta, rcp, st.mean)
    return _Welford(mean, B.call(EW.F32Fma, delta, _sub(B, v, mean), st.sigma2), count)


def _combine(B, zero, b: _Welford, a: _Welford) -> _Welford:
    """``cuWelfordCombine(b, a)``, the kernel's own operand first; ``nA * mA + nB * mB`` is fma(nA, mA, nB * mB) and the
    variance's last product is fused into its add, as nvcc contracts them."""
    count = a.count + b.count
    if count == 0:
        return _Welford(zero, zero, 0)
    coef = np.float32(1.0) / np.float32(count)
    na, nb = _constant(B, np.float32(a.count) * coef), _constant(B, np.float32(b.count) * coef)
    delta = _sub(B, b.mean, a.mean)
    mean = B.call(EW.F32Fma, na, a.mean, B.call(EW.F32Mul, nb, b.mean))
    s = B.call(EW.F32Add, a.sigma2, b.sigma2)
    ddc = B.call(EW.F32Mul, B.call(EW.F32Mul, delta, delta), _constant(B, a.count))
    return _Welford(mean, B.call(EW.F32Fma, ddc, nb, s), count)


def _signature(S):
    if isinstance(S.width, bool) or not isinstance(S.width, int) or S.width < VECTOR or S.width % VECTOR:
        raise ValueError(f"LayerNorm: width {S.width!r} is not whole {VECTOR}-wide vectors")
    row = Array(S.width, BF16)
    return (("x", row), ("weight", row), ("bias", row), ("eps", F32)), row


def _body(B, S, x, weight, bias, eps):
    """Each thread's Welford fold, the warps' and the block's combines, ``rsqrt.approx(var + eps)``, then each output word."""
    N = S.width
    xf = B.batch(BCAST.Bf16ToF32, x, axes=(0,))
    zero = _constant(B, 0.0)
    threads = []
    for t in range(THREADS):
        st = _Welford(zero, zero, 0)
        for i in range(t, N // VECTOR, THREADS):
            for j in range(VECTOR):
                st = _online(B, st, xf[VECTOR * i + j])
        threads.append(st)
    warps = []
    for w in range(WARPS):
        lanes = threads[WARP * w:WARP * (w + 1)]
        for offset in (16, 8, 4, 2, 1):
            lanes = [_combine(B, zero, lanes[i], lanes[i + offset]) if i + offset < WARP else lanes[i] for i in range(WARP)]
        warps.append(lanes[0])
    top = _combine(B, zero, _combine(B, zero, warps[0], warps[2]), _combine(B, zero, warps[1], warps[3]))
    var = B.call(EW.F32Div, top.sigma2, _constant(B, N))
    rstd = B.call(MU.RsqrtApprox, B.call(EW.F32Add, var, eps))
    wf = B.batch(BCAST.Bf16ToF32, weight, axes=(0,))
    bf = B.batch(BCAST.Bf16ToF32, bias, axes=(0,))
    outs = [B.call(BG.F2fpBf16, B.call(EW.F32Fma, wf[j], B.call(EW.F32Mul, rstd, _sub(B, xf[j], top.mean)), bf[j]))
            for j in range(N)]
    return Coll(Array(N, BF16), concat([o.refs for o in outs]))


LayerNorm = CompositeDefinition("LayerNorm", 1, ("width",), _signature, _body, doc=_body.__doc__,
                                conformance="exact-model-tested")


def launch(shapes: Sequence[Sequence[int]], dtypes: Sequence[str]) -> dict:
    """`LayerNorm_v1`'s statics for ``aten.native_layer_norm`` over the last dimension of x, from the shapes and dtypes of x,
    weight and bias: torch takes the vectorized kernel for bf16 rows of a multiple of 4 up to 2^24 words, and only that one
    has a Definition."""
    shapes = [tuple(int(d) for d in s) for s in shapes]
    if len(shapes) != 3 or any(d != "bf16" for d in dtypes):
        raise ValueError(f"LayerNorm: x, weight and bias in bf16, not {shapes} in {tuple(dtypes)}")
    width = shapes[0][-1]
    if shapes[1:] != [(width,), (width,)]:
        raise ValueError(f"LayerNorm: weight and bias span x's last dimension, not {shapes}")
    if width % VECTOR or width > 1 << 24:
        raise ValueError(f"LayerNorm: width {width} is not the vectorized kernel's")
    return {"width": width}
