"""The rotary position embedding of each head of a row by one cache row ``cos_sin = [cos[0:D/2] | sin[0:D/2]]``.

    RotaryEmbedding_v1{NH, D, STYLE, IMPL, QK_NORM}
        QK_NORM None:  (x: NH x D bf16, cos_sin: D bf16) -> NH x D bf16
        QK_NORM (XBLOCK, R0_BLOCK, NUM_WARPS):
                       (x: NH x D bf16, weight: D bf16, eps: f32, cos_sin: D bf16) -> NH x D bf16

``STYLE`` pairs coordinate i with i + D/2 (``"neox"``) or 2i with 2i + 1 (``"gptj"``). ``IMPL`` is the kernel: ``"vllm"``
(`_C.rotary_embedding`, each output word one `RotaryEmbeddingElement_v1` traced from the f32 builders, NaN 0x7FC0) or
``"inductor"`` (the generated Triton kernel's conversions, FMUL, FFMA and `F2fpBf16` store, NaN 0x7FFF). Under ``QK_NORM`` the
inductor kernel first RMS-normalises each head by the launch's reduction layout and rotates the unrounded f32 result. Each head
is one `RotaryEmbeddingHead_v1`, the cache row shared. The reference is `rope_reference`.
"""
from __future__ import annotations

from types import SimpleNamespace

from verity.circuits import boolean as BL
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.refs import Coll, array_of, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array

__all__ = ["IMPLS", "RotaryEmbedding", "RotaryEmbeddingElement", "RotaryEmbeddingHead", "STYLES", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
BF16_NAN = 0x7FC0

STYLES = ("neox", "gptj")
#: each kernel and the styles it rotates in
IMPLS = {"vllm": ("neox", "gptj"), "inductor": ("neox",)}
WARP = 32


# --- vLLM's kernel: one output word -----------------------------------------------------------------------------------------

def _element_signature(S):
    if S.HALF not in ("first", "second"):
        raise ValueError(f"RotaryEmbeddingElement: HALF is 'first' or 'second', not {S.HALF!r}")
    return (("x", BF16), ("y", BF16), ("c", BF16), ("s", BF16)), BF16


def _element(C, S, x, y, c, s):
    """first: ``bf16_rn(RN32(x * c - RN32(y * s)))``; second: ``bf16_rn(RN32(y * c + RN32(x * s)))``; one FFMA rounding."""
    if S.HALF == "first":
        a, t = x, fp.f32_neg(fp.f32_mul(C, fp.bf16_to_f32(y), fp.bf16_to_f32(s)))
    else:
        a, t = y, fp.f32_mul(C, fp.bf16_to_f32(x), fp.bf16_to_f32(s))
    return fp.f32_to_bf16(C, fp.f32_fma(C, fp.bf16_to_f32(a), fp.bf16_to_f32(c), t), BF16_NAN)


RotaryEmbeddingElement = part("RotaryEmbeddingElement", ("HALF",), _element_signature, _element, _element.__doc__)


def _vllm_head(B, S, x, cos, sin):
    R = S.D // 2
    first, second = bind(RotaryEmbeddingElement, HALF="first"), bind(RotaryEmbeddingElement, HALF="second")
    if S.STYLE == "neox":
        lo = B.batch(first, x[0:R], x[R:S.D], cos, sin, axes=(0, 0, 0, 0))
        hi = B.batch(second, x[0:R], x[R:S.D], cos, sin, axes=(0, 0, 0, 0))
        return Coll(Array(S.D, BF16), concat([lo.refs, hi.refs]))
    xe = Coll(Array(R, BF16), strided_view(x, 0, 16, 32, 1, 16 * R))
    xo = Coll(Array(R, BF16), strided_view(x, 16, 16, 32, 1, 16 * R))
    # nvcc contracts the odd output as x[2i] * sin + RN32(x[2i+1] * cos): the second half with its operands swapped
    lo = B.batch(first, xe, xo, cos, sin, axes=(0, 0, 0, 0))
    hi = B.batch(second, xo, xe, sin, cos, axes=(0, 0, 0, 0))
    return Coll(Array(S.D, BF16), concat([concat([lo[i].refs, hi[i].refs]) for i in range(R)]))


# --- the inductor kernel ------------------------------------------------------------------------------------------------------

def _p():
    """The scalar Definitions the inductor kernel's PTX names, the math family's."""
    from op_circuits.registry import prims as P
    from verity.circuits.ops.prims import ZERO32
    from verity.circuits.ops.scalar import F32Neg

    V = boolean_version
    return dict(cvt=V(P.Bf16ToF32), mul=V(P.F32MulV2), fma=V(P.F32FmaV2), add=V(P.F32AddV2), neg=V(F32Neg),
                store=V(P.F2fpBf16), div_a=V(P.DivFullScaleAV2), rcp=V(P.DivFullRcp), rsqrt=V(P.RsqrtApprox),
                zero=V(ZERO32))


def _f32_constant(x: float):
    from op_circuits.registry.b1 import f32c

    return boolean_version(f32c(x))


def _inductor_rotate(B, D, lo, hi, cos, sin):
    """[bf16(fma(lo, cos, -(hi * sin))) | bf16(fma(hi, cos, lo * sin))] on f32 halves."""
    p = _p()
    first = B.batch(p["fma"], lo, cos, B.batch(p["neg"], B.batch(p["mul"], hi, sin, axes=(0, 0)), axes=(0,)), axes=(0, 0, 0))
    second = B.batch(p["fma"], hi, cos, B.batch(p["mul"], lo, sin, axes=(0, 0)), axes=(0, 0, 0))
    return Coll(Array(D, BF16), concat([B.batch(p["store"], first, axes=(0,)).refs,
                                        B.batch(p["store"], second, axes=(0,)).refs]))


def norm_layout(D: int, XBLOCK: int, R0_BLOCK: int, NUM_WARPS: int) -> tuple[int, int, int]:
    """(threads per row, chunks per row, columns per thread per chunk) of the norm's reduction; the reduction family's rule."""
    from op_circuits.registry.inductor import norm_layout as layout

    return layout(D, 1.0, XBLOCK, R0_BLOCK, NUM_WARPS)  # eps is a port here; the layout reads none


def _lane0(B, add, vals):
    while len(vals) > 1:
        o = len(vals) // 2
        vals = [B.call(add, vals[i], vals[i + o]) for i in range(o)]
    return vals[0]


def _rstd(B, S, r, eps):
    """``rsqrt.approx(sum(r^2) / D + eps)``, the sum in the launch's order: FFMA per column slot over the chunks, the slots of a
    thread added in order, then an xor butterfly within each warp and across warps."""
    p = _p()
    D, (XBLOCK, R0_BLOCK, NUM_WARPS) = S.D, S.QK_NORM
    tpr, chunks, vec = norm_layout(D, XBLOCK, R0_BLOCK, NUM_WARPS)
    zero = B.call(p["zero"])
    acc = []
    for c in range(R0_BLOCK):
        a = zero
        for k in range(chunks):
            j = k * R0_BLOCK + c
            if j < D:
                a = B.call(p["fma"], r[j], r[j], a)
        acc.append(a)
    threads = []
    for t in range(tpr):
        s = acc[vec * t]
        for x in acc[vec * t + 1:vec * t + vec]:
            s = B.call(p["add"], s, x)
        threads.append(s)
    lanes = min(tpr, WARP)
    total = _lane0(B, p["add"], [_lane0(B, p["add"], threads[i:i + lanes]) for i in range(0, tpr, lanes)])
    nf = B.call(_f32_constant(float(D)))
    mean = B.call(p["mul"], B.call(p["div_a"], total, nf), B.call(p["rcp"], nf))
    return B.call(p["rsqrt"], B.call(p["add"], mean, eps))


def _inductor_head(B, S, x, cos, sin, weight=None, eps=None):
    R, D = S.D // 2, S.D
    p = _p()
    if S.QK_NORM is None:
        lo, hi = (B.batch(p["cvt"], a, axes=(0,)) for a in (x[0:R], x[R:D]))
    else:
        xf = B.batch(p["cvt"], x, axes=(0,))
        r = [xf[j] for j in range(D)]
        rstd = _rstd(B, S, r, eps)
        wf = B.batch(p["cvt"], weight, axes=(0,))
        y = B.batch(p["mul"], B.batch(p["mul"], array_of(r), rstd, axes=(0, None)), wf, axes=(0, 0))
        lo, hi = y[0:R], y[R:D]
    cos, sin = (B.batch(p["cvt"], a, axes=(0,)) for a in (cos, sin))
    return _inductor_rotate(B, D, lo, hi, cos, sin)


# --- the operation ------------------------------------------------------------------------------------------------------------

def _check(S) -> None:
    if S.STYLE not in STYLES or S.IMPL not in IMPLS or S.STYLE not in IMPLS[S.IMPL]:
        raise ValueError(f"RotaryEmbedding: no {S.STYLE!r} rotation by {S.IMPL!r} (kernels and styles: {IMPLS})")
    if not (S.D > 0 and S.D % 2 == 0):
        raise ValueError(f"RotaryEmbedding: the head dim D={S.D} is even and positive")
    if S.QK_NORM is not None:
        if S.IMPL != "inductor" or len(S.QK_NORM) != 3:
            raise ValueError(f"RotaryEmbedding: QK_NORM is the inductor kernel's (XBLOCK, R0_BLOCK, NUM_WARPS), not {S.QK_NORM!r}"
                             f" under {S.IMPL!r}")
        norm_layout(S.D, *S.QK_NORM)


def _head_signature(S):
    _check(S)
    row = Array(S.D, BF16)
    if S.QK_NORM is None:
        return (("x", row), ("cos_sin", row)), row
    return (("x", row), ("weight", row), ("eps", F32), ("cos_sin", row)), row


def _head(B, S, x, *rest):
    """One head: `RotaryEmbeddingElement_v1` per output word under vllm, the inductor kernel's steps under inductor."""
    cos_sin = rest[-1]
    cos, sin = cos_sin[0:S.D // 2], cos_sin[S.D // 2:S.D]
    if S.IMPL == "vllm":
        return _vllm_head(B, S, x, cos, sin)
    return _inductor_head(B, S, x, cos, sin, *rest[:-1])


RotaryEmbeddingHead = CompositeDefinition("RotaryEmbeddingHead", 1, ("D", "STYLE", "IMPL", "QK_NORM"), _head_signature, _head,
                                          doc=_head.__doc__, conformance="exact-model-tested")


def _signature(S):
    if S.NH < 1:
        raise ValueError(f"RotaryEmbedding: NH={S.NH} heads")
    (x, *rest), row = _head_signature(S)
    return (("x", Array(S.NH, x[1])), *rest), Array(S.NH, row)


def _body(B, S, x, *rest):
    """`RotaryEmbeddingHead_v1` on each head; the weight, eps and cache row shared."""
    head = bind(RotaryEmbeddingHead, D=S.D, STYLE=S.STYLE, IMPL=S.IMPL, QK_NORM=S.QK_NORM)
    return B.batch(head, x, *rest, axes=(0,) + (None,) * len(rest))


RotaryEmbedding = CompositeDefinition("RotaryEmbedding", 1, ("NH", "D", "STYLE", "IMPL", "QK_NORM"), _signature, _body,
                                      doc=_body.__doc__, conformance="exact-model-tested")


def launch(*, impl: str, heads: int, head_dim: int, rotary_dim: int, is_neox: bool,
           norm: tuple[int, int, int] | None = None) -> dict:
    """`RotaryEmbedding_v1`'s statics for one launch: ``impl`` the kernel (`IMPLS`), ``heads`` the heads a row rotates by one
    cache row, ``is_neox`` the kernel's pairing flag, ``norm`` the fused q/k norm's (XBLOCK, R0_BLOCK, NUM_WARPS). Refuses a
    partial rotation (``rotary_dim`` < ``head_dim``): the caller hands the rotated columns as the head."""
    if rotary_dim != head_dim:
        raise ValueError(f"RotaryEmbedding: a rotation of {rotary_dim} of {head_dim} dimensions; hand the rotated columns as the head")
    S = dict(NH=heads, D=head_dim, STYLE="neox" if is_neox else "gptj", IMPL=impl, QK_NORM=None if norm is None else tuple(norm))
    _check(SimpleNamespace(**S))
    return S
