"""The rotary position embedding of each head of a row by one cache row ``cos_sin = [cos[0:width/2] | sin[0:width/2]]``.

    RotaryEmbedding_v1{heads, width, pairing, routine, norm}
        norm None:  (x: heads x width bf16, cos_sin: width bf16) -> heads x width bf16
        norm (XBLOCK, R0_BLOCK, NUM_WARPS):
                       (x: heads x width bf16, weight: width bf16, eps: f32,
                        cos_sin: width bf16) -> heads x width bf16

``pairing`` pairs coordinate i with i + width/2 (``"halves"``) or 2i with 2i + 1 (``"interleaved"``). ``routine`` is the
kernel: ``"vllm"`` (`_C.rotary_embedding`, each output word one `RotaryEmbeddingElement_v1` traced from the f32 builders,
NaN 0x7FC0), ``"inductor"`` (the generated Triton kernel's conversions, FMUL, FFMA and `F2fpBf16` store, NaN 0x7FFF) or
``"aten"`` (torch's eager ``x * cos + rotate_half(x) * sin``, each product a bf16 multiply and the sum a bf16 add, NaN 0x7FFF:
`RotaryEmbeddingHeadBf16_v1`, whose gradient is `rope_backward`'s). Under ``norm`` the
inductor kernel first RMS-normalises each head by the launch's reduction layout and rotates the unrounded f32 result. Each head
is one `RotaryEmbeddingHead_v1`, the cache row shared. The reference is `rope_reference`.
"""
from __future__ import annotations

from types import SimpleNamespace

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import cast as BCAST
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean import scalar as BS
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.refs import Coll, array_of, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from operations.math.float import DivisionScaleF32
from operations.math.words import f32c

__all__ = ["PAIRINGS", "ROUTINES", "RotaryEmbedding", "RotaryEmbeddingElement", "RotaryEmbeddingHead", "RotaryEmbeddingHeadBf16",
           "bf16_add", "bf16_mul", "launch", "negate", "norm_layout"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
BF16_NAN = 0x7FC0

PAIRINGS = ("halves", "interleaved")
#: each routine and the pairings it rotates in
ROUTINES = {"vllm": ("halves", "interleaved"), "inductor": ("halves",), "aten": ("halves",)}
WARP = 32
#: bf16 columns a thread loads per chunk of the norm's reduction: one 4-, 8- or 16-byte vector
VECTORS = (2, 4, 8)


# --- vLLM's kernel: one output word -----------------------------------------------------------------------------------------

def _element_signature(S):
    if S.half not in ("first", "second"):
        raise ValueError(f"RotaryEmbeddingElement: half is 'first' or 'second', not {S.half!r}")
    return (("x", BF16), ("y", BF16), ("c", BF16), ("s", BF16)), BF16


def _element(C, S, x, y, c, s):
    """first: ``bf16_rn(RN32(x * c - RN32(y * s)))``; second: ``bf16_rn(RN32(y * c + RN32(x * s)))``; one FFMA rounding."""
    if S.half == "first":
        a, t = x, fp.f32_neg(fp.f32_mul(C, fp.bf16_to_f32(y), fp.bf16_to_f32(s)))
    else:
        a, t = y, fp.f32_mul(C, fp.bf16_to_f32(x), fp.bf16_to_f32(s))
    return fp.f32_to_bf16(C, fp.f32_fma(C, fp.bf16_to_f32(a), fp.bf16_to_f32(c), t), BF16_NAN)


RotaryEmbeddingElement = part("RotaryEmbeddingElement", ("half",), _element_signature, _element, _element.__doc__)


def _vllm_head(B, S, x, cos, sin):
    R = S.width // 2
    first, second = bind(RotaryEmbeddingElement, half="first"), bind(RotaryEmbeddingElement, half="second")
    if S.pairing == "halves":
        lo = B.batch(first, x[0:R], x[R:S.width], cos, sin, axes=(0, 0, 0, 0))
        hi = B.batch(second, x[0:R], x[R:S.width], cos, sin, axes=(0, 0, 0, 0))
        return Coll(Array(S.width, BF16), concat([lo.refs, hi.refs]))
    xe = Coll(Array(R, BF16), strided_view(x, 0, 16, 32, 1, 16 * R))
    xo = Coll(Array(R, BF16), strided_view(x, 16, 16, 32, 1, 16 * R))
    # nvcc contracts the odd output as x[2i] * sin + RN32(x[2i+1] * cos): the second half with its operands swapped
    lo = B.batch(first, xe, xo, cos, sin, axes=(0, 0, 0, 0))
    hi = B.batch(second, xo, xe, sin, cos, axes=(0, 0, 0, 0))
    return Coll(Array(S.width, BF16), concat([concat([lo[i].refs, hi[i].refs]) for i in range(R)]))


# --- the inductor kernel ------------------------------------------------------------------------------------------------------

def _constant(B, x: float):
    return B.call(boolean_version(f32c(x)))


def _inductor_rotate(B, D, lo, hi, cos, sin):
    """[bf16(fma(lo, cos, -(hi * sin))) | bf16(fma(hi, cos, lo * sin))] on f32 halves."""
    first = B.batch(EW.F32FmaV4, lo, cos, B.batch(BS.F32Neg, B.batch(EW.F32MulV4, hi, sin, axes=(0, 0)), axes=(0,)),
                    axes=(0, 0, 0))
    second = B.batch(EW.F32FmaV4, hi, cos, B.batch(EW.F32MulV4, lo, sin, axes=(0, 0)), axes=(0, 0, 0))
    return Coll(Array(D, BF16), concat([B.batch(BG.F2fpBf16, first, axes=(0,)).refs,
                                        B.batch(BG.F2fpBf16, second, axes=(0,)).refs]))


def norm_layout(D: int, XBLOCK: int, R0_BLOCK: int, NUM_WARPS: int) -> tuple[int, int, int]:
    """(threads per row, chunks per row, columns per thread per chunk) of the norm's reduction; refuses a launch that is not
    one vector (`VECTORS`) a thread over a power-of-two count of threads per row."""
    threads = WARP * NUM_WARPS // XBLOCK if XBLOCK >= 1 and NUM_WARPS >= 1 and WARP * NUM_WARPS % XBLOCK == 0 else 0
    vector = R0_BLOCK // threads if threads >= 1 and R0_BLOCK % threads == 0 else 0
    if threads < 1 or threads & (threads - 1) or vector not in VECTORS or D < 1 or D % vector:
        raise ValueError(f"RotaryEmbedding: width={D} XBLOCK={XBLOCK} R0_BLOCK={R0_BLOCK} NUM_WARPS={NUM_WARPS} is not one "
                         f"chunk of {'/'.join(map(str, VECTORS))} columns per thread over a power-of-two count of threads per "
                         "row")
    return threads, -(-D // R0_BLOCK), vector


def _lane0(B, vals):
    while len(vals) > 1:
        o = len(vals) // 2
        vals = [B.call(EW.F32AddV4, vals[i], vals[i + o]) for i in range(o)]
    return vals[0]


def _rstd(B, S, r, eps):
    """``rsqrt.approx(sum(r^2) / width + eps)``, the sum in the launch's order: FFMA per column slot over the chunks, the slots
    of a thread added in order, then an xor butterfly within each warp and across warps."""
    D, (XBLOCK, R0_BLOCK, NUM_WARPS) = S.width, S.norm
    tpr, chunks, vec = norm_layout(D, XBLOCK, R0_BLOCK, NUM_WARPS)
    zero = _constant(B, 0.0)
    acc = []
    for c in range(R0_BLOCK):
        a = zero
        for k in range(chunks):
            j = k * R0_BLOCK + c
            if j < D:
                a = B.call(EW.F32FmaV4, r[j], r[j], a)
        acc.append(a)
    threads = []
    for t in range(tpr):
        s = acc[vec * t]
        for x in acc[vec * t + 1:vec * t + vec]:
            s = B.call(EW.F32AddV4, s, x)
        threads.append(s)
    lanes = min(tpr, WARP)
    total = _lane0(B, [_lane0(B, threads[i:i + lanes]) for i in range(0, tpr, lanes)])
    nf = _constant(B, float(D))
    mean = B.call(EW.F32MulV4, B.call(DivisionScaleF32, total, nf), B.call(MU.DivFullRcp, nf))
    return B.call(MU.RsqrtApprox, B.call(EW.F32AddV4, mean, eps))


def _inductor_head(B, S, x, cos, sin, weight=None, eps=None):
    R, D = S.width // 2, S.width
    if S.norm is None:
        lo, hi = (B.batch(BCAST.Bf16ToF32, a, axes=(0,)) for a in (x[0:R], x[R:D]))
    else:
        xf = B.batch(BCAST.Bf16ToF32, x, axes=(0,))
        r = [xf[j] for j in range(D)]
        rstd = _rstd(B, S, r, eps)
        wf = B.batch(BCAST.Bf16ToF32, weight, axes=(0,))
        y = B.batch(EW.F32MulV4, B.batch(EW.F32MulV4, array_of(r), rstd, axes=(0, None)), wf, axes=(0, 0))
        lo, hi = y[0:R], y[R:D]
    cos, sin = (B.batch(BCAST.Bf16ToF32, a, axes=(0,)) for a in (cos, sin))
    return _inductor_rotate(B, D, lo, hi, cos, sin)


# --- torch's eager rotation ---------------------------------------------------------------------------------------------------

def _bf16_signature(S):
    if not isinstance(S.width, int) or S.width < 2 or S.width % 2:
        raise ValueError(f"RotaryEmbeddingHeadBf16: the head width {S.width} is even and positive")
    row = Array(S.width, BF16)
    return (("x", row), ("cos_sin", row)), row


def bf16_mul(C, a, b):
    """aten's bf16 multiply: the widened words' f32 product rounded to bf16, NaN 0x7FFF."""
    return fp.f32_to_bf16(C, fp.f32_mul(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b), nan_word=fp.F32_NAN_PTX), W.BF16_NAN_F2FP)


def bf16_add(C, a, b):
    """aten's bf16 add: the widened words' f32 sum rounded to bf16, NaN 0x7FFF."""
    return fp.f32_to_bf16(C, fp.f32_add(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b), nan_word=fp.F32_NAN_PTX), W.BF16_NAN_F2FP)


def negate(w):
    return list(w[:15]) + [NOT(w[15])]


def _bf16_head(C, x, cos_sin):
    R = len(x) // 2
    cos, sin = cos_sin[:R], cos_sin[R:]
    return [bf16_add(C, bf16_mul(C, v, cos[j % R]), bf16_mul(C, negate(x[j + R]) if j < R else x[j - R], sin[j % R]))
            for j, v in enumerate(x)]


RotaryEmbeddingHeadBf16 = EW.specialized(
    "RotaryEmbeddingHeadBf16", 1, ("width",), lambda S: lambda C, *w: _bf16_head(C, w[:S.width], w[S.width:]), _bf16_signature,
    doc="bf16(f32(bf16(x_j c_j)) + f32(bf16(r_j s_j))), r = cat(-x2, x1); NaN 0x7FFF")


# --- the operation ------------------------------------------------------------------------------------------------------------

def _check(S) -> None:
    if S.pairing not in PAIRINGS or S.routine not in ROUTINES or S.pairing not in ROUTINES[S.routine]:
        raise ValueError(f"RotaryEmbedding: no {S.pairing!r} rotation by {S.routine!r} (routines and pairings: {ROUTINES})")
    if not (S.width > 0 and S.width % 2 == 0):
        raise ValueError(f"RotaryEmbedding: the head width {S.width} is even and positive")
    if S.norm is not None:
        if S.routine != "inductor" or len(S.norm) != 3:
            raise ValueError(f"RotaryEmbedding: norm is the inductor kernel's (XBLOCK, R0_BLOCK, NUM_WARPS), not {S.norm!r}"
                             f" under {S.routine!r}")
        norm_layout(S.width, *S.norm)


def _head_signature(S):
    _check(S)
    row = Array(S.width, BF16)
    if S.norm is None:
        return (("x", row), ("cos_sin", row)), row
    return (("x", row), ("weight", row), ("eps", F32), ("cos_sin", row)), row


def _head(B, S, x, *rest):
    """One head: `RotaryEmbeddingElement_v1` per output word under vllm, the inductor kernel's steps under inductor."""
    cos_sin = rest[-1]
    cos, sin = cos_sin[0:S.width // 2], cos_sin[S.width // 2:S.width]
    if S.routine == "vllm":
        return _vllm_head(B, S, x, cos, sin)
    if S.routine == "aten":
        return B.call(bind(RotaryEmbeddingHeadBf16, width=S.width), x, cos_sin)
    return _inductor_head(B, S, x, cos, sin, *rest[:-1])


RotaryEmbeddingHead = CompositeDefinition("RotaryEmbeddingHead", 1, ("width", "pairing", "routine", "norm"), _head_signature,
                                          _head,
                                          doc=_head.__doc__, conformance="exact-model-tested")


def _signature(S):
    if S.heads < 1:
        raise ValueError(f"RotaryEmbedding: {S.heads} heads")
    (x, *rest), row = _head_signature(S)
    return (("x", Array(S.heads, x[1])), *rest), Array(S.heads, row)


def _body(B, S, x, *rest):
    """`RotaryEmbeddingHead_v1` on each head; the weight, eps and cache row shared."""
    head = bind(RotaryEmbeddingHead, width=S.width, pairing=S.pairing, routine=S.routine, norm=S.norm)
    return B.batch(head, x, *rest, axes=(0,) + (None,) * len(rest))


RotaryEmbedding = CompositeDefinition("RotaryEmbedding", 1, ("heads", "width", "pairing", "routine", "norm"), _signature, _body,
                                      doc=_body.__doc__, conformance="exact-model-tested")


def launch(*, routine: str, heads: int, head_dim: int, rotary_dim: int, is_neox: bool,
           norm: tuple[int, int, int] | None = None) -> dict:
    """`RotaryEmbedding_v1`'s statics for one launch: ``routine`` the kernel (`ROUTINES`), ``heads`` the heads a row rotates by
    one cache row, ``is_neox`` the kernel's flag for pairing halves, ``norm`` the fused q/k norm's (XBLOCK, R0_BLOCK,
    NUM_WARPS). Refuses a
    partial rotation (``rotary_dim`` < ``head_dim``): the caller hands the rotated columns as the head."""
    if rotary_dim != head_dim:
        raise ValueError(f"RotaryEmbedding: a rotation of {rotary_dim} of {head_dim} dimensions; hand the rotated columns as "
                         "the head")
    S = dict(heads=heads, width=head_dim, pairing="halves" if is_neox else "interleaved", routine=routine,
             norm=None if norm is None else tuple(norm))
    _check(SimpleNamespace(**S))
    return S
