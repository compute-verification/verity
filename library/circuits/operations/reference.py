"""The reference operations: each a torch CPU operation as explicit f32 dataflow over the reference words, whose evaluator is its
definition (no GPU computes them). Arithmetic is f32; a ``format`` rounding (``bf16``: RNE, NaN 0x7FC0) falls exactly where torch
materialises a tensor of that format, and with ``format="f32"`` it is the identity. Every reduction is sequential, ascending,
from +0. The numpy reference is `reference_numpy`.

    ReferenceDot_v1{depth}                                     (x, weight: depth f32) -> f32
    ReferenceLinear_v1{depth, width, format, bias}             (x, weight: width x depth, [bias: width]) -> width
    ReferencePointwise_v1{width, format, operation}            add, multiply: (x, y) -> width; relu, silu, gelu_tanh: (x) -> width
    ReferenceRmsNorm_v1{width, format}                         (x, weight, epsilon: f32) -> width
    ReferenceLayerNorm_v1{width, format}                       (x, weight, bias, epsilon: f32) -> width
    ReferenceSoftmax_v1{width, format}                         (x) -> width
    ReferenceRotaryEmbedding_v1{heads, width, format}          (x: heads x width, cos, sin: width) -> heads x width
    ReferenceAttention_v1{keys, heads, kv_heads, width, format, scale}
                                                               (query: heads x width, key, value: keys x kv_heads x width) -> heads x width
    ReferenceEmbedding_v1{rows, width, format}                 (token: i32, table: rows x width) -> width
    ReferenceArgmax_v1{width, format}                          (logits: width) -> token: i32
"""
from __future__ import annotations

from functools import cache

from verity.circuits import boolean as BL
from verity.circuits.boolean.gather import gather
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, PrimitiveDefinition, bind
from verity.circuits.ops import fp32 as P
from verity.circuits.ops.fp32 import BF16_NAN_F2FP, F32_NAN
from verity.circuits.ops.prims import ZERO32, Bf16ToF32, F32ToBf16Rn, const
from verity.circuits.ops.scalar import Bf16GtStrict, I32Add, SelectBf16, SelectF32, SelectI32
from verity.circuits.refs import Coll, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.math import float as MF
from operations.math import libdevice as MD
from operations.math.words import BF16, F32, I32, f32c, word

__all__ = ["FORMATS", "POINTWISE", "SCALES", "ReferenceArgmax", "ReferenceArgmaxStep", "ReferenceAttention",
           "ReferenceAttentionHead", "ReferenceDot", "ReferenceEmbedding", "ReferenceLayerNorm",
           "ReferenceLinear", "ReferencePointwise", "ReferencePointwiseElement", "ReferenceRmsNorm",
           "ReferenceRotaryEmbedding", "ReferenceRotaryEmbeddingHead", "ReferenceSoftmax", "gather_on_bits",
           "launch"]

FORMATS = {"bf16": BF16, "f32": F32}
#: the element-wise operations: how many operands each takes
POINTWISE = {"add": 2, "multiply": 2, "relu": 1, "silu": 1, "gelu_tanh": 1}
#: how attention scales a score: times RN32(width^-1/2), or divided by RN32(sqrt width)
SCALES = ("multiply", "divide")
CONFORMANCE = "reference-defined: the evaluator is the definition; torch CPU agrees on a measured domain only"

SUBTRACT, SQRT, MAX = word(MF.SubtractF32, nan="canonical"), word(MF.SqrtF32), word(MF.MaxF32)
EXP, TANH = word(MD.ExpF32, routine="correctly_rounded"), word(MD.TanhF32, routine="correctly_rounded")


def _word(format: str):
    if format not in FORMATS:
        raise ValueError(f"format must be one of {sorted(FORMATS)}, got {format!r}")
    return FORMATS[format]


def _shaped(t, leaf):
    return leaf if not isinstance(t, Array) else Array(t.n, _shaped(t.elem, leaf))


def widen(B, x: Coll, format: str) -> Coll:
    if format == "f32":
        return x
    return B.batch(Bf16ToF32, x.reshape(Array(x.type.leaves, BF16)), axes=(0,)).reshape(_shaped(x.type, F32))


def narrow(B, y: Coll, format: str) -> Coll:
    if format == "f32":
        return y
    return B.batch(F32ToBf16Rn, y.reshape(Array(y.type.leaves, F32)), axes=(0,)).reshape(_shaped(y.type, BF16))


def sum_f32(B, terms) -> Coll:
    acc = B.call(ZERO32)
    for t in terms:
        acc = B.call(P.F32Add, acc, t)
    return acc


def _definition(name: str, statics: tuple[str, ...], signature, body) -> CompositeDefinition:
    return CompositeDefinition(name, 1, statics, signature, body, doc=body.__doc__ or "", conformance=CONFORMANCE)


# --- dot and linear ---------------------------------------------------------------------------------------------------------------

def _dot(B, S, x, weight):
    """``acc = +0; acc = fma(x[k], weight[k], acc)`` for k ascending; no final rounding."""
    acc = B.call(ZERO32)
    for k in range(S.depth):
        acc = B.call(P.F32Fma, x[k], weight[k], acc)
    return acc


ReferenceDot = _definition("ReferenceDot", ("depth",),
                           lambda S: ((("x", Array(S.depth, F32)), ("weight", Array(S.depth, F32))), F32), _dot)


def _linear_signature(S):
    t = _word(S.format)
    ports = [("x", Array(S.depth, t)), ("weight", Array(S.width, Array(S.depth, t)))]
    if S.bias:
        ports.append(("bias", Array(S.width, t)))
    return tuple(ports), Array(S.width, t)


def _linear(B, S, x, weight, bias=None):
    """``y[n] = format(ReferenceDot(x, weight[n]) (+ bias[n]))``: the bias joins the f32 accumulator before the one rounding."""
    acc = B.batch(bind(ReferenceDot, depth=S.depth), widen(B, x, S.format), widen(B, weight, S.format), axes=(None, 0))
    if S.bias:
        acc = B.batch(P.F32Add, acc, widen(B, bias, S.format), axes=(0, 0))
    return narrow(B, acc, S.format)


ReferenceLinear = _definition("ReferenceLinear", ("depth", "width", "format", "bias"), _linear_signature, _linear)


# --- element-wise ---------------------------------------------------------------------------------------------------------------

def _element(B, S, x):
    """One f32 word. silu: ``x / (1 + exp(0 - x))``; gelu_tanh: ``(x * 0.5) * (1 + tanh(β (x + κ x³)))``, left to right, each
    step RN, exp and tanh correctly rounded."""
    if S.operation == "silu":
        e = B.call(EXP, B.call(SUBTRACT, B.call(ZERO32), x))
        return B.call(P.F32Div, x, B.call(P.F32Add, B.call(f32c(1.0)), e))
    if S.operation != "gelu_tanh":
        raise ValueError(f"ReferencePointwiseElement: no operation {S.operation!r} (silu, gelu_tanh)")
    half_x = B.call(P.F32Mul, x, B.call(f32c(0.5)))
    one = B.call(f32c(1.0))
    x3 = B.call(P.F32Mul, B.call(P.F32Mul, x, x), x)
    kx3 = B.call(P.F32Mul, B.call(f32c(0.044715)), x3)
    inner = B.call(P.F32Mul, B.call(f32c(0.7978845608028654)), B.call(P.F32Add, x, kx3))
    return B.call(P.F32Mul, half_x, B.call(P.F32Add, one, B.call(TANH, inner)))


ReferencePointwiseElement = _definition("ReferencePointwiseElement", ("operation",), lambda S: ((("x", F32),), F32), _element)


def _pointwise_signature(S):
    if S.operation not in POINTWISE:
        raise ValueError(f"ReferencePointwise: no operation {S.operation!r} ({sorted(POINTWISE)})")
    t = Array(S.width, _word(S.format))
    return (("x", t), ("y", t))[:POINTWISE[S.operation]], t


def _pointwise(B, S, x, y=None):
    """add: `Bf16Add_v1` or `F32Add_v1`; multiply: ``format(x * y)``; relu: ``max(x, +0)`` NaN-propagating, ±0 kept; silu and
    gelu_tanh: `ReferencePointwiseElement_v1` on the widened word, one rounding."""
    f = S.format
    if S.operation == "add":
        return B.batch(P.Bf16Add if f == "bf16" else P.F32Add, x, y, axes=(0, 0))
    if S.operation == "multiply":
        return narrow(B, B.batch(P.F32Mul, widen(B, x, f), widen(B, y, f), axes=(0, 0)), f)
    if S.operation == "relu":
        zero = B.call(f32c(0.0))
        return narrow(B, B.batch(MAX, widen(B, x, f), zero, axes=(0, None)), f)
    return narrow(B, B.batch(bind(ReferencePointwiseElement, operation=S.operation), widen(B, x, f), axes=(0,)), f)


ReferencePointwise = _definition("ReferencePointwise", ("width", "format", "operation"), _pointwise_signature, _pointwise)


# --- normalisation ----------------------------------------------------------------------------------------------------------------

def _rms_norm(B, S, x, weight, epsilon):
    """``rs = 1 / sqrt(mean(x²) + epsilon)``, two roundings; ``y = format(weight * format(x * rs))``: the weight multiplies after
    the rounding."""
    N, f = S.width, S.format
    xf = widen(B, x, f)
    sq = B.batch(P.F32Mul, xf, xf, axes=(0, 0))
    mean = B.call(P.F32Div, sum_f32(B, [sq[i] for i in range(N)]), B.call(f32c(float(N))))
    rs = B.call(P.F32Div, B.call(f32c(1.0)), B.call(SQRT, B.call(P.F32Add, mean, epsilon)))
    h = widen(B, narrow(B, B.batch(P.F32Mul, xf, rs, axes=(0, None)), f), f)
    return narrow(B, B.batch(P.F32Mul, widen(B, weight, f), h, axes=(0, 0)), f)


ReferenceRmsNorm = _definition(
    "ReferenceRmsNorm", ("width", "format"),
    lambda S: ((("x", Array(S.width, _word(S.format))), ("weight", Array(S.width, _word(S.format))), ("epsilon", F32)),
               Array(S.width, _word(S.format))),
    _rms_norm)


def _layer_norm(B, S, x, weight, bias, epsilon):
    """Two passes, biased variance: ``d = x - mean``, ``rstd = 1 / sqrt(mean(d²) + epsilon)``,
    ``y = format((d * rstd) * weight + bias)``."""
    N, f = S.width, S.format
    xf = widen(B, x, f)
    n = B.call(f32c(float(N)))
    mean = B.call(P.F32Div, sum_f32(B, [xf[i] for i in range(N)]), n)
    d = B.batch(SUBTRACT, xf, mean, axes=(0, None))
    sq = B.batch(P.F32Mul, d, d, axes=(0, 0))
    var = B.call(P.F32Div, sum_f32(B, [sq[i] for i in range(N)]), n)
    rstd = B.call(P.F32Div, B.call(f32c(1.0)), B.call(SQRT, B.call(P.F32Add, var, epsilon)))
    y = B.batch(P.F32Mul, B.batch(P.F32Mul, d, rstd, axes=(0, None)), widen(B, weight, f), axes=(0, 0))
    return narrow(B, B.batch(P.F32Add, y, widen(B, bias, f), axes=(0, 0)), f)


ReferenceLayerNorm = _definition(
    "ReferenceLayerNorm", ("width", "format"),
    lambda S: ((("x", Array(S.width, _word(S.format))), ("weight", Array(S.width, _word(S.format))),
                ("bias", Array(S.width, _word(S.format))), ("epsilon", F32)), Array(S.width, _word(S.format))),
    _layer_norm)


# --- softmax ----------------------------------------------------------------------------------------------------------------------

def _softmax(B, S, x):
    """``m`` the NaN-propagating max fold, ``e = exp(x - m)``, ``r = 1 / sum(e)``, ``y = format(e * r)``."""
    N, f = S.width, S.format
    xf = widen(B, x, f)
    m = xf[0]
    for i in range(1, N):
        m = B.call(MAX, m, xf[i])
    e = B.batch(EXP, B.batch(SUBTRACT, xf, m, axes=(0, None)), axes=(0,))
    r = B.call(P.F32Div, B.call(f32c(1.0)), sum_f32(B, [e[i] for i in range(N)]))
    return narrow(B, B.batch(P.F32Mul, e, r, axes=(0, None)), f)


ReferenceSoftmax = _definition(
    "ReferenceSoftmax", ("width", "format"),
    lambda S: ((("x", Array(S.width, _word(S.format))),), Array(S.width, _word(S.format))), _softmax)


# --- rotary embedding -----------------------------------------------------------------------------------------------------------

def _rotary_head(B, S, x, cos, sin):
    """``x * cos + rotate_half(x) * sin`` with R = width/2, every product and the sum rounded to the format: three roundings."""
    D, f = S.width, S.format
    R = D // 2
    xf, cf, sf = widen(B, x, f), widen(B, cos, f), widen(B, sin, f)
    a = widen(B, narrow(B, B.batch(P.F32Mul, xf, cf, axes=(0, 0)), f), f)
    p = widen(B, narrow(B, B.batch(P.F32Mul, xf[R:D], sf[0:R], axes=(0, 0)), f), f)
    q = widen(B, narrow(B, B.batch(P.F32Mul, xf[0:R], sf[R:D], axes=(0, 0)), f), f)
    lo = B.batch(SUBTRACT, a[0:R], p, axes=(0, 0))
    hi = B.batch(P.F32Add, a[R:D], q, axes=(0, 0))
    return narrow(B, Coll(Array(D, F32), concat([lo.refs, hi.refs])), f)


def _rotary_head_signature(S):
    t = Array(S.width, _word(S.format))
    return (("x", t), ("cos", t), ("sin", t)), t


ReferenceRotaryEmbeddingHead = _definition("ReferenceRotaryEmbeddingHead", ("width", "format"), _rotary_head_signature, _rotary_head)


def _rotary(B, S, x, cos, sin):
    """`ReferenceRotaryEmbeddingHead_v1` on each head with the position's one cos and sin."""
    return B.batch(bind(ReferenceRotaryEmbeddingHead, width=S.width, format=S.format), x, cos, sin, axes=(0, None, None))


def _rotary_signature(S):
    t = Array(S.width, _word(S.format))
    return (("x", Array(S.heads, t)), ("cos", t), ("sin", t)), Array(S.heads, t)


ReferenceRotaryEmbedding = _definition("ReferenceRotaryEmbedding", ("heads", "width", "format"), _rotary_signature, _rotary)


# --- attention --------------------------------------------------------------------------------------------------------------------

def _attention_head(B, S, query, key, value):
    """One query over ``keys`` visible keys: ``s = format(dot(query, key_j))``, ``t = format(s * RN32(width^-1/2))`` or
    ``format(s / RN32(sqrt width))``, ``p = ReferenceSoftmax(t)``, ``y_d = format(dot(p, value[:, d]))``. A causal row i is this at
    keys = i + 1: a masked column's exponential is exactly 0."""
    if S.scale not in SCALES:
        raise ValueError(f"ReferenceAttention: scale is one of {SCALES}, got {S.scale!r}")
    T, D, f = S.keys, S.width, S.format
    qf, kf, vf = widen(B, query, f), widen(B, key, f), widen(B, value, f)
    s = widen(B, narrow(B, B.batch(bind(ReferenceDot, depth=D), qf, kf, axes=(None, 0)), f), f)
    if S.scale == "multiply":
        t = B.batch(P.F32Mul, s, B.call(f32c(float(D) ** -0.5)), axes=(0, None))
    else:
        t = B.batch(P.F32Div, s, B.call(f32c(float(D) ** 0.5)), axes=(0, None))
    p = widen(B, B.call(bind(ReferenceSoftmax, width=T, format=f), narrow(B, t, f)), f)
    columns = Coll(Array(D, Array(T, F32)), strided_view(vf, 0, T, 1, D, T * D))
    return narrow(B, B.batch(bind(ReferenceDot, depth=T), p, columns, axes=(None, 0)), f)


def _attention_head_signature(S):
    t = Array(S.width, _word(S.format))
    return (("query", t), ("key", Array(S.keys, t)), ("value", Array(S.keys, t))), t


ReferenceAttentionHead = _definition("ReferenceAttentionHead", ("keys", "width", "format", "scale"), _attention_head_signature,
                                     _attention_head)


def _attention(B, S, query, key, value):
    """Head h reads key-value head h // (heads / kv_heads)."""
    T, D, f = S.keys, S.width, S.format
    G = S.heads // S.kv_heads
    head = bind(ReferenceAttentionHead, keys=T, width=D, format=f, scale=S.scale)
    t = _word(f)
    outs = []
    for g in range(S.kv_heads):
        kg = Coll(Array(T, Array(D, t)), strided_view(key, g * D, D, S.kv_heads * D, 1, T * D))
        vg = Coll(Array(T, Array(D, t)), strided_view(value, g * D, D, S.kv_heads * D, 1, T * D))
        outs.append(B.batch(head, query[g * G:(g + 1) * G], kg, vg, axes=(0, None, None)))
    return Coll(Array(S.heads, Array(D, t)), concat([o.refs for o in outs]))


def _attention_signature(S):
    t = Array(S.width, _word(S.format))
    cache = Array(S.keys, Array(S.kv_heads, t))
    return (("query", Array(S.heads, t)), ("key", cache), ("value", cache)), Array(S.heads, t)


ReferenceAttention = _definition("ReferenceAttention", ("keys", "heads", "kv_heads", "width", "format", "scale"),
                                 _attention_signature, _attention)


# --- embedding and argmax --------------------------------------------------------------------------------------------------------

_NAN = {"bf16": BF16_NAN_F2FP, "f32": F32_NAN}


@cache
def _gather(rows: int, format: str) -> PrimitiveDefinition:
    """`ReferenceGather<Format>x<rows>`: (token: i32, column: rows words) -> column[token], the format's NaN word for a token
    outside [0, rows)."""
    nan = _NAN[format]

    def index(token: int) -> int | None:
        t = token - (1 << 32) if token & 0x80000000 else token
        return t if 0 <= t < rows else None

    def evaluate(token: int, *column: int) -> int:
        t = index(token)
        return nan if t is None else column[t]

    def evaluate_lazy(get) -> int:
        t = index(get(0))
        return nan if t is None else get(1 + t)

    p = PrimitiveDefinition(f"ReferenceGather{format.capitalize()}x{rows}", 1,
                            (("token", I32), ("column", Array(rows, _word(format)))), _word(format), evaluate,
                            doc=_gather.__doc__, conformance=CONFORMANCE)
    p.evaluate_lazy = evaluate_lazy  # type: ignore[attr-defined]
    return p


@cache
def gather_on_bits(format: str, rows: int) -> CompositeDefinition:
    """`_gather`'s Boolean version: a multiplexer tree over the token's bits."""
    p = _gather(rows, format)
    bits = BL.bit_type(_word(format))
    return definition(p.name, 2, lambda C, token, *column: gather(C, token, list(column), _NAN[format]),
                      (("token", BL.bit_type(I32)), ("column", Array(rows, bits))), bits, word=p,
                      doc=f"{p.id} on bits", conformance=CONFORMANCE)


def _embedding(B, S, token, table):
    """``y[j] = table[token][j]``, one gather per column; a token out of range gives the format's NaN word."""
    t = _word(S.format)
    columns = Coll(Array(S.width, Array(S.rows, t)), strided_view(table, 0, S.rows, 1, S.width, S.rows * S.width))
    return B.batch(_gather(S.rows, S.format), token, columns, axes=(None, 0))


ReferenceEmbedding = _definition(
    "ReferenceEmbedding", ("rows", "width", "format"),
    lambda S: ((("token", I32), ("table", Array(S.rows, Array(S.width, _word(S.format))))), Array(S.width, _word(S.format))),
    _embedding)


def _argmax_step(B, S, carry, x):
    """Over (best, best_index, i): take (x, i) where x > best (so the first index wins a tie and a NaN never wins), then
    i += 1."""
    greater, select = (Bf16GtStrict, SelectBf16) if S.format == "bf16" else (word(MF.GreaterThanF32), SelectF32)
    best, best_index, i = carry[0], carry[1], carry[2]
    take = B.call(greater, x, best)
    value = B.call(select, take, x, best)
    index = B.call(SelectI32, take, i, best_index)
    return tuple_of(tuple_of(value, index, B.call(I32Add, i, B.call(const(32, 1)))), index)


def _argmax_step_signature(S):
    t = _word(S.format)
    return (("carry", Tuple(t, I32, I32)), ("x", t)), Tuple(Tuple(t, I32, I32), I32)


ReferenceArgmaxStep = _definition("ReferenceArgmaxStep", ("format",), _argmax_step_signature, _argmax_step)


def _argmax(B, S, logits):
    """The lowest index among the maxima: a scan taking (x, i) only where x is strictly greater; a NaN never wins."""
    step = bind(ReferenceArgmaxStep, format=S.format)
    init = tuple_of(logits[0], B.call(const(32, 0)), B.call(const(32, 1)))
    return B.scan(step, init, xs=(logits[1:S.width],))[0][1]


ReferenceArgmax = _definition("ReferenceArgmax", ("width", "format"),
                              lambda S: ((("logits", Array(S.width, _word(S.format))),), I32), _argmax)


# --- the launch rule -------------------------------------------------------------------------------------------------------------

def launch(operation: str, dtype: str, shape: tuple[int, ...], **options):
    """The Definition and statics a torch CPU call computes: ``operation`` the aten name's role (linear, dot, add, multiply, relu,
    silu, gelu_tanh, rms_norm, layer_norm, softmax, rotary_embedding, attention, embedding, argmax), ``dtype`` the tensor's
    (``bfloat16`` or ``float32``), ``shape`` the operand's last axes as the operation reads them, ``options`` the rest
    (``outputs``, ``bias``, ``heads``, ``kv_heads``, ``keys``, ``scale``)."""
    f = {"bfloat16": "bf16", "float32": "f32", "bf16": "bf16", "f32": "f32"}[dtype]
    width = shape[-1]
    if operation == "dot":
        return bind(ReferenceDot, depth=width)
    if operation == "linear":
        return bind(ReferenceLinear, depth=width, width=options["outputs"], format=f, bias=bool(options.get("bias", False)))
    if operation in POINTWISE:
        return bind(ReferencePointwise, width=width, format=f, operation=operation)
    if operation == "rms_norm":
        return bind(ReferenceRmsNorm, width=width, format=f)
    if operation == "layer_norm":
        return bind(ReferenceLayerNorm, width=width, format=f)
    if operation == "softmax":
        return bind(ReferenceSoftmax, width=width, format=f)
    if operation == "rotary_embedding":
        return bind(ReferenceRotaryEmbedding, heads=shape[-2], width=width, format=f)
    if operation == "attention":
        return bind(ReferenceAttention, keys=options["keys"], heads=options["heads"], kv_heads=options["kv_heads"], width=width,
                    format=f, scale=options.get("scale", "multiply"))
    if operation == "embedding":
        return bind(ReferenceEmbedding, rows=shape[-2], width=width, format=f)
    if operation == "argmax":
        return bind(ReferenceArgmax, width=width, format=f)
    raise ValueError(f"no reference operation {operation!r}")
