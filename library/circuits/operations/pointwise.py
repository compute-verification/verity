"""One element-wise arithmetic operation over a row: ``output[j] = input[j] (operation) operand``, in f32.

    Pointwise_v1{width, operation, format, operand, output}
        operand None (square):              (input: width format) -> width output
        operand "vector":                   (input, addend | factor: width format) -> width output
        operand "f32_scalar"/"bf16_scalar": (input: width format, addend | factor | reciprocal: one scalar word) -> width output
        operand ("constant", c):            (input: width format) -> width output, f32(c) (divide: RN32(1 / f32(c))) folded

``operation`` is add, multiply, divide (a multiply by the reciprocal, never a vector) or square; ``format`` the input's and a
vector operand's format and ``output`` the result's, each bf16 or f32. A bf16 word is widened exactly, the operation is one
RN32 step with subnormals kept, and a bf16 output is RN of that, every NaN `BF16_NAN`'s word; an f32 output's NaN words are
numpy float32's. Each element is one `PointwiseElement_v1`; a scalar's own gates are one `PointwiseRow_v1` per row. The
reference is `pointwise_reference`."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, ZERO, const_bits
from verity.circuits.boolean.trace import emit
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.silicon import fp
from verity.circuits.types import Array

__all__ = ["OPERATIONS", "Pointwise", "PointwiseElement", "PointwiseRow", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
FORMATS = {"bf16": BF16, "f32": F32}
OPERATIONS = ("add", "multiply", "divide", "square")
SCALARS = {"f32_scalar": F32, "bf16_scalar": BF16}
#: the second port's name by operation
OPERAND_PORT = {"add": "addend", "multiply": "factor", "divide": "reciprocal"}
#: a bf16 output's NaN word by operation: ATen's add rounds through c10::BFloat16, its multiply through cvt.rn.bf16.f32
BF16_NAN = {"add": W.BF16_NAN_TORCH, "multiply": W.BF16_NAN_F2FP, "divide": W.BF16_NAN_F2FP, "square": W.BF16_NAN_F2FP}
STATICS = ("operation", "format", "operand", "output")
#: `emit`'s order of gate kinds at one depth
KINDS = ("and", "xor", "not")


def f32_bits(c: float) -> int:
    return int(np.float32(float(c)).view(np.uint32))


def constant_bits(operation: str, c: float) -> int:
    """The f32 word folded for ``("constant", c)``: f32(c), or for divide RN32(1 / f32(c)) as the host computes it."""
    if operation == "divide":
        with np.errstate(all="ignore"):
            return int((np.float32(1.0) / np.float32(float(c))).view(np.uint32))
    return f32_bits(c)


def _check(S) -> None:
    if S.operation not in OPERATIONS or S.format not in FORMATS or S.output not in FORMATS:
        raise ValueError(f"Pointwise: no {S.operation!r} from {S.format!r} to {S.output!r} (operations {OPERATIONS}, formats "
                         f"{sorted(FORMATS)})")
    ok = {None} if S.operation == "square" else {"vector", *SCALARS} - ({"vector"} if S.operation == "divide" else set())
    constant = isinstance(S.operand, tuple) and len(S.operand) == 2 and S.operand[0] == "constant" and S.operation != "square"
    if S.operand not in ok and not constant:
        raise ValueError(f"Pointwise: {S.operation!r} takes no operand {S.operand!r} (operands: {sorted(map(str, ok))} or "
                         f"('constant', c))")


def _arithmetic(S):
    """``(input, operand) -> output`` on bits, each a word of its own format."""
    nan = BF16_NAN[S.operation]
    op = fp.f32_add if S.operation == "add" else fp.f32_mul

    def widen(w):
        return fp.bf16_to_f32(w) if len(w) == 16 else list(w)

    def build(C, x, y):
        if S.output == "f32":
            return op(C, widen(x), widen(y), ir_nan=True)
        return fp.f32_to_bf16(C, op(C, widen(x), widen(y)), nan)
    return build


def _build(S):
    """One element's builder over the element's own ports: the operand folded when constant, ``input`` twice for square."""
    f = _arithmetic(S)
    if S.operand is None:
        return lambda C, x: f(C, x, x)
    if isinstance(S.operand, tuple):
        k = const_bits(constant_bits(S.operation, S.operand[1]), 32)
        return lambda C, x: f(C, x, k)
    return f


def _ports(S):
    """The element's ports and return before any cut."""
    x = ("input", FORMATS[S.format])
    if S.operand is None or isinstance(S.operand, tuple):
        return (x,), FORMATS[S.output]
    return (x, (OPERAND_PORT[S.operation], FORMATS[S.format] if S.operand == "vector" else SCALARS[S.operand])), FORMATS[S.output]


_WHOLE = EW.specialized("PointwiseWhole", 1, STATICS, _build, _ports, register=False)
_ROW, _REST = EW.shared_specialized(("PointwiseRowCut", "PointwiseRestCut"), 1, STATICS, _build, _ports, 1, ("", ""),
                                    register=False)


def _scalar(S) -> bool:
    return S.operand in SCALARS


def _row_signature(S):
    _check(S)
    if not _scalar(S):
        raise ValueError(f"PointwiseRow: the operand {S.operand!r} is no scalar")
    return (_ports(S)[0][1],), Array(len(_ROW.traced(S).outputs), BL.BIT)


def _element_signature(S):
    _check(S)
    params, ret = _ports(S)
    if _scalar(S):
        return params + ((params[1][0] + "_gates", _row_signature(S)[1]),), ret
    return params, ret


def _element(B, S, *colls):
    """One element: ``input op operand``; from a scalar, its own gates (`PointwiseRow_v1`) are an operand."""
    params, ret = _element_signature(S)
    return emit((_REST if _scalar(S) else _WHOLE).traced(S), [t for _, t in params], ret, B, *colls)


def _row(B, S, scalar):
    """The gates of an element that read only the scalar, once per row."""
    params, ret = _row_signature(S)
    return emit(_ROW.traced(S), [t for _, t in params], ret, B, scalar)


def _replay(T, C, *elements):
    """``T``'s gates written into ``C`` in the order `emit` writes them, so a lowering that runs this builder makes the circuit
    the emitted body lowers to."""
    w = {0: ZERO, 1: ONE}
    for e in elements:
        for b in e:
            w[len(w)] = b
    fg, gates = T.first_gate, T.gates
    depth = [0] * (fg + len(gates))
    for i, (_, ops) in enumerate(gates):
        depth[fg + i] = 1 + max(depth[o] for o in ops)
    for i in sorted(range(len(gates)), key=lambda i: (depth[fg + i], KINDS.index(gates[i][0]), i)):
        kind, ops = gates[i]
        a = w[ops[0]]
        w[fg + i] = NOT(a) if kind == "not" else C.AND(a, w[ops[1]]) if kind == "and" else a ^ w[ops[1]]
    return [w[o] for o in T.outputs]


def _element_build(C, S, *elements):
    """The element's gates: the builder's own for a vector operand or a square, the emitted cut circuit otherwise."""
    if S.operand is None or S.operand == "vector":
        return _build(S)(C, *elements)
    return _replay((_REST if _scalar(S) else _WHOLE).traced(S), C, *elements)


PointwiseElement = CompositeDefinition("PointwiseElement", 1, STATICS, _element_signature, _element, doc=_element.__doc__,
                                       conformance="exact-model-tested")
PointwiseElement.build = _element_build
PointwiseRow = CompositeDefinition("PointwiseRow", 1, STATICS, _row_signature, _row, doc=_row.__doc__,
                                   conformance="exact-model-tested")
PointwiseRow.build = lambda C, S, scalar: _replay(_ROW.traced(S), C, scalar)


# --- the operation ---------------------------------------------------------------------------------------------------------

def _signature(S):
    params, ret = _ports(S)
    _check(S)
    if not S.width > 0:
        raise ValueError(f"Pointwise: width {S.width} is not positive")
    row = ((params[0][0], Array(S.width, params[0][1])),)
    if S.operand == "vector":
        row += ((params[1][0], Array(S.width, params[1][1])),)
    elif _scalar(S):
        row += (params[1],)
    return row, Array(S.width, ret)


def _body(B, S, x, y=None):
    """output[j] = `PointwiseElement_v1`(input[j], operand); a scalar operand's own gates once per row (`PointwiseRow_v1`)."""
    statics = {k: getattr(S, k) for k in STATICS}
    element = bind(PointwiseElement, **statics)
    if S.operand == "vector":
        return B.batch(element, x, y, axes=(0, 0))
    if _scalar(S):
        return B.batch(element, x, y, B.call(bind(PointwiseRow, **statics), y), axes=(0, None, None))
    return B.batch(element, x, axes=(0,))


Pointwise = CompositeDefinition("Pointwise", 1, ("width", *STATICS), _signature, _body, doc=_body.__doc__,
                                conformance="exact-model-tested")


# --- the launch rule -------------------------------------------------------------------------------------------------------

#: an ATen operator's operation, and for a 0-d or Python-number operand the operand it is
_ATEN = {"aten.add.Tensor": "add", "aten.mul.Tensor": "multiply", "aten.div.Tensor": "divide", "aten.pow.Tensor_Scalar": "square"}


def launch(target: str, width: int, format: str, other: str | float | None = None, output: str | None = None) -> dict:
    """The statics of an ATen element-wise launch over rows of ``width`` words of ``format``: ``other`` is the second operand,
    "tensor" (a row of ``format``), "f32_scalar" or "bf16_scalar" (a 0-d tensor), a Python number (folded), or the exponent
    2 of ``aten.pow.Tensor_Scalar``; ``output`` defaults to ``format``."""
    if target not in _ATEN:
        raise ValueError(f"Pointwise.launch: {target!r} is none of {sorted(_ATEN)}")
    operation = _ATEN[target]
    if operation == "square":
        if other != 2:
            raise ValueError(f"Pointwise.launch: {target} with exponent {other!r}, not 2")
        operand = None
    elif other == "tensor":
        operand = "vector"
    elif other in SCALARS:
        operand = other
    elif isinstance(other, (int, float)):
        operand = ("constant", float(other))
    else:
        raise ValueError(f"Pointwise.launch: no operand {other!r}")
    statics = dict(width=width, operation=operation, format=format, operand=operand, output=output or format)
    _check(SimpleNamespace(**statics))
    return statics
