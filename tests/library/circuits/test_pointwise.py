"""`Pointwise_v1`: its reference against the word primitives the replaced Definitions call, its gates against its reference, its
lowering against the replaced Boolean Definitions' pinned digests, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops import fp32 as W

from operations import pointwise as P
from operations import pointwise_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
N = 256
EDGES = {np.uint16: [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x7F81, 0x3F80, 0x0001, 0x8001, 0x7F7F, 0x0080],
         np.uint32: [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7F800001, 0x3F800000, 1, 0x80000001,
                     0x7F7FFFFF, 0x00800000]}


def _words(dtype, n: int = N) -> np.ndarray:
    w = RNG.integers(0, np.iinfo(dtype).max, size=n, dtype=dtype, endpoint=True)
    edges = np.array(EDGES[dtype], dtype)
    return np.concatenate([edges, w[len(edges):]])


def _old(operation, format, operand, output, x: int, y: int | None) -> int:
    """One element by the word primitives the replaced Definitions call."""
    widen = (lambda w: w << 16) if format == "bf16" else (lambda w: w)
    if isinstance(operand, tuple):
        y = P.constant_bits(operation, operand[1])
    elif operand is None:
        y = widen(x)
    elif operand == "vector":
        y = widen(y)
    elif operand == "bf16_scalar" and output == "bf16":
        return W.Bf16MulBf16.evaluate(x, y)
    elif operand == "bf16_scalar":
        y = y << 16
    if output == "f32":
        return (W.F32Add if operation == "add" else W.F32Mul).evaluate(widen(x), y)
    if operation == "add":
        return W.Bf16Add.evaluate(x, y >> 16)
    return W.Bf16MulF32.evaluate(x, y)


CASES = [
    ("add", "bf16", "vector", "bf16"), ("add", "bf16", "vector", "f32"), ("add", "f32", ("constant", 1e-06), "f32"),
    ("add", "bf16", ("constant", 1.0), "f32"), ("add", "f32", "f32_scalar", "f32"), ("add", "bf16", "f32_scalar", "f32"),
    ("square", "bf16", None, "f32"), ("square", "f32", None, "f32"), ("multiply", "f32", "vector", "f32"),
    ("multiply", "bf16", "f32_scalar", "f32"), ("multiply", "f32", "f32_scalar", "f32"), ("multiply", "bf16", "f32_scalar", "bf16"),
    ("multiply", "bf16", "bf16_scalar", "bf16"), ("multiply", "bf16", ("constant", 30.0), "bf16"),
    ("divide", "bf16", ("constant", 30.0), "bf16"), ("divide", "bf16", "f32_scalar", "bf16"),
]
DTYPE = {"bf16": np.uint16, "f32": np.uint32}


def _inputs(format, operand, n=N):
    x = _words(DTYPE[format], n)
    if operand == "vector":
        return x, _words(DTYPE[format], n)[::-1].copy()
    if operand in P.SCALARS:
        return x, _words(DTYPE["bf16" if operand == "bf16_scalar" else "f32"], n)
    return x, None


@pytest.mark.parametrize("operation,format,operand,output", CASES)
def test_reference_is_the_replaced_word_primitives(operation, format, operand, output):
    x, y = _inputs(format, operand)
    got = R.pointwise(operation, operand, output, x, y)
    want = [_old(operation, format, operand, output, int(a), None if y is None else int(b)) for a, b in
            zip(x, x if y is None else y)]
    assert got.tolist() == want


@pytest.mark.parametrize("operation,format,operand,output", CASES)
def test_gates_are_the_reference(operation, format, operand, output):
    n, width = 32, 4
    x, y = _inputs(format, operand, n * width)
    t = bind(P.Pointwise, width=width, operation=operation, format=format, operand=operand, output=output)
    x = x.reshape(n, width)
    if operand == "vector":
        y = y.reshape(n, width)
        got, want = evaluate_words(t, x, y), R.pointwise(operation, operand, output, x, y)
    elif operand in P.SCALARS:
        y = y[:n].reshape(n, 1)
        got, want = evaluate_words(t, x, y), R.pointwise(operation, operand, output, x, np.broadcast_to(y, x.shape))
    else:
        got, want = evaluate_words(t, x), R.pointwise(operation, operand, output, x)
    assert np.array_equal(np.asarray(got).reshape(want.shape), want)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


@pytest.mark.parametrize("module,key,statics", [
    ("boolean_sigma", "ResidualAdd_v2{N=4}", dict(width=4, operation="add", format="bf16", operand="vector", output="bf16")),
    ("boolean_dense", "SquareBf16_v2{N=8}", dict(width=8, operation="square", format="bf16", operand=None, output="f32")),
    ("boolean_dense", "AddScalarF32_v2{N=8,C=1e-06}",
     dict(width=8, operation="add", format="f32", operand=("constant", 1e-06), output="f32")),
    ("boolean_dense", "Bf16MulScalarTensor_v2{N=8}",
     dict(width=8, operation="multiply", format="bf16", operand="bf16_scalar", output="bf16")),
    ("boolean_dense", "Bf16DivScalar_v4{N=8}", dict(width=8, operation="divide", format="bf16", operand="f32_scalar", output="bf16")),
])
def test_lowering_is_the_replaced_definitions(module, key, statics):
    got = L.lower(bind(P.Pointwise, **statics))
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch_rule():
    assert P.launch("aten.add.Tensor", 4096, "bf16", "tensor") == dict(
        width=4096, operation="add", format="bf16", operand="vector", output="bf16")
    assert P.launch("aten.mul.Tensor", 8, "bf16", "bf16_scalar")["operand"] == "bf16_scalar"
    assert P.launch("aten.div.Tensor", 8, "bf16", 30.0)["operand"] == ("constant", 30.0)
    assert P.launch("aten.pow.Tensor_Scalar", 8, "bf16", 2, output="f32")["operation"] == "square"
    with pytest.raises(ValueError):
        P.launch("aten.div.Tensor", 8, "bf16", "tensor")
