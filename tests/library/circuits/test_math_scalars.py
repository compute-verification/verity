"""The scalar routines of `operations.math`: each one's gates against its reference on edge and random words, and the
replaced Boolean Definitions' pinned lowerings."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from verity.circuits import boolean as BL
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.math import float as F
from operations.math import float_reference as FR
from operations.math import int as I
from operations.math import int_reference as IR
from operations.math import libdevice as D
from operations.math import libdevice_reference as DR
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
N = 96
_EDGE32 = [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7FFFFFFF, 0x3F800000, 0xBF800000, 0x00000001,
           0x80000001, 0x007FFFFF, 0x00800000, 0x3F000000, 0x4B000000, 0x4AFFFFFF, 0x7F7F8000, 0x7F7FFFFF, 0xC2FE0000, 0x42B17218]
_EDGE16 = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7C00, 0xFC00, 0x7E00, 0x3C00, 0x0001, 0x8001, 0x3F80, 0xC2B2]
_EDGE64 = [0, 1 << 63, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000, 0x3FF0000000000000, 0xBFF0000000000000,
           (1 << 63) - 1, 1, 0x000FFFFFFFFFFFFF, 0x41E0000000000000, 0x41F0000000000000]
_EDGE = {16: _EDGE16, 32: _EDGE32, 64: _EDGE64}


def _words(w: int, rng) -> np.ndarray:
    if w <= 16 and (1 << w) <= N:
        return np.arange(N, dtype=np.uint64) % (1 << w)
    edges = [e for e in _EDGE.get(w, [0, 1, (1 << w) - 1, 1 << (w - 1), (1 << (w - 1)) - 1])]
    hi = np.uint64((1 << w) - 1)
    rand = rng.integers(0, 1 << 63, size=N, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, size=N, dtype=np.uint64)
    return np.concatenate([np.array(edges, np.uint64), (rand & hi)[len(edges):]])[:N]


CASES = [
    (F.F32Subtract, FR, dict(NAN="canonical")), (F.F32Subtract, FR, dict(NAN="gpu")),
    (F.F32MultiplyAddRoundDown, FR, dict(NAN="canonical")), (F.F32MultiplyAddRoundDown, FR, dict(NAN="gpu")),
    (F.F32AddPositiveZero, FR, {}), (F.F32MultiplyConstant, FR, dict(K=0x3FB8AA3B, FTZ=False)),
    (F.F32MultiplyConstant, FR, dict(K=0x3FB8AA3B, FTZ=True)), (F.F32MultiplyToF64, FR, {}), (F.F64Multiply, FR, {}),
    (F.DivisionNumeratorScale, FR, {}), (F.F32GreaterThan, FR, {}), (F.F32GreaterOrEqualUnordered, FR, {}),
    (F.F32LessThanFlushToZero, FR, {}), (F.F32CompareZeroFlushToZero, FR, dict(COMPARISON="not_equal")),
    (F.F32CompareZeroFlushToZero, FR, dict(COMPARISON="greater")), (F.F32Maximum, FR, {}), (F.F32SquareRoot, FR, {}),
    (F.F32CeilingFlushToZero, FR, {}), (F.F32RoundToInteger, FR, {}), (F.F32Exponential, FR, {}), (F.F32Logarithm, FR, {}),
    (F.F32HyperbolicTangent, FR, {}), (F.Bf16HyperbolicTangent, FR, {}), (F.F32ToS8Truncate, FR, {}),
    (F.F32ToI64Truncate, FR, {}), (F.F32ToU32TruncateLowByte, FR, {}), (F.F64ToU32RoundSaturate, FR, {}),
    (F.F16WidenToF32, FR, {}), (F.F32NarrowToF16, FR, {}), (F.F32NarrowToBf16, FR, dict(SATURATE=False)),
    (F.F32NarrowToBf16, FR, dict(SATURATE=True)), (F.E8m0WidenToBf16, FR, dict(ROUTINE="cuda")),
    (F.E8m0WidenToBf16, FR, dict(ROUTINE="shift")), (F.F32ToOrderKey, FR, {}), (F.F32FromOrderKey, FR, {}),
    (F.PowerOfTwoCeiling, FR, {}), (F.PowerOfTwoCeilingExponent, FR, {}), (F.Bf16IsNotANumber, FR, {}),
    (I.BitwiseXor, IR, dict(W=1)), (I.BitwiseXor, IR, dict(W=32)), (I.BitwiseXor3, IR, dict(W=16)),
    (I.BitwiseAnd, IR, dict(W=64)), (I.BitwiseSelect, IR, dict(W=8)), (I.IntegerAdd, IR, dict(W=64)),
    (I.IntegerSubtract, IR, dict(W=32)), (I.IntegerMultiply, IR, dict(W=32)), (I.SignedDivide, IR, dict(W=32)),
    (I.SignedRemainder, IR, dict(W=32)), (I.SignedLessOrEqual, IR, dict(W=64)), (I.UnsignedGreaterOrEqual, IR, dict(W=32)),
    (I.ShiftLeft, IR, dict(W=64)), (I.ArithmeticShiftRight, IR, dict(W=64)), (I.SignedToF32, IR, dict(W=8)),
    (I.SignedToF32, IR, dict(W=32)), (I.SignedToF32, IR, dict(W=64)), (I.ZeroExtend, IR, dict(FROM=8, TO=64)),
    (I.Truncate, IR, dict(FROM=64, TO=8)), (I.SignedNarrow, IR, dict(FROM=64, TO=32)), (I.PackBytes, IR, {}),
    (I.TableIndex, IR, {}),
    (D.LibdeviceExp, DR, {}), (D.Exp2Approximate, DR, {}), (D.LibdeviceExp2, DR, {}),
    (D.LibdeviceFastDivideReciprocal, DR, {}), (D.LibdeviceLog, DR, dict(FTZ=True, NAN="gpu")),
    (D.LibdeviceLog, DR, dict(FTZ=False, NAN="gpu")), (D.LibdeviceLog, DR, dict(FTZ=True, NAN="quiet")),
    (D.Log2ApproximateFlushToZero, DR, {}), (D.Log2ApproximateMantissa, DR, {}), (D.Exp2Table, DR, {}),
    (D.F32SquareRootToBf16, DR, {}), (D.ExpOfDifferenceApproximate, DR, {}), (D.Sigmoid, DR, dict(ROUTINE="accurate")),
    (D.Sigmoid, DR, dict(ROUTINE="tanh_approximate")), (D.Exp2Polynomial, DR, {}),
]


def _id(case) -> str:
    d, _, statics = case
    return d.name + "".join(f",{k}={v}" for k, v in statics.items())


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_gates_are_the_reference(case):
    d, ref, statics = case
    t = bind(d, **statics)
    rng = np.random.default_rng(len(_id(case)))
    arrays = [_words(BL.elements(pt)[0], rng) for _, pt in t.signature()[0]]
    got = np.asarray(evaluate_words(t, *arrays), dtype=np.uint64).reshape(N)
    want = np.asarray(ref.ROUTINES[d.name](SimpleNamespace(**statics), *arrays), dtype=np.uint64).reshape(N)
    bad = np.flatnonzero(got != want)
    assert not len(bad), [(tuple(hex(int(a[i])) for a in arrays), hex(int(got[i])), hex(int(want[i]))) for i in bad[:4]]


def _pin(module: str, key: str) -> tuple[int, str]:
    p = json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]
    return p["and"], p["type"]


@pytest.mark.parametrize("new,statics,module,key", [
    (F.F32Subtract, dict(NAN="gpu"), "boolean_scalar", "F32Sub_v3"),
    (F.F32Subtract, dict(NAN="canonical"), "boolean_scalar", "F32Sub_v4"),
    (F.F32CompareZeroFlushToZero, dict(COMPARISON="greater"), "boolean_sparse_mla_split", "F32GtZeroFtz_v2"),
    (F.PowerOfTwoCeiling, {}, "boolean_deepgemm", "Fp8Ue8m0Ceil_v2"),
    (I.SignedToF32, dict(W=32), "boolean_dsa", "I32ToF32_v2"),
    (I.SignedLessOrEqual, dict(W=64), "boolean_torch_words", "I64Le_v2"),
    (D.LibdeviceExpScale, {}, "boolean_moe", "NvExpfOut_v1"),
    (D.Exp2Approximate, {}, "boolean_moe", "Ex2Approx_v2"),
])
def test_lowering_is_the_replaced_definition(new, statics, module, key):
    got = L.lower(bind(new, **statics))
    assert (got.ands, got.type) == _pin(module, key)
