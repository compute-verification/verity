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
    (F.SubtractF32, FR, dict(nan="canonical")), (F.SubtractF32, FR, dict(nan="gpu")),
    (F.FmaF32, FR, dict(routine="round_down", nan="canonical")), (F.FmaF32, FR, dict(routine="round_down", nan="gpu")),
    (F.AddZeroF32, FR, {}), (F.MulConstantF32, FR, dict(constant=0x3FB8AA3B, flush_to_zero=False)),
    (F.MulConstantF32, FR, dict(constant=0x3FB8AA3B, flush_to_zero=True)), (F.MulWideF32, FR, {}), (F.MulF64, FR, {}),
    (F.DivisionScaleF32, FR, {}), (F.GreaterThanF32, FR, {}), (F.GreaterOrEqualUnorderedF32, FR, {}),
    (F.LessThanF32, FR, dict(flush_to_zero=True)), (F.CompareZeroF32, FR, dict(comparison="not_equal", flush_to_zero=True)),
    (F.CompareZeroF32, FR, dict(comparison="greater", flush_to_zero=True)), (F.MaxF32, FR, {}), (F.SqrtF32, FR, {}),
    (F.CeilF32, FR, dict(flush_to_zero=True)), (F.RintF32, FR, {}),
    (F.ConvertF32ToS8, FR, dict(routine="toward_zero")), (F.ConvertF32ToI64, FR, dict(routine="toward_zero")),
    (F.ConvertF32ToU32LowByte, FR, dict(routine="toward_zero")), (F.ConvertF64ToU32, FR, dict(routine="nearest_even_saturate")),
    (F.ConvertF16ToF32, FR, {}), (F.ConvertF32ToF16, FR, dict(routine="nearest_even")),
    (F.ConvertF32ToBf16, FR, dict(routine="nearest_even")), (F.ConvertF32ToBf16, FR, dict(routine="nearest_even_saturate")),
    (F.ConvertE8m0ToBf16, FR, dict(routine="cuda")), (F.ConvertE8m0ToBf16, FR, dict(routine="shift")),
    (F.ConvertF32ToOrderKey, FR, {}), (F.ConvertOrderKeyToF32, FR, {}), (F.PowerOfTwoCeilF32, FR, {}),
    (F.PowerOfTwoCeilExponentF32, FR, {}), (F.IsNanBf16, FR, {}),
    (I.BitwiseXor, IR, dict(width=1)), (I.BitwiseXor, IR, dict(width=32)), (I.BitwiseXor3, IR, dict(width=16)),
    (I.BitwiseAnd, IR, dict(width=64)), (I.BitwiseSelect, IR, dict(width=8)), (I.IntegerAdd, IR, dict(width=64)),
    (I.IntegerSubtract, IR, dict(width=32)), (I.IntegerMultiply, IR, dict(width=32)), (I.SignedDivide, IR, dict(width=32)),
    (I.SignedRemainder, IR, dict(width=32)), (I.SignedLessOrEqual, IR, dict(width=64)),
    (I.UnsignedGreaterOrEqual, IR, dict(width=32)), (I.ShiftLeft, IR, dict(width=64)),
    (I.ArithmeticShiftRight, IR, dict(width=64)), (I.SignedToF32, IR, dict(width=8)), (I.SignedToF32, IR, dict(width=32)),
    (I.SignedToF32, IR, dict(width=64)), (I.ZeroExtend, IR, dict(width=8, out_width=64)),
    (I.Truncate, IR, dict(width=64, out_width=8)), (I.SignedNarrow, IR, dict(width=64, out_width=32)), (I.PackBytes, IR, {}),
    (I.TableIndex, IR, {}),
    *((D.ExpF32, DR, dict(routine=r)) for r in ("correctly_rounded", "cuda_expf")),
    *((D.Exp2F32, DR, dict(routine=r)) for r in ("cuda_exp2f", "ex2_approx", "polynomial")),
    *((D.LogF32, DR, dict(routine=r)) for r in D.LOG_ROUTINES),
    *((D.Log2F32, DR, dict(routine=r)) for r in ("cuda_log2f", "special_function")),
    (D.SpecialFunctionLog2MantissaF32, DR, {}), (D.ReciprocalF32, DR, dict(routine="cuda_fdividef")),
    (D.TanhF32, DR, dict(routine="correctly_rounded")), (D.TanhBfloat16, DR, dict(routine="correctly_rounded")),
    *((D.SigmoidF32, DR, dict(routine=r)) for r in D.SIGMOID_ROUTINES),
    (D.ExpDifferenceF32, DR, dict(routine="triton")), (D.SqrtF32ToBf16, DR, {}), (D.Exp2Table, DR, {}),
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
    (F.SubtractF32, dict(nan="gpu"), "boolean_scalar", "F32Sub_v3"),
    (F.SubtractF32, dict(nan="canonical"), "boolean_scalar", "F32Sub_v4"),
    (F.CompareZeroF32, dict(comparison="greater", flush_to_zero=True), "boolean_sparse_mla_split", "F32GtZeroFtz_v2"),
    (F.PowerOfTwoCeilF32, {}, "boolean_deepgemm", "Fp8Ue8m0Ceil_v2"),
    (I.SignedToF32, dict(width=32), "boolean_dsa", "I32ToF32_v2"),
    (I.SignedLessOrEqual, dict(width=64), "boolean_torch_words", "I64Le_v2"),
    (D.ExpF32Scale, {}, "boolean_moe", "NvExpfOut_v1"),
    (D.Exp2F32, dict(routine="ex2_approx"), "boolean_moe", "Ex2Approx_v2"),
])
def test_lowering_is_the_replaced_definition(new, statics, module, key):
    got = L.lower(bind(new, **statics))
    assert (got.ands, got.type) == _pin(module, key)
