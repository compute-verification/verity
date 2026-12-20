"""The scalar routines of `operations.math` on words under the ids the evaluator knows them by: each is `words.word` of its
routine at a binding, with that id and those parameter names."""
from __future__ import annotations

from verity.circuits.defs import PrimitiveDefinition as Primitive

from operations.math.float import CeilF32, DivisionScaleF32, FmaF32, GreaterThanF32, MaxF32, SqrtF32, SubtractF32
from operations.math.int import BitwiseAnd, BitwiseSelect, BitwiseXor, IntegerSubtract, SignedNarrow, SignedToF32
from operations.math.libdevice import ExpF32, LogF32, TanhF32
from operations.math.words import on_bits, word
from operations.unregistered import PrimitiveDefinition

__all__ = ["BitXor", "DivFullScaleAV2", "F32CeilFtz", "F32ExpRn", "F32FmaRm", "F32FmaRmV2", "F32GtStrict", "F32LogRn",
           "F32MaxRef", "F32Sqrt", "F32Sub", "F32SubV2", "F32TanhRn", "I32Sub", "I32ToF32", "I64ToI32", "NvLogf", "NvLogfV2",
           "SelectBit", "U32And", "U32Xor"]


#: word primitive id -> its Boolean Definition, the routine's
ON_BITS: dict = {}


def _named(name: str, version: int, routine: Primitive, *params: str) -> Primitive:
    p = PrimitiveDefinition(name, version, tuple((n, t) for n, (_, t) in zip(params, routine.params, strict=True)),
                            routine.ret, routine.evaluate, doc=routine.doc, conformance=routine.conformance)
    ON_BITS[p.id] = on_bits(routine)
    return p


F32Sub = _named("F32Sub", 1, word(SubtractF32, nan="canonical"), "a", "b")
F32SubV2 = _named("F32Sub", 2, word(SubtractF32, nan="gpu"), "a", "b")
F32Sqrt = _named("F32Sqrt", 1, word(SqrtF32), "x")
F32MaxRef = _named("F32MaxRef", 1, word(MaxF32), "a", "b")
F32GtStrict = _named("F32GtStrict", 1, word(GreaterThanF32), "a", "b")
F32CeilFtz = _named("F32CeilFtz", 1, word(CeilF32, flush_to_zero=True), "x")
F32FmaRm = _named("F32FmaRm", 1, word(FmaF32, routine="round_down", nan="canonical"), "a", "b", "c")
F32FmaRmV2 = _named("F32FmaRm", 2, word(FmaF32, routine="round_down", nan="gpu"), "a", "b", "c")
DivFullScaleAV2 = _named("DivFullScaleA", 2, word(DivisionScaleF32), "a", "b")
F32ExpRn = _named("F32ExpRn", 1, word(ExpF32, routine="correctly_rounded"), "x")
F32LogRn = _named("F32LogRn", 1, word(LogF32, routine="correctly_rounded"), "x")
F32TanhRn = _named("F32TanhRn", 1, word(TanhF32, routine="correctly_rounded"), "x")
NvLogf = _named("NvLogf", 1, word(LogF32, routine="cuda_logf_quiet_nan"), "a")
NvLogfV2 = _named("NvLogf", 2, word(LogF32, routine="cuda_logf"), "a")
I32Sub = _named("I32Sub", 1, word(IntegerSubtract, width=32), "a", "b")
U32And = _named("U32And", 1, word(BitwiseAnd, width=32), "a", "b")
I32ToF32 = _named("I32ToF32", 1, word(SignedToF32, width=32), "a")
I64ToI32 = _named("I64ToI32", 1, word(SignedNarrow, width=64, out_width=32), "t")
BitXor = _named("BitXor", 1, word(BitwiseXor, width=1), "a", "b")
U32Xor = _named("U32Xor", 1, word(BitwiseXor, width=32), "a", "b")
SelectBit = _named("SelectBit", 1, word(BitwiseSelect, width=1), "c", "a", "b")
