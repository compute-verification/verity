"""The scalar word primitives the rules emit beside the core's: each a routine of `operations.math` at its binding
(`operations.math.words.word`), whose Boolean version is that Definition."""

from __future__ import annotations

from operations.math import float as MF
from operations.math import int as MI
from operations.math import libdevice as MD
from operations.math.words import word

#: f32 subtraction: torch CPU's (a NaN 0x7FC00000) and the GPU's (0x7FFFFFFF)
SubtractF32, SubtractF32Gpu = word(MF.SubtractF32, nan="canonical"), word(MF.SubtractF32, nan="gpu")
SqrtF32, MaxF32, GreaterThanF32, RintF32 = word(MF.SqrtF32), word(MF.MaxF32), word(MF.GreaterThanF32), word(MF.RintF32)
#: the correctly rounded `exp`, and CUDA's `expf` and `logf` as torch builds them (no flush to zero)
ExpF32, ExpF32Cuda = word(MD.ExpF32, routine="correctly_rounded"), word(MD.ExpF32, routine="cuda_expf")
LogF32Cuda = word(MD.LogF32, routine="cuda_logf_no_flush")

AddI64, AndI64 = word(MI.IntegerAdd, width=64), word(MI.BitwiseAnd, width=64)
ShiftLeftI64, ShiftRightI64 = word(MI.ShiftLeft, width=64), word(MI.ArithmeticShiftRight, width=64)
LessOrEqualI64, SelectI64 = word(MI.SignedLessOrEqual, width=64), word(MI.BitwiseSelect, width=64)

#: conversions: int64 saturated to int32, its low byte, a byte zero-extended, and the GPU's between f32, f16 and int64
I64ToI32 = word(MI.SignedNarrow, width=64, out_width=32)
I64ToU8, U8ToI64 = word(MI.Truncate, width=64, out_width=8), word(MI.ZeroExtend, width=8, out_width=64)
I64ToF32, F32ToI64 = word(MI.SignedToF32, width=64), word(MF.ConvertF32ToI64, routine="toward_zero")
F32ToF16, F16ToF32 = word(MF.ConvertF32ToF16, routine="nearest_even"), word(MF.ConvertF16ToF32)
#: the radix key torch's CUDA topk and kthvalue select on, and its inverse
F32ToOrderKey, OrderKeyToF32 = word(MF.ConvertF32ToOrderKey), word(MF.ConvertOrderKeyToF32)
