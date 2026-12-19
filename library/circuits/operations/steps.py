"""The callees of a body written once for words and for bits: ``steps.<name>(*colls)`` is a Call of the table's Definition
``<name>``, and each constant is called once a body."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import bind
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import cast as BC
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, concat

from operations.math import bits as T
from operations.math import float as F
from operations.math import int as I
from operations.math import words as W

__all__ = ["BITS", "BIT_TYPES", "Ops", "Steps", "TYPED_BITS", "TypedOps", "Types", "bit_ops", "typed_bit_ops"]


class Ops:
    """``word(bits)`` is a constant 32-bit word and ``neg(x)`` the f32 negation."""

    def __init__(self, B, defs: dict, word, neg):
        self.B, self._defs, self._word, self.neg, self._words = B, defs, word, neg, {}

    def word(self, bits: int):
        if bits not in self._words:
            self._words[bits] = self._word(bits)
        return self._words[bits]

    def __getattr__(self, name: str):
        d = self._defs[name]
        return lambda *a: self.B.call(d, *a)


class Types:
    """The leaf types of a body's values: words, or bit arrays."""

    def __init__(self, bf16, f32, bit, e4m3, e8m0, i32):
        self.bf16, self.f32, self.bit, self.e4m3, self.e8m0, self.i32 = bf16, f32, bit, e4m3, e8m0, i32


class TypedOps(Ops):
    """`Ops` with ``half(bits)``, a constant bf16, ``T`` the leaf types and ``leaf`` the leaves of one bf16 (1 on words, 16 on
    bits)."""

    def __init__(self, B, defs: dict, word, neg, half, T: Types, leaf: int):
        super().__init__(B, defs, word, neg)
        self._half, self._halves, self.T, self.leaf = half, {}, T, leaf

    def half(self, bits: int):
        if bits not in self._halves:
            self._halves[bits] = self._half(bits)
        return self._halves[bits]


class Steps:
    """``word(bits)`` is a constant f32 word, ``zero16()`` the bf16 zero and ``leaf`` the leaves of one bf16 (1 on words, 16 on
    bits)."""

    def __init__(self, B, defs: dict, word, zero16, leaf: int, bf16=W.BF16, f32=W.F32):
        self.B, self._defs, self._word, self._zero16, self.leaf, self.bf16, self.f32 = B, defs, word, zero16, leaf, bf16, f32
        self._words: dict = {}
        self._z16 = None

    def word(self, bits: int):
        if bits not in self._words:
            self._words[bits] = self._word(bits)
        return self._words[bits]

    def zero16(self):
        if self._z16 is None:
            self._z16 = self._zero16()
        return self._z16

    def __getattr__(self, name: str):
        d = self._defs[name]
        return lambda *a: self.B.call(d, *a)


_INTEGER = dict(iadd=EW.I32Add, iand=bind(I.BitwiseAnd, width=32), isub=bind(I.IntegerSubtract, width=32),
                i2f=bind(I.SignedToF32, width=32))
#: `bit_ops`' Boolean Definitions
BITS = dict(_INTEGER, cvt=BC.Bf16ToF32, add=EW.F32Add, mul=EW.F32Mul, fma=EW.F32Fma, fma_ftz=BA.F32FmaFtz, div=EW.F32Div,
            rcp=BM.DivFullRcp, scale_a=BM.DivFullScaleA, rsqrt=BM.RsqrtApprox, ex2=BM.MufuEx2Ftz, fabs=SC.F32Fabs,
            fmaxf=SC.F32Fmaxf, e4m3=SC.F32ToE4m3Sat, ceil=bind(F.CeilF32, flush_to_zero=True), isel=SC.SelectI32,
            dot=BG.HopperE4m3QgmmaDot32)
#: `typed_bit_ops`' Boolean Definitions
TYPED_BITS = dict(_INTEGER, add=EW.F32AddV4, mul=EW.F32MulV4, fma=EW.F32FmaV4, fmax=SC.F32Fmaxf, eq=SC.F32Eq, sel=SC.SelectF32,
                  bsel=SC.SelectBf16, guard=BA.GuardNegInfZero, ex2=BM.MufuEx2Ftz, rcp=BM.MufuRcpFtz, fabs=SC.F32Fabs,
                  geu=bind(F.GreaterOrEqualUnorderedF32), uge=bind(I.UnsignedGreaterOrEqual, width=32), cvt=BG.F2fpBf16,
                  e4m3=SC.E4m3ToF32, e8m0=bind(F.ConvertE8m0ToBf16, routine="cuda"), bmul=EW.Bf16MulBf16)
BIT_TYPES = Types(T.BF16, T.F32, T.BIT, T.E8, T.E8, T.I32)


def _negate(B):
    return lambda x: Coll(T.F32, concat([x.refs.slice(0, 31), B.call(BL.NOT, x[31]).refs]))


def bit_ops(B) -> Ops:
    c = T.Bits(B)
    return Ops(B, BITS, lambda v: c.word(v, 32), _negate(B))


def typed_bit_ops(B, defs: dict | None = None) -> TypedOps:
    """`TypedOps` over `TYPED_BITS`, or over ``defs``."""
    c = T.Bits(B)
    return TypedOps(B, TYPED_BITS if defs is None else defs, lambda v: c.word(v, 32), _negate(B), lambda v: c.word(v, 16),
                    BIT_TYPES, 16)
