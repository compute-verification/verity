"""The transcendental routines as a GPU's math library and special-function unit compute them: one Definition per function.

    LibdeviceExp_v1                     (x: f32) -> f32        expf: `LibdeviceExpReduce_v1`, MUFU.EX2, `LibdeviceExpScale_v1`
    LibdeviceExpReduce_v1               (x: f32) -> (f32, u8)  the ex2 operand and the low byte of the fma.rm magic number
    LibdeviceExpScale_v1                (e: f32, L: u8) -> f32 e * 2^(L - 127)
    Exp2Approximate_v1                  (t: f32) -> f32        ex2.approx.f32: `Exp2ApproximateReduce_v1`, MUFU.EX2,
                                                               `Exp2ApproximateScale_v1`
    LibdeviceExp2_v1                    (x: f32) -> f32        exp2f
    LibdeviceLog_v1{FTZ, NAN}           (a: f32) -> f32        logf
    LibdeviceLog2_v1                    (x: f32) -> f32        log2f
    LibdeviceFastDivideReciprocal_v1    (x: f32) -> f32        __fdividef(1, x)
    Log2ApproximateFlushToZero_v1       (x: f32) -> f32        lg2.approx.ftz.f32
    Log2ApproximateMantissa_v1          (x: f32) -> f32        lg2 of the mantissa alone
    Exp2Table_v1                        (t: u8) -> u32         the 2^(-t/...) table's word at t, its words constants
    ExpOfDifferenceApproximate_v1       (x, m: f32) -> f32     ex2.approx.f32(RN(RN(x - m) * log2(e)))
    F32SquareRootToBf16_v1              (s: f32) -> bf16       bf16(sqrt.rn(s))
    F64PowerHalf_v1                     (x: f64) -> (f64, bit) x ** 0.5 by the host's pow, and x a positive normal
    Sigmoid_v1{ROUTINE}                 (x: f32) -> f32        0.5 tanh(0.5 x) + 0.5, by ``accurate`` or ``tanh_approximate``
    Exp2Polynomial_v1                   (x: f32) -> f32        2^x by a cubic and an exponent shift

``NAN`` is "gpu" (every NaN result 0x7FFFFFFF) or "quiet" (a NaN operand quieted, any other operand below zero 0xFFC00000).
Sigmoid and Exp2Polynomial are their word bodies on bits, each Call the Boolean version of its Definition. The reference is
`libdevice_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits
from verity.circuits.boolean.table import WORD_BITS, read
from verity.circuits.boolean.trace import definition, part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean.sqrt import f32_sqrt_rn
from verity.circuits.ops.boolean.versions import lift_body
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry import masked_mha_fa4 as FA4
from op_circuits.registry import moe as MOE
from op_circuits.registry import trtllm_moe as TM
from op_circuits.registry.boolean_dsa import flat
from op_circuits.registry.boolean_flashmla import _exp2, _log2, _rcp1, flat_twice
from op_circuits.registry.boolean_gate_ops import mufu_lg2_mantissa
from op_circuits.registry.boolean_moe import ex2_approx_in, ex2_approx_out, nv_expf_in, nv_expf_out
from op_circuits.registry.boolean_sparse_mla_split import mufu_lg2
from op_circuits.registry.gumbel_boolean import nv_logf
from op_circuits.registry.int8_exact import exp2_lut127_words
from op_circuits.registry.mla import exp_sub
from op_circuits.registry.torch_optim import pow_half

from operations.math.float import _Shared

__all__ = ["Exp2Approximate", "Exp2ApproximateReduce", "Exp2ApproximateScale", "Exp2Polynomial", "Exp2Table",
           "ExpOfDifferenceApproximate", "F32SquareRootToBf16", "F64PowerHalf", "LibdeviceExp", "LibdeviceExp2",
           "LibdeviceExpReduce", "LibdeviceExpScale", "LibdeviceFastDivideReciprocal", "LibdeviceLog", "LibdeviceLog2",
           "LOG_NANS", "Log2ApproximateFlushToZero", "Log2ApproximateMantissa", "ROUTINES", "Sigmoid"]

BIT = BL.BIT
U8 = Array(8, BIT)
BF16 = Array(16, BIT)
F32 = U32 = Array(32, BIT)
F64 = Array(64, BIT)
_X = (("x", F32),)


def _one(name: str, params, ret, body, doc: str) -> CompositeDefinition:
    return CompositeDefinition(name, 1, (), lambda S: (params, ret), body, doc=doc, conformance="exact-model-tested")


# --- exp: range reduction, MUFU.EX2, scaling ---------------------------------------------------------------------------------

LibdeviceExpReduce = definition("LibdeviceExpReduce", 1, nv_expf_in, _X, Tuple(F32, U8),
                                doc="expf up to its MUFU.EX2: the ex2 operand and the low byte of the fma.rm magic number")
LibdeviceExpScale = definition("LibdeviceExpScale", 1, nv_expf_out, (("e", F32), ("L", U8)), F32,
                               doc="expf after its MUFU.EX2: e * 2^(L - 127), an FMUL's NaN words")


def _exp(B, S, x):
    reduced = B.call(LibdeviceExpReduce, x)
    return B.call(LibdeviceExpScale, B.call(BM.MufuEx2Ftz, reduced[0]), reduced[1])


LibdeviceExp = _one("LibdeviceExp", _X, F32, _exp, "libdevice expf: the range reduction, MUFU.EX2 (ftz), the scaling by 2^j")

Exp2ApproximateReduce = definition("Exp2ApproximateReduce", 1, ex2_approx_in, (("t", F32),), Tuple(F32, Array(1, BIT)),
                                   doc="ex2.approx.f32 before its MUFU.EX2: the operand (t * 0.5 below -126) and whether "
                                       "t < -126")
Exp2ApproximateScale = definition("Exp2ApproximateScale", 1, ex2_approx_out, (("y", F32), ("small", Array(1, BIT))), F32,
                                  doc="ex2.approx.f32 after its MUFU.EX2: y * y where t < -126")


def _exp2_approximate(B, S, t):
    reduced = B.call(Exp2ApproximateReduce, t)
    return B.call(Exp2ApproximateScale, B.call(BM.MufuEx2Ftz, reduced[0]), reduced[1])


Exp2Approximate = _one("Exp2Approximate", (("t", F32),), F32, _exp2_approximate,
                       "ex2.approx.f32: MUFU.EX2 (ftz), a subnormal result by squaring the root of half the operand")

# --- the flat libdevice routines: each one traced circuit --------------------------------------------------------------------

LibdeviceExp2 = flat("LibdeviceExp2", 1, [], lambda S: (_X, F32), _exp2, None)
LibdeviceExp2.doc = "libdevice exp2f: below -126 (setp.geu, so a NaN takes MUFU directly) MUFU.EX2 of x / 2 squared, else of x"
LibdeviceLog2 = flat_twice("LibdeviceLog2", 1, lambda S: (_X, F32), _log2, None)
LibdeviceLog2.doc = "libdevice log2f"
LibdeviceFastDivideReciprocal = flat("LibdeviceFastDivideReciprocal", 1, [], lambda S: (_X, F32), _rcp1, None)
LibdeviceFastDivideReciprocal.doc = "__fdividef(1.0f, x): MUFU.RCP, 0 for |x| beyond 2^126"


#: the NaN words of `LibdeviceLog`
LOG_NANS = ("gpu", "quiet")


def _log(C, S, a):
    if S.NAN not in LOG_NANS:
        raise ValueError(f"NAN={S.NAN!r}: one of {LOG_NANS}")
    return nv_logf(C, a, gpu=S.NAN == "gpu", ftz=S.FTZ)


LibdeviceLog = part("LibdeviceLog", ("FTZ", "NAN"), lambda S: ((("a", F32),), F32), _log,
                    "libdevice logf, flushing subnormals under FTZ, its NaN results by ``NAN``")

# --- the special-function unit and its neighbours ----------------------------------------------------------------------------

Log2ApproximateFlushToZero = definition("Log2ApproximateFlushToZero", 1, lambda C, x: mufu_lg2(_Shared(C), x), _X, F32,
                                        doc="lg2.approx.ftz.f32: MUFU.LG2's interpolator as one carry-save sum")
Log2ApproximateMantissa = definition("Log2ApproximateMantissa", 1, mufu_lg2_mantissa, _X, F32,
                                     doc="lg2 of x's mantissa alone, MUFU.LG2's interpolant rounded toward zero; +0 at m = 0")
Exp2Table = definition("Exp2Table", 1, lambda C, t: read(C, t, [const_bits(w, WORD_BITS) for w in exp2_lut127_words()], 8, 2),
                       (("t", U8),), U32, doc="the exp2 table's word at t, its 256 words constants in the gates")
ExpOfDifferenceApproximate = definition("ExpOfDifferenceApproximate", 1, exp_sub, (("x", F32), ("m", F32)), F32,
                                        doc="exp(x - m) as ex2.approx.f32(RN(RN(x - m) * log2(e)))")
F32SquareRootToBf16 = definition("F32SquareRootToBf16", 1,
                                 lambda C, s: fp.f32_to_bf16(C, f32_sqrt_rn(C, s), W.BF16_NAN_F2FP), (("s", F32),), BF16,
                                 doc="bf16(sqrt.rn(s)), NaN 0x7FFF")
F64PowerHalf = definition("F64PowerHalf", 1, lambda C, x: (lambda r: [r[0], [r[1]]])(pow_half(C, x)), (("x", F64),),
                          Tuple(F64, BIT), doc="(x ** 0.5, ok) as the host computes it: 1.0 at x = 1, else glibc's pow; ok is "
                                               "x a positive normal")

# --- word bodies on bits -----------------------------------------------------------------------------------------------------

#: the routines of `Sigmoid`, each a word body
ROUTINES = {"accurate": MOE.NvSigmoid, "tanh_approximate": TM.SigmoidMufuTanh}


def _sigmoid(B, S, x):
    if S.ROUTINE not in ROUTINES:
        raise ValueError(f"ROUTINE={S.ROUTINE!r}: one of {sorted(ROUTINES)}")
    return lift_body(bind(ROUTINES[S.ROUTINE]))(B, S, x)


Sigmoid = CompositeDefinition(
    "Sigmoid", 1, ("ROUTINE",), lambda S: (_X, F32), _sigmoid, conformance="exact-model-tested",
    doc="0.5f * tanhf(0.5f * x) + 0.5f: ``accurate`` CUDA's tanhf by MUFU.EX2 and MUFU.RCP, an odd polynomial below 0.6; "
        "``tanh_approximate`` FMUL.FTZ, MUFU.TANH, FFMA.FTZ")
Exp2Polynomial = _one("Exp2Polynomial", _X, F32, lambda B, S, x: lift_body(bind(FA4.Ex2Poly3))(B, S, x),
                      "2^x as x clamped at -127, r = x + 1.5 2^23 rounded down, the cubic in f = x - (r - 1.5 2^23), and r's "
                      "bits shifted by 23 added")
