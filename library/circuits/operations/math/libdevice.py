"""The transcendental scalar functions: one Definition per function and format, ``routine`` the code that computes it.

    ExpF32_v1{routine}              (x: f32) -> f32         correctly_rounded; cuda_expf: ExpF32Reduction, MUFU.EX2, ExpF32Scale
    ExpF32Reduction_v1              (x: f32) -> (f32, u8)   expf to its MUFU.EX2: the operand, the magic number's low byte
    ExpF32Scale_v1                  (e: f32, L: u8) -> f32  expf after it: e * 2^(L - 127)
    Exp2F32_v1{routine}             (x: f32) -> f32         cuda_exp2f; ex2_approx: Exp2F32Reduction, MUFU.EX2,
                                                            Exp2F32Scale; polynomial: a cubic and an exponent shift
    LogF32_v1{routine}              (a: f32) -> f32         correctly_rounded, cuda_logf, cuda_logf_no_flush, cuda_logf_quiet_nan
    Log2F32_v1{routine}             (x: f32) -> f32         cuda_log2f; special_function: SpecialFunctionLog2F32
    SpecialFunctionLog2F32_v1       (x: f32) -> f32         lg2.approx.ftz.f32: MUFU.LG2's interpolator
    SpecialFunctionLog2MantissaF32_v1  (x: f32) -> f32      MUFU.LG2's interpolant of the mantissa alone
    ReciprocalF32_v1{routine}       (x: f32) -> f32         cuda_fdividef: __fdividef(1, x)
    TanhF32_v1{routine}, TanhBf16_v3{routine}               correctly_rounded (bf16: of the f32 rounding)
    SigmoidF32_v1{routine}          (x: f32) -> f32         0.5 tanh(0.5 x) + 0.5: cuda_accurate, tanh_approx
    ExpDifferenceF32_v1{routine}    (x, m: f32) -> f32      exp(x - m): triton, ex2.approx(RN(RN(x - m) log2 e))
    SqrtF32ToBf16_v1                (s: f32) -> bf16        bf16(sqrt.rn(s))
    PowHalfF64_v1{routine}          (x: f64) -> (f64, bit)  x ** 0.5: glibc, and whether x is a positive normal
    Exp2Table_v1                    (t: u8) -> u32          the exp2 table's word at t, its words constants

cuda_logf flushes subnormals and gives every NaN 0x7FFFFFFF; cuda_logf_no_flush is its build without flushing;
cuda_logf_quiet_nan quiets a NaN operand and gives any other operand below zero 0xFFC00000. The polynomial, cuda_accurate and tanh_approx routines are bodies
over the word primitives' Boolean versions.
The reference is `libdevice_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, ZERO, const_bits
from verity.circuits.boolean.table import WORD_BITS, read
from verity.circuits.boolean.trace import trace
from verity.circuits.defs import bind
from verity.circuits.evaluation import bits as BS
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean.sqrt import f32_sqrt_rn

from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.fp32 import F32FmaFtzV2, F32FmaV2, F32Mul, F32MulFtzV2
from verity.circuits.ops.mufu import MufuEx2Ftz, MufuRcpFtz, MufuTanh
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import F32BitsShl23, F32Fabs, F32Fmaxf, F32Neg, I32Add, SelectF32
from verity.circuits.ops import fp32 as FW
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.math import exp as E
from operations.math import log as L
from operations.math.f64 import pow_half
from operations.math.float import FmaF32, GreaterThanF32, SubtractF32, _Shared
from operations.math.routines import body, build, choose, gates, routines
from operations.math.tanh import TANH_FN, tanh_bf16, tanh_f32
from operations.replay import replay, replayed
from operations.steps import typed_bit_ops

__all__ = ["Exp2F32", "Exp2F32Reduction", "Exp2F32Scale", "Exp2Table", "ExpDifferenceF32", "ExpF32", "ExpF32Reduction",
           "ExpF32Scale", "LOG_ROUTINES", "Log2F32", "LogF32", "PowHalfF64", "ReciprocalF32", "SIGMOID_ROUTINES", "SigmoidF32",
           "SpecialFunctionLog2F32", "SpecialFunctionLog2MantissaF32", "SqrtF32ToBf16", "TanhBf16", "TanhF32"]

BIT = BL.BIT
U8 = Array(8, BIT)
BF16 = Array(16, BIT)
F32 = U32 = Array(32, BIT)
F64 = Array(64, BIT)
_X = (("x", F32),)


def _sig(params, ret):
    return lambda S: (params, ret)


def _plain(name: str, params, ret, f, doc: str):
    """``name`` of the one build routine ``f(C, *elements)``."""
    return routines(name, (), _sig(params, ret), lambda S: build(lambda C, S, *e: f(C, *e)), doc)


def _routine(name: str, params, ret, table: dict, doc: str, *, builder: bool = True, version: int = 1):
    """``name{routine}``, ``table`` its routines by value."""
    return routines(name, ("routine",), _sig(params, ret), lambda S: choose(S, "routine", table), doc, builder=builder,
                    version=version)


def _flat(body_, params, ret):
    """The gates of the word body ``body_`` over Boolean Definitions, compiled and replayed as one circuit."""
    return replayed(EW.on_bits("Flat", 1, (), _sig(params, ret), body_, None, register=False), (), _sig(params, ret))


def _flat_twice(body_, params, ret):
    """`_flat` traced a second time over the gates of its first trace, so a repeated XOR of a form the first could not track is
    one wire."""
    inner = EW.on_bits("Flat", 1, (), _sig(params, ret), body_, None, register=False)

    def make(S):
        c = BS.compile(bind(inner))
        first = trace(lambda C, *x: [replay(c, C, [f for e in x for f in e])], [t for _, t in params], ret)

        def run(C, *x):
            w = [ZERO, ONE, *(f for e in x for f in e)]
            for kind, (a, *b) in first.gates:
                w.append(C.AND(w[a], w[b[0]]) if kind == "and" else w[a] ^ w[b[0]] if kind == "xor" else NOT(w[a]))
            return [w[i] for i in first.outputs]
        return run
    return make


class _Lifted:
    """A word body's Calls on bits: ``lifted(word, *colls)`` is a Call of the word Definition's Boolean version, and
    ``lifted.word(bits)`` a constant f32 word, called once."""

    def __init__(self, B):
        self.B, self.words = B, {}

    def __call__(self, word, *colls):
        return self.B.call(boolean_version(word), *colls)

    def word(self, bits: int):
        if bits not in self.words:
            self.words[bits] = self.B.call(boolean_version(const(32, bits)))
        return self.words[bits]


def _exp2_polynomial(B, S, x):
    """x clamped at -127, r = x + (2^23 + 2^22) rounded down (fma.rm by 1), f = x - (r - (2^23 + 2^22)), the cubic
    1 + f (c1 + f (c2 + f c3)) by fma.rn, and its bits plus r's shifted left by 23."""
    on = _Lifted(B)
    one, round_ = 0x3F800000, 0x4B400000
    subtract = bind(SubtractF32, nan="gpu")
    xc = on(F32Fmaxf, x, on.word(0xC2FE0000))
    r = B.call(bind(FmaF32, routine="round_down", nan="gpu"), xc, on.word(one), on.word(round_))
    f = B.call(subtract, xc, B.call(subtract, r, on.word(round_)))
    o = on.word(0x3D9DF09D)
    for c in (0x3E6906A4, 0x3F31F519, one):
        o = on(F32FmaV2, o, f, on.word(c))
    return on(I32Add, on(F32BitsShl23, r), o)


def _sigmoid_accurate(B, S, x):
    """CUDA's tanhf of h = x / 2: 1 - 2 / (2^(2|h| log2 e) + 1) by MUFU.EX2 and MUFU.RCP with h's sign for 0.6 <= |h| < 9.01,
    1 with h's sign beyond, an odd degree-9 polynomial below; then one FFMA. ``|h| >= c`` is ``|h| > pred(c)``."""
    on = _Lifted(B)
    greater = bind(GreaterThanF32)
    zero, half, one = on.word(0), on.word(0x3F000000), on.word(0x3F800000)
    h = on(F32Mul, x, half)
    ah = on(F32Fabs, h)
    r = on(MufuRcpFtz, on(FW.F32Add, on(MufuEx2Ftz, on(F32Mul, ah, on.word(0x4038AA3B))), one))
    big = on(SelectF32, B.call(greater, ah, on.word(0x41102CB3)), one, on(FW.F32Fma, r, on.word(FW.bits_of(-2.0)), one))
    big = on(SelectF32, B.call(greater, zero, h), on(F32Neg, big), big)
    s = on(F32Mul, h, h)
    p = on(FW.F32Fma, s, on.word(0x3C80F082), on.word(0xBD563CAE))
    p = on(FW.F32Fma, s, p, on.word(0x3E085941))
    p = on(FW.F32Fma, s, p, on.word(0xBEAAA9ED))
    q = on(FW.F32Fma, s, p, zero)
    t = on(SelectF32, B.call(greater, ah, on.word(0x3F199999)), big, on(FW.F32Fma, h, q, h))
    return on(FW.F32Fma, t, half, half)


def _sigmoid_tanh_approx(B, S, x):
    on = _Lifted(B)
    half = on.word(0x3F000000)
    return on(F32FmaFtzV2, on(MufuTanh, on(F32MulFtzV2, x, half)), half, half)


def _reciprocal(B, S, x):
    """``__fdividef(1, x)``: MUFU.RCP of x, scaled by 2^24 below 2^-126 and the result scaled back."""
    o = typed_bit_ops(B)
    p = o.geu(o.fabs(x), o.word(0x00800000))
    r = o.rcp(o.sel(p, x, o.mul(x, o.word(0x4B800000))))
    return o.mul(r, o.sel(p, o.word(0x3F800000), o.word(0x4B800000)))


def _stages(reduction, scale):
    def run(B, S, x):
        r = B.call(reduction, x)
        return B.call(scale, B.call(BM.MufuEx2Ftz, r[0]), r[1])
    return body(run)


# --- exp and exp2 -------------------------------------------------------------------------------------------------------------

ExpF32Reduction = _plain("ExpF32Reduction", _X, Tuple(F32, U8), E.nv_expf_in,
                         "expf up to its MUFU.EX2: the ex2 operand and the low byte of the fma.rm magic number")
ExpF32Scale = _plain("ExpF32Scale", (("e", F32), ("L", U8)), F32, E.nv_expf_out,
                     "expf after its MUFU.EX2: e * 2^(L - 127), an FMUL's NaN words")
ExpF32 = _routine("ExpF32", _X, F32, {"correctly_rounded": build(lambda C, S, x: E.exp_rn(C, x)),
                                      "cuda_expf": _stages(ExpF32Reduction, ExpF32Scale)},
                  "exp(x): correctly_rounded (subnormals kept, NaN 0x7FC00000), or libdevice expf (cuda_expf)")

Exp2F32Reduction = _plain("Exp2F32Reduction", (("t", F32),), Tuple(F32, Array(1, BIT)), E.ex2_approx_in,
                          "ex2.approx.f32 before its MUFU.EX2: the operand (t * 0.5 below -126) and whether t < -126")
Exp2F32Scale = _plain("Exp2F32Scale", (("y", F32), ("small", Array(1, BIT))), F32, E.ex2_approx_out,
                      "ex2.approx.f32 after its MUFU.EX2: y * y where t < -126")
Exp2F32 = _routine("Exp2F32", _X, F32, {"cuda_exp2f": gates(_flat(lambda B, S, x: E.exp2f(typed_bit_ops(B), x), _X, F32)),
                                        "ex2_approx": _stages(Exp2F32Reduction, Exp2F32Scale),
                                        "polynomial": body(_exp2_polynomial)},
                   "2^x: libdevice exp2f (cuda_exp2f), ex2.approx.f32 (ex2_approx), or x clamped at -127, the cubic in its "
                   "fraction and its integer part added to the exponent (polynomial)", builder=False)

# --- log and log2 -------------------------------------------------------------------------------------------------------------

#: `LogF32`'s routines: the correctly rounded one and libdevice logf's builds (flush, gpu NaN)
LOG_ROUTINES = {"correctly_rounded": lambda C, a: L.log_rn(C, a),
                "cuda_logf": lambda C, a: L.nv_logf(C, a),
                "cuda_logf_no_flush": lambda C, a: L.nv_logf(C, a, ftz=False),
                "cuda_logf_quiet_nan": lambda C, a: L.nv_logf(C, a, gpu=False)}
LogF32 = routines("LogF32", ("routine",), _sig((("a", F32),), F32),
                  lambda S: build(lambda C, S, a: choose(S, "routine", LOG_ROUTINES)(C, a)),
                  "ln(a): correctly_rounded (a < 0 and NaN 0x7FC00000), or libdevice logf")
SpecialFunctionLog2F32 = _plain("SpecialFunctionLog2F32", _X, F32, lambda C, x: L.mufu_lg2(_Shared(C), x),
                                "lg2.approx.ftz.f32: MUFU.LG2's interpolator as one carry-save sum")
SpecialFunctionLog2MantissaF32 = _plain("SpecialFunctionLog2MantissaF32", _X, F32, L.mufu_lg2_mantissa,
                                        "log2 of x's mantissa alone, MUFU.LG2's interpolant rounded toward zero; +0 at m = 0")
Log2F32 = _routine("Log2F32", _X, F32, {"cuda_log2f": gates(_flat_twice(lambda B, S, x: L.log2f(typed_bit_ops(B), x), _X, F32)),
                                        "special_function": body(lambda B, S, x: B.call(SpecialFunctionLog2F32, x))},
                   "log2(x): libdevice log2f (cuda_log2f), or lg2.approx.ftz.f32 (special_function)", builder=False)

# --- reciprocal, tanh, sigmoid ------------------------------------------------------------------------------------------------

ReciprocalF32 = _routine("ReciprocalF32", _X, F32, {"cuda_fdividef": gates(_flat(_reciprocal, _X, F32))},
                         "1 / x as __fdividef(1.0f, x): MUFU.RCP, 0 for |x| beyond 2^126", builder=False)
TanhF32 = _routine("TanhF32", _X, F32, {"correctly_rounded": build(lambda C, S, x: tanh_f32(C, x, *TANH_FN))},
                   "RN(tanh(x)) by fixed-point exp and division, NaN 0x7FC00000")
# v3: TanhBf16_v1 and _v2 are the old library's until it is deleted.
TanhBf16 = _routine("TanhBf16", (("x", BF16),), BF16, {"correctly_rounded": build(lambda C, S, x: tanh_bf16(C, x))},
                    "bf16(RN32(tanh(f32(x)))), NaN 0x7FFF", version=3)

#: `SigmoidF32`'s routines, each a word body
SIGMOID_ROUTINES = {"cuda_accurate": _sigmoid_accurate, "tanh_approx": _sigmoid_tanh_approx}
SigmoidF32 = routines("SigmoidF32", ("routine",), _sig(_X, F32),
                      lambda S: body(choose(S, "routine", SIGMOID_ROUTINES)),
                      "0.5f * tanhf(0.5f * x) + 0.5f: CUDA's tanhf by MUFU.EX2 and MUFU.RCP, an odd polynomial below 0.6 "
                      "(cuda_accurate), or FMUL.FTZ, MUFU.TANH, FFMA.FTZ (tanh_approx)", builder=False)

# --- the rest -----------------------------------------------------------------------------------------------------------------

ExpDifferenceF32 = _routine("ExpDifferenceF32", (("x", F32), ("m", F32)), F32,
                            {"triton": build(lambda C, S, x, m: E.exp_sub(C, x, m))},
                            "exp(x - m) as Triton's tl.exp: ex2.approx.f32(RN(RN(x - m) * log2(e)))")
SqrtF32ToBf16 = _plain("SqrtF32ToBf16", (("s", F32),), BF16,
                       lambda C, s: fp.f32_to_bf16(C, f32_sqrt_rn(C, s), W.BF16_NAN_F2FP), "bf16(sqrt.rn(s)), NaN 0x7FFF")
PowHalfF64 = _routine("PowHalfF64", (("x", F64),), Tuple(F64, BIT),
                      {"glibc": build(lambda C, S, x: (lambda r: [r[0], [r[1]]])(pow_half(C, x)))},
                      "(x ** 0.5, ok) as CPython computes it: 1.0 at x = 1, else glibc's pow; ok is x a positive normal")
Exp2Table = _plain("Exp2Table", (("t", U8),), U32,
                   lambda C, t: read(C, t, [const_bits(w, WORD_BITS) for w in E.exp2_table_words()], 8, 2),
                   "the exp2 table's word at t, its 256 words constants in the gates")
