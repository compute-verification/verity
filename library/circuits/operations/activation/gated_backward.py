"""The gradient of the ungated activation ``y = activation(gate)``: ``dgate = gradient * activation'(gate)``.

    GatedActivationBackward_v1{width, activation, routine, contraction}   (gradient, gate: width bf16) -> width bf16

Only silu by ``"cuda_expf"`` has one: torch's `silu_backward_kernel`, ``s = 1 / (1 + expf(-gate))`` and
``bf16(RN(RN(gradient * s) * (1 + gate * RN(1 - s))))``, expf CUDA's `__nv_expf` around MUFU.EX2 and the divides div.rn. Its
pieces are `GatedActivationBackwardReduction_v1` (expf's argument reduction, the ex2 operands and the scale bytes), the
MUFU.EX2 of each, and `GatedActivationBackwardOutput_v1`. ``contraction`` is nvcc's contraction of ``1 + gate * (1 - s)``: "fma" one
FFMA, "mul_add" an FMUL then an FADD. Every NaN is 0x7FFF. `launch` binds the statics; the reference is
`gated_backward_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.math.exp import nv_expf_in, nv_expf_out

__all__ = ["GatedActivationBackward", "GatedActivationBackwardOutput", "GatedActivationBackwardReduction", "CONTRACTIONS", "ROUTINES",
           "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
BYTE = Array(8, BL.BIT)
NAN = fp.F32_NAN_PTX
#: the activations with a gradient and the routines that compute it
ROUTINES = {"silu": ("cuda_expf",)}
CONTRACTIONS = ("fma", "mul_add")


def _width(S) -> int:
    if isinstance(S.width, bool) or not isinstance(S.width, int) or S.width < 1:
        raise ValueError(f"GatedActivationBackward: width is a positive int, not {S.width!r}")
    return S.width


def _contraction(S) -> bool:
    if S.contraction not in CONTRACTIONS:
        raise ValueError(f"GatedActivationBackward: contraction is one of {CONTRACTIONS}, not {S.contraction!r}")
    return S.contraction == "fma"


def _reduction_signature(S):
    n = _width(S)
    return (("gate", Array(n, BF16)),), Tuple(Array(n, F32), Array(n, BYTE))


def _reduction(S):
    def build(C, *x):
        fl = [nv_expf_in(C, fp.f32_neg(fp.bf16_to_f32(v))) for v in x]
        return [f for f, _ in fl] + [s for _, s in fl]
    return build


GatedActivationBackwardReduction = specialized(
    "GatedActivationBackwardReduction", 1, ("width",), _reduction, _reduction_signature,
    doc="expf(-f32(gate))'s argument reduction up to its MUFU.EX2: the ex2 operands, then the scale bytes")


def _output_signature(S):
    n = _width(S)
    _contraction(S)
    row = Array(n, BF16)
    return (("gradient", row), ("gate", row), ("exponent", Array(n, F32)), ("scale", Array(n, BYTE))), row


def _output(C, gradient, gate, e, scale, fma: bool):
    one = fp.f32_const(0x3F800000)
    s = fp.f32_div(C, one, fp.f32_add(C, one, nv_expf_out(C, e, scale), nan_word=NAN), nan_word=NAN)
    x = fp.bf16_to_f32(gate)
    rest = fp.f32_sub(C, one, s, nan_word=NAN)
    t = (fp.f32_fma(C, x, rest, one, nan_word=NAN) if fma
         else fp.f32_add(C, one, fp.f32_mul(C, x, rest, nan_word=NAN), nan_word=NAN))
    y = fp.f32_mul(C, fp.f32_mul(C, fp.bf16_to_f32(gradient), s, nan_word=NAN), t, nan_word=NAN)
    return fp.f32_to_bf16(C, y, 0x7FFF)


GatedActivationBackwardOutput = specialized(
    "GatedActivationBackwardOutput", 1, ("width", "contraction"),
    lambda S: lambda C, *a: [_output(C, a[i], a[S.width + i], a[2 * S.width + i], a[3 * S.width + i], _contraction(S))
                             for i in range(S.width)],
    _output_signature, doc="s = RN(1 / RN(1 + e 2^(scale - 127))), bf16(RN(RN(gradient s) (1 + gate RN(1 - s))))")


def _signature(S):
    if S.activation not in ROUTINES or S.routine not in ROUTINES[S.activation]:
        raise ValueError(f"GatedActivationBackward: no gradient of {S.activation!r} by {S.routine!r} (routines: {ROUTINES})")
    _contraction(S)
    row = Array(_width(S), BF16)
    return (("gradient", row), ("gate", row)), row


def _body(B, S, gradient, gate):
    """`GatedActivationBackwardReduction_v1` of gate, MUFU.EX2 on each operand, then `GatedActivationBackwardOutput_v1`."""
    fl = B.call(bind(GatedActivationBackwardReduction, width=S.width), gate)
    e = B.batch(MU.MufuEx2Ftz, fl[0], axes=(0,))
    return B.call(bind(GatedActivationBackwardOutput, width=S.width, contraction=S.contraction), gradient, gate, e, fl[1])


GatedActivationBackward = CompositeDefinition("GatedActivationBackward", 1, ("width", "activation", "routine", "contraction"),
                                              _signature, _body, doc=_body.__doc__, conformance="exact-model-tested")


def launch(*, width: int, activation: str = "silu", routine: str = "cuda_expf", contraction: str = "fma") -> dict:
    """`GatedActivationBackward_v1`'s statics for ``aten.silu_backward`` over rows of ``width``: torch's kernel, whose
    sm_120 SASS contracts ``1 + gate * (1 - s)`` into one FFMA, so ``contraction`` is "fma" unless the launch's code shows otherwise."""
    S = {"width": width, "activation": activation, "routine": routine, "contraction": contraction}
    _signature(type("S", (), S))
    return S
