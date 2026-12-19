"""A row quantised to a narrow format with its scales, and an e4m3 row dequantised.

    Quantize_v1{width, group_size, format, scaling, routine, scale_format}
        scaling absmax, power_of_two: (x: width bf16) -> (q: width format, scale: width/group_size f32)
                                      routine triton: x is width f32; scale_format ue8m0: scale is UE8M0 bytes
        scaling given:                (x: width bf16, scale: f32) -> q: width format
        format e2m1:                  (x: width bf16, global_scale: f32) -> (q: width e2m1, scale: width/16 UE4M3 bytes)
    Dequantize_v1{width, group_size, format}: (q: width e4m3, scale: width/group_size f32) -> width bf16

Each group of group_size columns has one scale. ``scaling`` is how a group's scale is formed (its absmax over the format's
largest value, that rounded up to a power of two, or given), ``routine`` the code whose arithmetic computes it (`ROUTINES`). The groups of
the ``TRACED`` routines are each one `QuantizeGroup_v1` traced as one circuit (shared decodings and constants once); the others
call the arithmetic's Boolean Definitions directly. `quantize_reference` is the numpy reference; `launch_statics` binds the
statics from a launch.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import rolled as RO
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, Explicit, concat, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["Dequantize", "Quantize", "QuantizeGroup", "ROUTINES", "TRACED", "launch_statics"]

BF16, F32, E4M3, BYTE = Array(16, BL.BIT), Array(32, BL.BIT), Array(8, BL.BIT), Array(8, BL.BIT)
E2M1 = Array(4, BL.BIT)
FORMATS = {"e4m3": E4M3, "int8": BYTE, "e2m1": E2M1}

#: (format, scaling, routine) the operation computes: what each routine is
ROUTINES = {
    ("e4m3", "absmax", "per_token"): "one scale a row: a 256-thread fmaxf fold from +0, fmaxf(absmax / 448, 1 / (448 * 512)), "
                                 "q = e4m3(fmaxf(-448, fminf(x / s, 448)))",
    ("e4m3", "absmax", "per_group"): "an fmaxf fold from 1e-10 over the group, s = absmax / 448, q = e4m3(fminf(fmaxf(x / s, -448), 448))",
    ("e4m3", "power_of_two", "per_group"): "the group's absmax scale rounded up to a power of two, (bits + 0x7FFFFF) & 0xFF800000",
    ("e4m3", "absmax", "flashinfer"): "G = 128 a warp, fast math: four elements a lane, a setp.lt.ftz tree, s = rcp(amax) * 448, "
                                      "q = e4m3(s * x), the stored scale rcp(s)",
    ("e4m3", "power_of_two", "triton"): "f32 x, a halving fmaxf tree, s = ex2(ceil(log2f(max(amax, 1e-4) / 448))), q = e4m3(x / s)",
    ("e4m3", "absmax", "ds_mla"): "f32 x, a group a warp's: each lane's fmaxf chain over its group_size / 32 contiguous |x|, a "
                                  "halving fmaxf tree, s = fmaxf(amax * f32(1/448), FLT_MIN), q = e4m3(div.full(x, s))",
    ("e4m3", "given", "static_cuda"): "q = e4m3(fmaxf(-448, fminf(x * (1 / s), 448)))",
    ("e4m3", "given", "static_div_full"): "q = e4m3(x * (scale_a(1, s) * rcp(s)))",
    ("e2m1", "absmax", "nvfp4"): "G = 16, under a global scale g: the group's UE4M3 scale sf = e4m3(g * (absmax * rcp(6))), "
                                 "q = e2m1(x * rcp(f32(sf) * rcp(g))), 0 where sf is 0",
    ("int8", "absmax", "int8_exact"): "one scale a row: s = max(absmax, 1e-30) / 127, q = s8(clamp(rint(x / s), -127, 127))",
    ("int8", "given", "int8_exact"): "q = s8(clamp(rint(x / s), -127, 127))",
}
#: the routines whose groups are each one traced circuit
#: the routines with one scale a row
ROW_ROUTINES = ("per_token", "int8_exact")
TRACED = {("power_of_two", "per_group"), ("absmax", "flashinfer"), ("power_of_two", "triton"), ("absmax", "ds_mla")}
#: the routines that read f32 x
F32_ROUTINES = ("triton", "ds_mla")

F_ONE, F_NEG_ONE, F_448, F_NEG_448, F_127, F_NEG_127 = 0x3F800000, 0xBF800000, 0x43E00000, 0xC3E00000, 0x42FE0000, 0xC2FE0000
F_6 = 0x40C00000
F_1EM10, F_1EM4, F_1EM30 = 0x2EDBE6FF, 0x38D1B717, 0x0DA24260
F_INV448, F_FLT_MIN = 0x3B124925, 0x00800000
#: 1 / (448 * 512), the per_token routine's least scale
F_MIN_SCALE = 0x36924925
#: the ue8m0 rounding: adding the mantissa mask carries into the exponent unless the mantissa is zero, the mask keeps the exponent
UE8M0_ROUND, UE8M0_KEEP = 0x007FFFFF, 0xFF800000
#: `__nv_log2f`'s reduction (offset, mask), its polynomial, log2(e) and 2^-23
LOG2F_OFFSET, LOG2F_MASK = 0xC0CAFB0D, 0xFF800000
LOG2F_POLY = (0x3DC6B27F, 0xBE2C7F30, 0x3E2FCF2A, 0xBE374E43, 0x3E520BF4, 0xBE763C8B, 0x3E93BF99, 0xBEB8AA49, 0x3EF6384A, 0xBF38AA3B)
F_LOG2E, F_2M23 = 0x3FB8AA3B, 0x34000000
#: the per_token routine's launch: 256 threads, 8-element vectors, 32-thread warps
THREADS, VECTOR, WARP = 256, 8, 32
FLASHINFER_G, FLASHINFER_LANES = 128, 32
NVFP4_G = 16


@lru_cache(maxsize=None)
def leaves() -> dict:
    """Each step's Boolean Definition by name: core's, and the int8 casts, the integer steps and the UE8M0 byte other families
    register."""
    from op_circuits.registry.boolean_deepgemm import F32LtFtzV2
    from op_circuits.registry.boolean_dsa import F32CeilFtzV2, I32SubV2, I32ToF32V2, U32AndV2
    from op_circuits.registry.boolean_gate_ops import Ue8m0CeilByteV2
    from op_circuits.registry.boolean_int8 import F32Rint, F32ToS8Rzi

    return dict(cvt=SC.Bf16ToF32, fabs=SC.F32Fabs, fmaxf=SC.F32Fmaxf, fminf=SC.F32Fminf, div=SC.F32Div, add=SC.F32Add,
                mul=SC.F32Mul, mul_rn=EW.F32Mul, e4m3=SC.F32ToE4m3Sat, isel=SC.SelectI32, bf16_gt=SC.Bf16GtStrict, iadd=EW.I32Add, mul4=EW.F32MulV4,
                mul_ftz=BA.F32MulFtz, fma_ftz=BA.F32FmaFtz, rcp_ftz=BM.MufuRcpFtz, ex2=BM.MufuEx2Ftz, rcp=BM.DivFullRcp,
                scale_a=BM.DivFullScaleA, f2bf16=BG.F2fpBf16, e4m3_f32=SC.E4m3ToF32, e2m1=SC.F32ToE2m1Sat, feq=SC.F32Eq, fsel=SC.SelectF32, rint=F32Rint, s8=F32ToS8Rzi,
                iand=U32AndV2, isub=I32SubV2, i2f=I32ToF32V2, ceil=F32CeilFtzV2, lt_ftz=F32LtFtzV2, byte=Ue8m0CeilByteV2)


class Ops:
    """One body's steps: ``o.<leaf>(*colls)`` a Call of the leaf's Boolean Definition, ``o.word(bits)`` a constant word."""

    def __init__(self, B):
        self.B, self._bits = B, {}

    def word(self, value: int, width: int = 32) -> Coll:
        for b in [(value >> i) & 1 for i in range(width)]:
            if b not in self._bits:
                self._bits[b] = self.B.call(BL.constant(b)).refs[0]
        return Coll(Array(width, BL.BIT), Explicit(tuple(self._bits[(value >> i) & 1] for i in range(width))))

    def __getattr__(self, name: str):
        d = leaves()[name]
        return lambda *a: self.B.call(d, *a)


def _halving(vals: list, op):
    """``op`` over a power-of-two count of values as a lane-0 butterfly: slot t becomes op(v[t], v[t + h]), h = n/2, ..., 1."""
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [op(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


def _row(words: list, t) -> Coll:
    return Coll(Array(len(words), t), concat([w.refs for w in words]))


# --- the scales ---------------------------------------------------------------------------------------------------------------

def _token_absmax(o, x: list):
    """Each of 256 threads folds fmaxf from +0 over its 8-element vectors t, t + 256, ...; a shuffle tree a warp; the 8 warp
    maxima folded in order."""
    partials = []
    for t in range(THREADS):
        p = o.word(0)
        for v in range(t, len(x) // VECTOR, THREADS):
            for e in range(VECTOR * v, VECTOR * v + VECTOR):
                p = o.fmaxf(p, o.fabs(o.cvt(x[e])))
        partials.append(p)
    warps = []
    for w in range(THREADS // WARP):
        vals = partials[w * WARP:(w + 1) * WARP]
        while len(vals) > 1:
            vals = [o.fmaxf(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
        warps.append(vals[0])
    m = warps[0]
    for w in warps[1:]:
        m = o.fmaxf(m, w)
    return m


def _fold(o, x: list, start: int):
    m = o.word(start)
    for e in range(len(x)):
        m = o.fmaxf(m, o.fabs(o.cvt(x[e])))
    return m


def _ue8m0(o, y):
    m = o.fmaxf(o.fabs(y), o.word(F_1EM10))
    return o.iand(o.iadd(m, o.word(UE8M0_ROUND)), o.word(UE8M0_KEEP))


def _log2_ceil_scale(o, amax):
    """ex2.approx.ftz(cvt.rpi.ftz(__nv_log2f(max(amax, 1e-4) / 448))): log2f its inlined polynomial."""
    s = o.div(o.fmaxf(amax, o.word(F_1EM4)), o.word(F_448))
    e = o.iand(o.iadd(s, o.word(LOG2F_OFFSET)), o.word(LOG2F_MASK))
    t = o.add(o.isub(s, e), o.word(F_NEG_ONE))
    ef = o.fma_ftz(o.i2f(e), o.word(F_2M23), o.word(0))
    p = o.fma_ftz(o.word(LOG2F_POLY[0]), t, o.word(LOG2F_POLY[1]))
    for c in LOG2F_POLY[2:]:
        p = o.fma_ftz(p, t, o.word(c))
    y = o.add(ef, o.fma_ftz(t, o.word(F_LOG2E), o.mul(t, o.mul(t, p))))
    return o.ex2(o.ceil(y))


# --- the routines ---------------------------------------------------------------------------------------------------------------

def _e4m3_clamped(o, v):
    return o.e4m3(o.fminf(o.fmaxf(v, o.word(F_NEG_448)), o.word(F_448)))


def _int8(o, xe, s):
    r = o.rint(o.div(o.cvt(xe), s))
    return o.s8(o.fminf(o.fmaxf(r, o.word(F_NEG_127)), o.word(F_127)))


def group_words(o, x: list, scaling: str, routine: str):
    """(q, s) of one group ``x`` of a grouped routine: its words and its scale."""
    G = len(x)
    if routine == "per_group":
        s = o.div(_fold(o, x, F_1EM10), o.word(F_448))
        if scaling == "power_of_two":
            s = _ue8m0(o, s)
        return [_e4m3_clamped(o, o.div(o.cvt(x[e]), s)) for e in range(G)], s
    if routine == "flashinfer":
        xf = [o.cvt(x[i]) for i in range(G)]
        zero = o.word(0)
        lanes = []
        for lane in range(FLASHINFER_LANES):
            v = zero
            for i in (2 * lane, 2 * lane + 1, 64 + 2 * lane, 65 + 2 * lane):
                v = o.fmaxf(v, o.fabs(xf[i]))
            lanes.append(v)
        amax = _halving(lanes, lambda a, b: o.isel(o.lt_ftz(a, b), b, a))
        nonzero = o.bf16_gt(o.f2bf16(amax), o.word(0, 16))
        s = o.isel(nonzero, o.mul_ftz(o.rcp_ftz(amax), o.word(F_448)), o.word(F_ONE))
        return [o.e4m3(o.mul_ftz(s, xf[i])) for i in range(G)], o.rcp_ftz(s)
    if routine == "triton":
        s = _log2_ceil_scale(o, _halving([o.fabs(x[i]) for i in range(G)], o.fmaxf))
        return [o.e4m3(o.div(x[i], s)) for i in range(G)], s
    if routine == "ds_mla":
        E = G // WARP
        lanes = []
        for t in range(WARP):
            a = o.fabs(x[E * t])
            for v in x[E * t + 1:E * t + E]:
                a = o.fmaxf(a, o.fabs(v))
            lanes.append(a)
        s = o.fmaxf(o.mul_rn(_halving(lanes, o.fmaxf), o.word(F_INV448)), o.word(F_FLT_MIN))
        r = o.rcp(s)
        return [o.e4m3(o.mul_rn(o.scale_a(v, s), r)) for v in x], s
    raise ValueError(f"Quantize: no group routine {routine!r}")


def nvfp4_words(o, x: list, g):
    """(q, sf) of one 16-element group under the global scale ``g``."""
    m = o.fabs(o.cvt(x[0]))
    for xe in x[1:]:
        m = o.fmaxf(m, o.fabs(o.cvt(xe)))
    sf = o.e4m3(o.mul(g, o.mul(m, o.rcp_ftz(o.word(F_6)))))
    sfv = o.e4m3_f32(sf)
    inv = o.rcp_ftz(o.mul(sfv, o.rcp_ftz(g)))
    s = o.fsel(o.feq(sfv, o.word(0)), o.word(0), inv)
    return [o.e2m1(o.mul(o.cvt(xe), s)) for xe in x], sf


def static_words(o, x: list, scale, fmt: str, routine: str) -> list:
    """q of the row ``x`` under the given scale; the e4m3 routines take each step across the row before the next."""
    if fmt == "int8":
        return [_int8(o, xe, scale) for xe in x]
    if routine == "static_cuda":
        r = o.div(o.word(F_ONE), scale)
        y = [o.mul4(f, r) for f in [o.cvt(xe) for xe in x]]
        lo = o.word(F_NEG_448)
        y = [o.fminf(v, o.word(F_448)) for v in y]
        return [o.e4m3(v) for v in [o.fmaxf(lo, v) for v in y]]
    r = o.mul(o.scale_a(o.word(F_ONE), scale), o.rcp(scale))
    return [o.e4m3(v) for v in [o.mul4(f, r) for f in [o.cvt(xe) for xe in x]]]


def token_words(o, x: list, fmt: str):
    """(q, s) of the row ``x`` under its one scale."""
    if fmt == "int8":
        s = o.div(o.fmaxf(_fold(o, x, 0), o.word(F_1EM30)), o.word(F_127))
        return [_int8(o, xe, s) for xe in x], s
    s = o.fmaxf(o.div(_token_absmax(o, x), o.word(F_448)), o.word(F_MIN_SCALE))
    return [o.e4m3(o.fmaxf(o.word(F_NEG_448), o.fminf(o.div(o.cvt(xe), s), o.word(F_448)))) for xe in x], s


def dequantize_words(o, q: list, scale: list) -> list:
    G = len(q) // len(scale)
    return [o.f2bf16(o.mul4(o.e4m3_f32(qe), scale[e // G])) for e, qe in enumerate(q)]


def _check(S) -> None:
    if (S.format, S.scaling, S.routine) not in ROUTINES:
        raise ValueError(f"Quantize: no routine {(S.format, S.scaling, S.routine)!r} (routines: {sorted(ROUTINES)})")
    if not (S.group_size > 0 and S.width > 0 and S.width % S.group_size == 0):
        raise ValueError(f"Quantize: the group size divides the row (width={S.width}, group_size={S.group_size})")
    if S.scale_format not in ("f32", "ue8m0") or (S.scale_format == "ue8m0" and S.scaling != "power_of_two"):
        raise ValueError(f"Quantize: a scale is stored as f32, or as its UE8M0 byte when it is a power of two "
                         f"(scale_format={S.scale_format!r})")
    if S.routine in ROW_ROUTINES and S.group_size != S.width:
        raise ValueError(f"Quantize: {S.routine} has one scale a row (group_size={S.group_size}, width={S.width})")
    if S.routine == "per_token" and not (S.width % VECTOR == 0 and S.width >= THREADS):
        raise ValueError(f"Quantize: per_token reads whole vectors of {VECTOR} over {THREADS} threads (width={S.width})")
    if S.routine == "flashinfer" and S.group_size != FLASHINFER_G:
        raise ValueError(f"Quantize: FlashInfer's routine quantises groups of {FLASHINFER_G} (group_size={S.group_size})")
    if (S.format, S.routine) == ("e2m1", "nvfp4") and S.group_size != NVFP4_G:
        raise ValueError(f"Quantize: the nvfp4 routine quantises groups of {NVFP4_G} (group_size={S.group_size})")
    if S.routine == "triton" and S.group_size & (S.group_size - 1):
        raise ValueError(f"Quantize: the triton routine's max tree takes a power-of-two group (group_size={S.group_size})")
    if S.routine == "ds_mla" and not (S.group_size >= WARP and S.group_size & (S.group_size - 1) == 0):
        raise ValueError(f"Quantize: a ds_mla group is a whole warp's values, a power of two from {WARP} (group_size={S.group_size})")


def _group_signature(S):
    if (S.scaling, S.routine) not in TRACED:
        raise ValueError(f"QuantizeGroup: no traced routine {(S.scaling, S.routine)!r} (routines: {sorted(TRACED)})")
    return (("x", Array(S.group_size, F32 if S.routine in F32_ROUTINES else BF16)),), Tuple(Array(S.group_size, E4M3), F32)


def _group_body(B, S, x):
    q, s = group_words(Ops(B), [x[e] for e in range(S.group_size)], S.scaling, S.routine)
    return tuple_of(_row(q, E4M3), s)


def _replayed(inner: CompositeDefinition, statics, signature):
    from op_circuits.registry.boolean_dsa import replayed

    return replayed(inner, statics, signature)


_GROUP_STATICS = ("group_size", "scaling", "routine")
_group_inner = CompositeDefinition("QuantizeGroup", 1, _GROUP_STATICS, _group_signature, _group_body, register=False)
QuantizeGroup = RO.rolled("QuantizeGroup", 1, _GROUP_STATICS, lambda S: _replayed(_group_inner, _GROUP_STATICS, _group_signature)(S),
                          _group_signature, doc="One group of a traced routine as one circuit: (its e4m3 words, its scale).")


# --- the operation --------------------------------------------------------------------------------------------------------------

def _signature(S):
    _check(S)
    q = Array(S.width, FORMATS[S.format])
    x = ("x", Array(S.width, F32 if S.routine in F32_ROUTINES else BF16))
    if S.scaling == "given":
        return (x, ("scale", F32)), q
    if S.format == "e2m1":
        return (x, ("global_scale", F32)), Tuple(q, Array(S.width // S.group_size, BYTE))
    return (x,), Tuple(q, Array(S.width // S.group_size, BYTE if S.scale_format == "ue8m0" else F32))


def _body(B, S, x, scale=None):
    """q[e] is x[e] under its group's scale; group g is columns g group_size .. (g + 1) group_size."""
    o, K, G, t = Ops(B), S.width, S.group_size, FORMATS[S.format]
    xs = [x[e] for e in range(K)]
    if S.scaling == "given":
        return _row(static_words(o, xs, scale, S.format, S.routine), t)
    if S.format == "e2m1":
        parts = [nvfp4_words(o, xs[g * G:(g + 1) * G], scale) for g in range(K // G)]
        return tuple_of(_row([w for q, _ in parts for w in q], t), _row([sf for _, sf in parts], BYTE))
    if (S.scaling, S.routine) in TRACED:
        group = bind(QuantizeGroup, group_size=G, scaling=S.scaling, routine=S.routine)
        parts = [B.call(group, x[g * G:(g + 1) * G]) for g in range(K // G)]
        q, s = Coll(Array(K, t), concat([p[0].refs for p in parts])), _row([p[1] for p in parts], F32)
        return tuple_of(q, B.batch(leaves()["byte"], s, axes=(0,)) if S.scale_format == "ue8m0" else s)
    if S.routine in ROW_ROUTINES:
        q, s = token_words(o, xs, S.format)
        return tuple_of(_row(q, t), _row([s], F32))
    qs, ss = [], []
    for g in range(K // G):
        q, s = group_words(o, xs[g * G:(g + 1) * G], S.scaling, S.routine)
        qs += q
        ss.append(s)
    return tuple_of(_row(qs, t), _row(ss, F32))


Quantize = CompositeDefinition("Quantize", 1, ("width", "group_size", "format", "scaling", "routine", "scale_format"), _signature, _body,
                               doc=_body.__doc__, conformance="exact-model-tested")


def _dequantize_signature(S):
    if S.format != "e4m3" or not (S.group_size > 0 and S.width > 0 and S.width % S.group_size == 0):
        raise ValueError(f"Dequantize: an e4m3 row whose group size divides it (format={S.format!r}, width={S.width}, group_size={S.group_size})")
    return (("q", Array(S.width, E4M3)), ("scale", Array(S.width // S.group_size, F32))), Array(S.width, BF16)


def _dequantize(B, S, q, scale):
    """x[e] = bf16(f32(q[e]) * scale[e / group_size]), the product rounded once, the bf16 store F2FP's."""
    f = B.batch(SC.E4m3ToF32, q, axes=(0,))
    y = [B.batch(EW.F32MulV4, f[S.group_size * g:S.group_size * (g + 1)], scale[g], axes=(0, None)) for g in range(S.width // S.group_size)]
    return B.batch(BG.F2fpBf16, Coll(Array(S.width, F32), concat([p.refs for p in y])), axes=(0,))


Dequantize = CompositeDefinition("Dequantize", 1, ("width", "group_size", "format"), _dequantize_signature, _dequantize, doc=_dequantize.__doc__,
                                 conformance="exact-model-tested")


# --- the launch rule ------------------------------------------------------------------------------------------------------------

def launch_statics(op: str, width: int, constants: Mapping[str, object] | None = None) -> dict:
    """The statics of the Quantize or Dequantize a launch of ``op`` computes on rows of ``width`` values, ``constants`` its scalar
    arguments. FlashInfer's block-scaled GEMM quantises its input itself (`fp8_blockscale_gemm`)."""
    c = dict(constants or {})
    group = int(c.get("group_size", 128))

    def q(group_size, scaling, routine, fmt="e4m3", scale_format="f32"):
        return dict(width=width, group_size=group_size, format=fmt, scaling=scaling, routine=routine, scale_format=scale_format)
    if op == "_C.per_token_group_fp8_quant":
        return q(group, "power_of_two" if c.get("scale_ue8m0") else "absmax", "per_group")
    if op == "_C.per_token_group_fp8_quant_packed":
        return q(group, "power_of_two", "per_group", scale_format="ue8m0")
    if op == "fp8_blockscale_gemm":
        return q(FLASHINFER_G, "absmax", "flashinfer")
    if op == "_C.dynamic_per_token_scaled_fp8_quant":
        return q(width, "absmax", "per_token")
    if op == "_C.static_scaled_fp8_quant":
        return q(width, "given", "static_cuda")
    if op == "_C.scaled_fp4_quant":
        return q(NVFP4_G, "absmax", "nvfp4", fmt="e2m1")
    if op == "_C_cache_ops.gather_and_maybe_dequant_cache":
        return dict(width=width, group_size=width, format="e4m3")
    raise ValueError(f"launch_statics: {op!r} launches no quantisation this file knows")
