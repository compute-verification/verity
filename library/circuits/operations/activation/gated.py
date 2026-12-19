"""The gated activation ``y = activation(gate) * up`` (ungated: ``y = activation(gate)``), optionally quantised to FP8 by groups.

    GatedActivation_v1{width, activation, routine, gated, quantization}
        quantization None:                 (gate, up: width bf16) -> width bf16      (gated False: (gate) -> width bf16)
        quantization ("e4m3", G, routine): (gate, up: width bf16) -> (q: width e4m3, scale: width/G f32)
        routine "trtllm":                  (gate, up: width e4m3, gate_scale, up_scale: width/G f32) -> (q, scale)

``activation`` is silu, gelu_tanh or gelu_erf; ``routine`` the code that computes it (`ROUTINES`); ``quantization`` the fused
group quantisation: its format, group size and routine. Each element is one `GatedActivationElement_v1`, traced from its
builder; under quantization each group is one `GatedActivationGroup_v1` over `GatedActivationElementF32_v1` (e4m3 inputs:
`GatedActivationGroupE4m3_v1` over `GatedActivationElementE4m3_v1`). The reference is `gated_reference`; each band table
below is that reference's own words on the band."""
from __future__ import annotations

from types import SimpleNamespace
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext
from functools import lru_cache

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import (
    NOT,
    ONE,
    OR,
    ZERO,
    add,
    and_reduce,
    compress_columns,
    const_bits,
    lzc,
    multiply,
    mux,
    or_reduce,
    shl_window,
    sub,
)
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import attention as AT
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.ops.fp32 import F32_NAN, GELU_BETA_BITS, GELU_HALF_BITS, GELU_KAPPA_BITS, GELU_ONE_BITS
from verity.circuits.refs import Coll, Explicit, concat, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.activation import gated_reference as R

__all__ = ["ROUTINES", "GatedActivation", "GatedActivationElement", "GatedActivationElementE4m3", "GatedActivationElementF32",
           "GatedActivationGroup", "GatedActivationGroupE4m3"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
E4M3 = Array(8, BL.BIT)

#: the routines that compute each activation
ROUTINES = {
    "silu": ("correctly_rounded", "cuda_expf", "triton", "trtllm"),
    "gelu_tanh": ("cuda",),
    "gelu_erf": ("cuda",),
}
#: the fused quantisations: (format, group size, routine)
QUANTS = {"triton": ("silu", "triton"), "trtllm": ("silu", "trtllm")}
#: the routines whose gate and up are e4m3 words, each with an f32 scale per group of columns
FP8_IN = ("trtllm",)


# --- the band: a constant table over g's fields ----------------------------------------------------------------------------

def _blocks(ks) -> dict[int, int]:
    out: dict[int, int] = {}
    for k in ks:
        out[k >> 2] = out.get(k >> 2, 0) | 1 << (k & 3)
    return out


def band(C, g, table, rows):
    """The 15 magnitude bits ``table[m | (e mod 16) << 7 | sign << 11]`` gives the bf16 word g on the band ``rows``, zero off
    it; each row (sign, e0) is the exponent pair (e0, e0 + 1)."""
    m, e, s = g[:7], g[7:15], g[15]
    lo = fp.decode(C, list(m) + [e[0]])
    hi = fp.decode(C, list(e[1:4]) + [s])
    nibble = {n: and_reduce(C, [e[7 - i] if n >> 3 - i & 1 else NOT(e[7 - i]) for i in range(4)])
              for n in sorted({e0 >> 4 for _, e0 in rows})}
    parts: dict = {}

    def part_(b: int, mask: int):
        if (b, mask) not in parts:
            top = mask.bit_length() - 1
            rest = mask ^ 1 << top
            parts[(b, mask)] = part_(b, rest) ^ lo[4 * b + top] if rest else lo[4 * b + top]
        return parts[(b, mask)]

    out = [ZERO] * 15
    for sign, e0 in rows:
        h = (e0 & 0xF) >> 1 | sign << 3
        row = C.AND(hi[h], nibble[e0 >> 4])
        for j in range(15):
            ones = [k for k in range(256) if table[h << 8 | k] >> j & 1]
            if len(ones) == 256:
                out[j] = out[j] ^ row
            elif ones:
                blocks, zeros = _blocks(ones), _blocks(sorted(set(range(256)) - set(ones)))
                pick, flip = (blocks, False) if len(blocks) <= len(zeros) else (zeros, True)
                col = None
                for b in sorted(pick):
                    col = part_(b, pick[b]) if col is None else col ^ part_(b, pick[b])
                out[j] = out[j] ^ C.AND(row, NOT(col) if flip else col)
    return out


@lru_cache(maxsize=None)
def band_table(act: str, math: str, lo: int, hi: tuple[int, int]) -> tuple[int, ...]:
    """The reference's activation words ``& 0x7FFF`` on exponents lo..hi[sign], at ``m | (e mod 16) << 7 | sign << 11``."""
    words = R.activation_words(act, math)
    out = [0] * (1 << 12)
    for sign in (0, 1):
        for e in range(lo, hi[sign] + 1):
            for m in range(128):
                out[m | (e & 0xF) << 7 | sign << 11] = int(words[sign << 15 | e << 7 | m]) & 0x7FFF
    return tuple(out)


def _on_band(C, g, act, math, lo, hi):
    return band(C, g, band_table(act, math, lo, hi), [(sign, e0) for sign in (0, 1) for e0 in range(lo, hi[sign] + 1, 2)])


def _set(bits, word: int, flag):
    return [x ^ flag if word >> j & 1 else x for j, x in enumerate(bits)]


# --- silu ---------------------------------------------------------------------------------------------------------------------

SILU_BAND = (118, (129, 133))


def silu_correctly_rounded(C, g):
    """``bf16_rn(RN32(g / (1 + e^-g)))``: NaN 0x7FC0, -inf and -0 to +-0 by the limit."""
    m, e, s = list(g[:7]), list(g[7:15]), g[15]
    e_nz, m_nz = or_reduce(C, e), or_reduce(C, m)
    nan = C.AND(and_reduce(C, e), m_nz)
    keep, low, high, half_low, half_high = _silu_off_band(C, m, e, s, nan)
    mag = [x ^ C.AND(low, y) ^ C.AND(high, z) ^ C.AND(keep, w)
           for x, y, z, w in zip(_on_band(C, g, "silu", "correctly_rounded", *SILU_BAND), half_low + [ZERO] * 7, half_high, g[:15])]
    mag = _set(mag, R.NAN_TORCH, nan)
    return mag + [C.AND(s, NOT(nan ^ NOT(OR(C, e_nz, m_nz))))]


def silu_cuda_expf(C, g):
    """``bf16_rn(f / (1.0f + expf(-f)))``: NaN and -inf 0x7FFF, -0 kept, gates whose expf(-g) overflows -0."""
    m, e, s = list(g[:7]), list(g[7:15]), g[15]
    nan = C.AND(and_reduce(C, e), OR(C, or_reduce(C, m), s))
    keep, low, high, half_low, half_high = _silu_off_band(C, m, e, s, nan)
    mag = [x ^ C.AND(low, y) ^ C.AND(high, z) ^ C.AND(keep, w)
           for x, y, z, w in zip(_on_band(C, g, "silu", "cuda_expf", *SILU_BAND), half_low + [ZERO] * 7, half_high, g[:15])]
    mag = _set(mag, R.NAN_F2FP, nan)
    return mag + [C.AND(s, NOT(nan))]


def _silu_off_band(C, m, e, s, nan):
    """Off the band: g / 2 below it (the exponent less one, or for e <= 1 the significand halved, ties to even), g above it
    for g >= 0."""
    lo, hi = SILU_BAND
    _, below = sub(C, e, const_bits(lo, 8), 8)
    _, under = sub(C, e, const_bits(hi[0] + 1, 8), 8)
    keep = C.AND(C.AND(NOT(s), NOT(under)), NOT(nan))
    e01 = NOT(or_reduce(C, e[1:]))
    low = C.AND(below, e01)
    high = below ^ low
    half_low = add(C, m[1:] + [e[0]], [C.AND(m[0], m[1])], width=8)
    half_high = m + sub(C, e, [ONE], 8)[0]
    return keep, low, high, half_low, half_high


# --- gelu, erf: the measured words ---------------------------------------------------------------------------------------------

GELU_ERF_BANDS = ((0, (1, 1)), (118, (129, 129)))


def gelu_erf(C, x):
    """``bf16((f * 0.5f) * (1.0f + erff(f * M_SQRT1_2)))`` as measured: x / 2 for 2 <= e <= 117, x above the bands for
    x > 0, -0 there for x < 0, the measured words on the bands, NaN and -inf 0x7FFF."""
    m, e, s = list(x[:7]), list(x[7:15]), x[15]
    e255, mnz = and_reduce(C, e), or_reduce(C, m)
    _, lt2 = sub(C, e, const_bits(2, 8), 8)
    _, lt118 = sub(C, e, const_bits(GELU_ERF_BANDS[1][0], 8), 8)
    _, lt130 = sub(C, e, const_bits(GELU_ERF_BANDS[1][1][0] + 1, 8), 8)
    half = C.AND(NOT(lt2), lt118)
    ident = C.AND(C.AND(NOT(s), NOT(lt130)), NOT(C.AND(e255, mnz)))
    nan = C.AND(e255, NOT(C.AND(NOT(s), NOT(mnz))))
    e1, _ = sub(C, e, const_bits(1, 8), 8)
    mag = [C.AND(half, b) ^ C.AND(ident, a) for a, b in zip(x[:15], m + e1)]
    for lo, hi in GELU_ERF_BANDS:
        mag = [a ^ b for a, b in zip(mag, _on_band(C, x, "gelu_erf", "cuda", lo, hi))]
    return _set(mag, R.NAN_F2FP, nan) + [C.AND(s, NOT(nan))]


# --- gelu, tanh: RN32(tanh) by fixed-point exp and division ------------------------------------------------------------------

#: (F, N) of the tanh core: fraction bits and the ln(1 + 2^-i) steps
GELU_TANH_FN = (34, 17)
#: |x|'s exponent field is EXP_LO..EXP_LO + 15 on [TANH_LO, TANH_HI); Y = 2|x| 2^34 = (1.m) << (e - EXP_LO)
EXP_LO = 115
QBITS = 36
#: the f32 magnitudes where tanh is neither x nor 1
TANH_LO, TANH_HI = 0x39B89BA3, 0x41102CB4


@lru_cache(maxsize=None)
def _constants(F: int, N: int) -> tuple[int, tuple[int, ...]]:
    with localcontext() as ctx:
        ctx.prec = 120
        s = Decimal(2) ** F
        ln2 = int((Decimal(2).ln() * s).to_integral_value(ROUND_FLOOR))
        cs = tuple(int(((1 + Decimal(2) ** -i).ln() * s).to_integral_value(ROUND_HALF_EVEN)) for i in range(1, N + 1))
    return ln2, cs


def _y(a: int) -> int:
    return ((a & 0x7FFFFF) | 0x800000) << ((a >> 23) - EXP_LO)


@lru_cache(maxsize=None)
def _bounds(F: int, N: int) -> tuple[int, int, tuple[int | None, ...], int]:
    """(the largest k, the largest R, per step the largest R before it (None: the step is dropped), the largest E) over
    [TANH_LO, TANH_HI), exactly, so no bit is dropped that a word of the region sets."""
    ln2, cs = _constants(F, N)
    y0, y1 = _y(TANH_LO), _y(TANH_HI - 1)
    kmax, rmax = 0, 0
    for yt in range(y0 >> 28, (y1 >> 28) + 1):
        lo, hi, k = max(yt << 28, y0), min(((yt + 1) << 28) - 1, y1), (yt * 369) >> 14
        if (lo << (F - 34)) < k * ln2:
            raise ValueError(f"R < 0 at Y = {lo:#x}")
        kmax, rmax = max(kmax, k), max(rmax, (hi << (F - 34)) - k * ln2)
    steps, b, e = [], rmax, 1 << F
    for i, c in enumerate(cs, 1):
        if b < c:
            steps.append(None)
            continue
        steps.append(b)
        b, e = max(b - c, c - 1), e + (e >> i)
    return kmax, rmax, tuple(steps), e + ((e * b) >> F)


def _times_const(C, x, c: int):
    cols = [[] for _ in range(len(x) + c.bit_length())]
    for s in range(c.bit_length()):
        if c >> s & 1:
            for j, b in enumerate(x):
                cols[j + s].append(b)
    return compress_columns(C, cols)


def _onehot(C, k, n: int):
    lit = [(NOT(b), b) for b in k]
    lo = [C.AND(lit[0][v & 1], lit[1][v >> 1]) for v in range(4)]
    hi = [C.AND(C.AND(lit[2][v & 1], lit[3][v >> 1 & 1]), lit[4][v >> 2]) for v in range(8)]
    return [C.AND(lo[v & 3], hi[v >> 2]) for v in range(n)]


def _tanh_core(C, a, F: int, N: int):
    """The 31 bits of RN32(tanh|x|) for the f32 magnitude ``a`` in [TANH_LO, TANH_HI): e^2|x| as 2^k prod(1 + 2^-i) (1 + R),
    then (E - 1) / (E + 1) by restoring division."""
    ln2, cs = _constants(F, N)
    kmax, rmax, steps, emax = _bounds(F, N)
    m, e = list(a[:23]) + [ONE], list(a[23:31])
    y = shl_window(C, m, add(C, e[:4], const_bits(-EXP_LO % 16, 4), width=4), 0, 39)
    k = _times_const(C, y[28:39], 369)[14:19]
    r, _ = sub(C, [ZERO] * (F - 34) + y, _times_const(C, k, ln2), F + 5)
    r = r[:rmax.bit_length()]
    ev, ew = 1 << F, F + 1
    big = list(const_bits(ev, ew))
    for i, (b, c) in enumerate(zip(steps, cs), 1):
        if b is None:
            continue
        w = b.bit_length()
        d, borrow = sub(C, r, const_bits(c, w), w)
        take = NOT(borrow)
        r = mux(C, take, d, r)[:max(b - c, c - 1).bit_length()]
        ev = ev + (ev >> i)
        ew = ev.bit_length()
        big = add(C, big, [C.AND(take, x) for x in big[i:]], width=ew)
    big = add(C, big, multiply(C, big, r)[F:], width=emax.bit_length())
    oh = [ZERO] * (F + 1)
    for v, bit in enumerate(_onehot(C, k, kmax + 1)):
        oh[F - v] = bit
    wd = (emax + (1 << F)).bit_length()
    num, _ = sub(C, big, oh, wd)
    den = add(C, big, oh, width=wd)
    w = wd + 2
    rem, s, q = num + [ZERO] * 2, ZERO, []
    for _ in range(QBITS):
        rem = add(C, [ZERO] + rem[:w - 1], [x ^ NOT(s) for x in den + [ZERO] * 2], cin=NOT(s), width=w)
        s = rem[w - 1]
        q.append(NOT(s))
    q = q[::-1]
    _, lz = lzc(C, q[QBITS - 16:])
    sh = shl_window(C, q, lz, QBITS - 25, QBITS)
    expo, _ = sub(C, const_bits(126, 8), lz, 8)
    return add(C, sh[1:24] + expo, [], cin=sh[0], width=31)


def _tanh_f32(C, x):
    """RN32(tanh(x)) on an f32 word: x below TANH_LO, +-1 from TANH_HI, NaN 0x7FC00000."""
    a, s = list(x[:31]), x[31]
    nan = NOT(sub(C, a, const_bits(0x7F800001, 31), 31)[1])
    sat = NOT(sub(C, a, const_bits(TANH_HI, 31), 31)[1])
    small = sub(C, a, const_bits(TANH_LO, 31), 31)[1]
    mag = mux(C, small, a, _tanh_core(C, a, *GELU_TANH_FN))
    mag = mux(C, sat, const_bits(0x3F800000, 31), mag)
    mag = mux(C, nan, const_bits(F32_NAN, 31), mag)
    return mag + [C.AND(s, NOT(nan))]


def gelu_tanh(C, g):
    """``(T)(0.5f * f * (1.0f + tanhf(beta * fmaf(kappa, f^3, f))))``, f = (float)g."""
    f = fp.bf16_to_f32(g)
    x3 = fp.f32_mul(C, fp.f32_mul(C, f, f), f)
    inner = fp.f32_mul(C, const_bits(GELU_BETA_BITS, 32), fp.f32_fma(C, const_bits(GELU_KAPPA_BITS, 32), x3, f))
    t = _tanh_f32(C, inner)
    act = fp.f32_mul(C, fp.f32_mul(C, const_bits(GELU_HALF_BITS, 32), f), fp.f32_add(C, const_bits(GELU_ONE_BITS, 32), t))
    return fp.f32_to_bf16(C, act, R.NAN_F2FP)


# --- one element ---------------------------------------------------------------------------------------------------------------

#: (activation, routine) -> (the activation's builder, whether the up word passes `+ 0.0f`, the product's NaN word)
_ELEMENT = {
    ("silu", "correctly_rounded"): (silu_correctly_rounded, False, R.NAN_TORCH),
    ("silu", "cuda_expf"): (silu_cuda_expf, True, R.NAN_F2FP),
    ("gelu_tanh", "cuda"): (gelu_tanh, True, R.NAN_F2FP),
    ("gelu_erf", "cuda"): (gelu_erf, True, R.NAN_F2FP),
}


def _step_signature(S):
    if (S.activation, S.routine) not in _ELEMENT:
        raise ValueError(f"GatedActivationElement: no element routine {S.routine!r} of {S.activation!r} (routines: {sorted(_ELEMENT)})")
    return ((("gate", BF16), ("up", BF16)) if S.gated else (("gate", BF16),)), BF16


def _step(C, S, g, u=None):
    act, plus_zero, nan = _ELEMENT[(S.activation, S.routine)]
    a = act(C, g)
    if not S.gated:
        return a
    if plus_zero:
        u = list(u[:15]) + [C.AND(u[15], or_reduce(C, u[:15]))]
    return fp.f32_to_bf16(C, fp.f32_mul(C, fp.bf16_to_f32(a), fp.bf16_to_f32(u)), nan)


GatedActivationElement = part("GatedActivationElement", ("activation", "routine", "gated"), _step_signature, _step,
                    "One element: bf16_rn(f32(act(g)) * f32(u)), or act(g) without up.")


# --- the fused FP8 block quantisation ------------------------------------------------------------------------------------------

F_ONE = 0x3F800000
F_448, F_NEG_448 = 0x43E00000, 0xC3E00000


class _Consts:
    """A body's constant bits, each called once, and words written with them."""

    def __init__(self, B):
        self.B, self.refs = B, {}

    def word(self, value: int, width: int) -> Coll:
        for b in {(value >> i) & 1 for i in range(width)} - set(self.refs):
            self.refs[b] = self.B.call(BL.constant(b)).refs[0]
        return Coll(Array(width, BL.BIT), Explicit(tuple(self.refs[(value >> i) & 1] for i in range(width))))


def _f32_signature(S):
    if (S.activation, S.routine) != ("silu", "triton"):
        raise ValueError(f"GatedActivationElementF32: no f32 routine {S.routine!r} of {S.activation!r}")
    return (("gate", BF16), ("up", BF16)), F32


def _f32_step(B, S, gate, up):
    """``(g * (1.0f / (1.0f + expf(-g)))) * f32(up)``, g = f32(gate), each step RN with subnormals kept; expf is libdevice's."""
    c = _Consts(B)
    g = B.call(SC.Bf16ToF32, gate)
    neg = Coll(F32, concat([g.refs.slice(0, 31), B.call(BL.NOT, g[31]).refs]))
    one = c.word(F_ONE, 32)
    sig = B.call(SC.F32Div, one, B.call(SC.F32Add, one, B.call(_nv_expf(), neg)))
    return B.call(SC.F32Mul, B.call(SC.F32Mul, g, sig), B.call(SC.Bf16ToF32, up))


GatedActivationElementF32 = CompositeDefinition("GatedActivationElementF32", 1, ("activation", "routine"), _f32_signature, _f32_step,
                                      doc=_f32_step.__doc__, conformance="exact-model-tested")


F_NEG_LOG2E = 0xBFB8AA3B
F_INV_448 = 0x3B124925
F_FLT_MIN = 0x00800000


def _trtllm_signature(S):
    return (("up", E4M3), ("su", F32), ("gate", E4M3), ("sg", F32)), F32


def _trtllm_step(B, S, up, su, gate, sg):
    """Under fast math, x1 = su * f32(up), x2 = sg * f32(gate): ``x1 * (x2 * rcp(ex2(x2 * -log2 e) + 1))``, each FMUL and FADD
    flushing subnormals, ex2 and rcp the MUFU's."""
    c = _Consts(B)
    x1 = B.call(AT.F32MulFtzV4, su, B.call(SC.E4m3ToF32, up))
    x2 = B.call(AT.F32MulFtzV4, sg, B.call(SC.E4m3ToF32, gate))
    d = B.call(AT.F32AddFtzV4, B.call(MU.MufuEx2Ftz, B.call(AT.F32MulFtzV4, x2, c.word(F_NEG_LOG2E, 32))), c.word(F_ONE, 32))
    return B.call(AT.F32MulFtzV4, x1, B.call(AT.F32MulFtzV4, x2, B.call(MU.MufuRcpFtz, d)))


GatedActivationElementE4m3 = CompositeDefinition("GatedActivationElementE4m3", 1, ("activation", "routine"), _trtllm_signature, _trtllm_step,
                                      doc=_trtllm_step.__doc__, conformance="exact-model-tested")


def _trtllm_group_signature(S):
    G = S.quantization[1]
    return (("up", Array(G, E4M3)), ("su", F32), ("gate", Array(G, E4M3)), ("sg", F32)), Tuple(Array(G, E4M3), F32)


def _trtllm_group(B, S, up, su, gate, sg):
    """One group: r = the products, amax the fmaxf fold of |r| in column order, s = fmaxf(amax * (1/448), FLT_MIN),
    q = e4m3_sat(rcp(s) * r)."""
    G = S.quantization[1]
    c = _Consts(B)
    step = bind(GatedActivationElementE4m3, activation=S.activation, routine=S.routine)
    r = [B.call(step, up[e], su, gate[e], sg) for e in range(G)]
    amax = B.call(SC.F32Fabs, r[0])
    for e in range(1, G):
        amax = B.call(SC.F32Fmaxf, amax, B.call(SC.F32Fabs, r[e]))
    s = B.call(SC.F32Fmaxf, B.call(AT.F32MulFtzV4, amax, c.word(F_INV_448, 32)), c.word(F_FLT_MIN, 32))
    inv = B.call(MU.MufuRcpFtz, s)
    q = [B.call(SC.F32ToE4m3Sat, B.call(AT.F32MulFtzV4, inv, x)) for x in r]
    return tuple_of(Coll(Array(G, E4M3), concat([w.refs for w in q])), s)


GatedActivationGroupE4m3 = CompositeDefinition("GatedActivationGroupE4m3", 1, ("activation", "routine", "quantization"), _trtllm_group_signature, _trtllm_group,
                                       doc=_trtllm_group.__doc__, conformance="exact-model-tested")


def _check_quant(S) -> tuple[str, int, str]:
    fmt, G, impl = S.quantization
    if fmt != "e4m3" or impl not in QUANTS or QUANTS[impl] != (S.activation, S.routine):
        raise ValueError(f"GatedActivation: no quantisation {S.quantization!r} after {S.routine!r} {S.activation!r} (routines: {QUANTS})")
    if not (G > 0 and G & (G - 1) == 0 and S.width > 0 and S.width % G == 0):
        raise ValueError(f"GatedActivation: the group size is a power of two dividing I (I={S.width}, G={G})")
    return fmt, G, impl


def _group_signature(S):
    _fmt, G, _impl = _check_quant(SimpleNamespace(width=S.quantization[1], activation=S.activation, routine=S.routine,
                                                     quantization=S.quantization))
    return (("gate", Array(G, BF16)), ("up", Array(G, BF16))), Tuple(Array(G, E4M3), F32)


def _group(B, S, gate, up):
    """One group of G: r = the f32 products, s = the e4m3 scale of the tree max of |r|, q = e4m3_sat(clamp(r / s, +-448))."""
    G = S.quantization[1]
    c = _Consts(B)
    step = bind(GatedActivationElementF32, activation=S.activation, routine=S.routine)
    r = [B.call(step, gate[e], up[e]) for e in range(G)]
    vals = [B.call(SC.F32Fabs, x) for x in r]
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [B.call(SC.F32Fmaxf, vals[t], vals[t + h]) for t in range(h)]
    s = B.call(_row_scale(), vals[0])
    hi, lo = c.word(F_448, 32), c.word(F_NEG_448, 32)
    q = [B.call(SC.F32ToE4m3Sat, B.call(SC.F32Fmaxf, lo, B.call(SC.F32Fminf, B.call(SC.F32Div, x, s), hi))) for x in r]
    return tuple_of(Coll(Array(G, E4M3), concat([w.refs for w in q])), s)


GatedActivationGroup = CompositeDefinition("GatedActivationGroup", 1, ("activation", "routine", "quantization"), _group_signature, _group,
                                    doc=_group.__doc__, conformance="exact-model-tested")


def _nv_expf():
    """libdevice `expf` on bits, the exp operation's Definition."""
    from operations.math import libdevice

    return bind(libdevice.ExpF32, routine="cuda_expf")


def _row_scale():
    """The e4m3 scale of an absmax, the FP8 quantisation's Definition."""
    from op_circuits.registry.boolean_fp8 import Fp8RowScaleV2

    return Fp8RowScaleV2


# --- the operation ---------------------------------------------------------------------------------------------------------------

def _signature(S):
    if S.activation not in ROUTINES or S.routine not in ROUTINES[S.activation]:
        raise ValueError(f"GatedActivation: no routine {S.routine!r} of {S.activation!r} (routines: {ROUTINES})")
    if S.routine in FP8_IN:
        _fmt, G, _impl = _check_quant(S)
        n = S.width // G
        return ((("gate", Array(S.width, E4M3)), ("up", Array(S.width, E4M3)), ("gate_scale", Array(n, F32)), ("up_scale", Array(n, F32))),
                Tuple(Array(S.width, E4M3), Array(n, F32)))
    ins = (("gate", Array(S.width, BF16)), ("up", Array(S.width, BF16))) if S.gated else (("gate", Array(S.width, BF16)),)
    if S.quantization is None:
        return ins, Array(S.width, BF16)
    if not S.gated:
        raise ValueError("GatedActivation: a quantised activation is gated")
    _fmt, G, _impl = _check_quant(S)
    return ins, Tuple(Array(S.width, E4M3), Array(S.width // G, F32))


def _body(B, S, gate, up=None, gate_scale=None, up_scale=None):
    """y[i] = `GatedActivationElement_v1`(gate[i], up[i]); quantised, group g is `GatedActivationGroup_v1` over columns gG..(g+1)G."""
    if S.quantization is None:
        step = bind(GatedActivationElement, activation=S.activation, routine=S.routine, gated=S.gated)
        return B.batch(step, gate, up, axes=(0, 0)) if S.gated else B.batch(step, gate, axes=(0,))
    G = S.quantization[1]
    if S.routine in FP8_IN:
        group = bind(GatedActivationGroupE4m3, activation=S.activation, routine=S.routine, quantization=S.quantization)
        parts = [B.call(group, up[g * G:(g + 1) * G], up_scale[g], gate[g * G:(g + 1) * G], gate_scale[g]) for g in range(S.width // G)]
    else:
        group = bind(GatedActivationGroup, activation=S.activation, routine=S.routine, quantization=S.quantization)
        parts = [B.call(group, gate[g * G:(g + 1) * G], up[g * G:(g + 1) * G]) for g in range(S.width // G)]
    return tuple_of(Coll(Array(S.width, E4M3), concat([p[0].refs for p in parts])),
                    Coll(Array(S.width // G, F32), concat([p[1].refs for p in parts])))


GatedActivation = CompositeDefinition("GatedActivation", 1, ("width", "activation", "routine", "gated", "quantization"), _signature, _body, doc=_body.__doc__,
                               conformance="exact-model-tested")
