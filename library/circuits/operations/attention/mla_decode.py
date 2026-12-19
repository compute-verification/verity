"""Multi-head latent attention decode: one decode token's heads over its latent cache rows.

    MlaDecode_v1{routine, heads, keys, splits, window, nope_width, rope_width, group_size, tile, step, scale}
      flashmla:     (q: heads x (nope_width + rope_width) bf16, nope: keys x nope_width e4m3, scales: keys x nope_width/group_size
                     e8m0, rope: keys x rope_width bf16, index: keys i32, window_length: i32, [extra_length: i32], sink: heads f32)
                     -> heads x (nope_width + rope_width) bf16
      flashmla_v32: (q, nope, scales: keys x nope_width/group_size f32, rope, index) -> heads x nope_width bf16
      triton:       (q, kv: keys x (nope_width + rope_width) bf16) -> heads x nope_width bf16
      flashmla_prefill: (q, kv: keys x (nope_width + rope_width) bf16, index: keys i32, length: i32, rows: i32, sink: heads f32)
                     -> heads x (nope_width + rope_width) bf16

``routine`` is the kernel. flashmla is FlashMLA's Hopper sparse FP8 decode (non-fast-math libm: exp2f, log2f, __fdividef): the
token's ``window`` window rows, then its extra rows, each valid against its segment's length, a sink per head, the value the
whole row. flashmla_v32 is its V32 instance: an f32 scale per group rounded to bf16, a row valid iff its index is not -1, no
sink, the value the row's NoPE elements. flashmla_prefill is FlashMLA's sm90 sparse prefill over a workspace of gathered rows
(`MlaDecodeRow_v1` under it is the gather): a row valid iff its index is in [0, rows) and its position below the length, the
tiles taken in pairs (`MlaDecodeTilePair_v1`), the end's divide IEEE. triton is Triton's MLA decode over dense bf16 rows in one split, the value the latent
(NoPE) elements. ``keys`` = splits[-1] * tile rows; ``splits`` = (0, b1, ..., NB) bounds each split's tiles. ``scale`` is the
launch's softmax scale, folded in as the kernels fold it: the f32 word ``softmax_scale * log2 e`` under FlashMLA
(`scale_log2_bits`), the scale's own f32 word under triton.

Each row is staged once (`MlaDecodeRow_v1`), then head h is `MlaDecodeHead_v1`: its splits' tiles (`MlaDecodeTile_v1`), one
split writing bf16, or every split's f32 partial and lse merged. Under flashmla each Definition but the validity is one traced
circuit; under the others a body is its Calls. `launch` binds the statics."""
from __future__ import annotations

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as BS
from verity.circuits.ops.boolean.softmax import f32_gt
from verity.circuits.refs import Coll, array_of, broadcast, concat, strided_view, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.math import float as MF
from operations.math import libdevice as ML
from operations.math.bits import Bits
from operations.replay import replayed

__all__ = ["INSTRUCTIONS", "ROUTINES", "MlaDecode", "MlaDecodeCombine", "MlaDecodeCombineValues", "MlaDecodeCombineWeights",
           "MlaDecodeExponent", "MlaDecodeGate", "MlaDecodeHead", "MlaDecodeOutput", "MlaDecodeRow", "MlaDecodeRowValid",
           "MlaDecodeScore", "MlaDecodeSplit", "MlaDecodeSplitEnd", "MlaDecodeTile", "MlaDecodeTilePair",
           "MlaDecodeWorkspaceValid", "launch"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = I32 = Array(32, BIT)
E8 = Array(8, BIT)
A16 = Array(16, BF16)

INSTRUCTIONS = {"hopper_wgmma": BG.HopperBF16WgmmaDot16}
ROUTINES = ("flashmla", "flashmla_v32", "triton", "flashmla_prefill")

M32 = 0xFFFFFFFF
#: the running max at a split's start (-1e30)
F_MAX_INIT = 0xF149F2CA
F_NINF, F_PINF, F_ONE, F_HALF, F_NEG126 = 0xFF800000, 0x7F800000, 0x3F800000, 0x3F000000, 0xC2FC0000
#: CUDART_L2E_F
L2E = 0x3FB8AA3B
#: Triton's key tile
TRITON_TILE = 32
#: FlashMLA's LOG_2_E, the float 1.44269504f
FLASHMLA_LOG2E = 1.44269504
#: the most output columns one `MlaDecodeCombineValues_v1` weighs
COMBINE_COLUMNS = 256
F2FP_NAN = 0x7FFF


def scale_log2_bits(scale: float) -> int:
    """FlashMLA's ``sm_scale * LOG_2_E`` in double, narrowed to f32."""
    return int(np.float32(float(scale) * float(np.float32(FLASHMLA_LOG2E))).view(np.uint32))


def f32_bits(x: float) -> int:
    return int(np.float32(x).view(np.uint32))


#: each step's Boolean Definition
STEPS = dict(add=EW.F32AddV4, mul=EW.F32MulV4, fma=EW.F32FmaV4, div=EW.F32DivV4, fmax=BS.F32Fmaxf, eq=BS.F32Eq,
             sel=BS.SelectF32, bsel=BS.SelectBf16, guard=BA.GuardNegInfZero, cvt=BG.F2fpBf16, e4m3=BS.E4m3ToF32,
             bmul=EW.Bf16MulBf16, e8m0=bind(MF.ConvertE8m0ToBf16, routine="cuda"),
             shl=bind(MF.ConvertE8m0ToBf16, routine="shift"), exp2=bind(ML.Exp2F32, routine="cuda_exp2f"),
             log2=bind(ML.Log2F32, routine="cuda_log2f"), rcp1=bind(ML.ReciprocalF32, routine="cuda_fdividef"))


class _Ops:
    """One body's steps: ``o.<step>(*colls)`` a Call of that step's Boolean Definition, ``o.word(bits)`` and ``o.half(bits)``
    an f32 and a bf16 constant, ``o.neg(x)`` x with its sign bit flipped."""

    def __init__(self, B):
        self.B, self._defs, self._bits = B, STEPS, Bits(B)

    def word(self, bits: int) -> Coll:
        return self._bits.word(bits, 32)

    def half(self, bits: int) -> Coll:
        return self._bits.word(bits, 16)

    def neg(self, x: Coll) -> Coll:
        return Coll(F32, concat([x.refs.slice(0, 31), self.B.call(BL.NOT, x[31]).refs]))

    def __getattr__(self, name: str):
        d = self._defs[name]
        return lambda *a: self.B.call(d, *a)


def _routed(name: str, statics: tuple, signature, body, flat: tuple = ("flashmla", "flashmla_prefill")) -> CompositeDefinition:
    """The Definition whose circuit, under a routine in ``flat``, is ``body`` traced as one circuit per binding, and otherwise
    ``body``'s Calls."""
    inner = CompositeDefinition(name, 1, statics, signature, body, doc=body.__doc__ or "", register=False)
    traced = EW.specialized(name, 1, statics, replayed(inner, statics, signature), signature, register=False)

    def run(B, S, *args):
        return traced.body(B, S, *args) if getattr(S, "routine", flat[0]) in flat else body(B, S, *args)
    return CompositeDefinition(name, 1, statics, signature, run, doc=body.__doc__ or "", conformance="exact-model-tested")


def _lane(c: int) -> int:
    return (c % 8) // 2


def _staged(D: int):
    """A staged row: its D bf16 elements and its validity bit."""
    return Tuple(Array(D, BF16), BIT)


def _zeros(B, t):
    zero = B.call(BL.constant(0)).refs[0]
    return Coll(t, broadcast(*zero, t.leaves))


def _check_splits(splits) -> int:
    sp = tuple(splits)
    if len(sp) < 2 or sp[0] != 0 or any(b <= a for a, b in zip(sp, sp[1:])):
        raise ValueError(f"MlaDecode: splits {sp} are (0, ..., NB), strictly increasing")
    return sp[-1]


# --- a cache row --------------------------------------------------------------------------------------------------------------------

def _row_valid(C, idx, n, pos):
    """idx != -1 and pos < len (signed)."""
    flip = lambda x: list(x[:31]) + [NOT(x[31])]  # noqa: E731
    return [C.AND(NOT(and_reduce(C, idx)), sub(C, flip(pos), flip(n), 32)[1])]


MlaDecodeRowValid = definition("MlaDecodeRowValid", 1, _row_valid, (("index", I32), ("length", I32), ("position", I32)), BIT,
                               doc="A row is valid iff its index is not -1 and its position is below its segment's length.")


def _row_signature(S):
    if S.routine not in ("flashmla", "flashmla_v32", "flashmla_prefill") or S.nope_width < 1 or S.rope_width < 0 or S.group_size < 1 or S.nope_width % S.group_size:
        raise ValueError(f"MlaDecodeRow: routine {S.routine!r} of {ROUTINES[:2]}, group_size {S.group_size} divides nope_width "
                         f"{S.nope_width}, rope_width {S.rope_width} >= 0")
    D, n = S.nope_width + S.rope_width, S.nope_width // S.group_size
    if S.routine == "flashmla_prefill":
        return (("nope", Array(S.nope_width, E8)), ("scales", Array(n, E8)), ("rope", Array(S.rope_width, BF16))), Array(D, BF16)
    if S.routine == "flashmla":
        return ((("nope", Array(S.nope_width, E8)), ("scales", Array(n, E8)), ("rope", Array(S.rope_width, BF16)), ("valid", BIT)),
                Array(D, BF16))
    return ((("nope", Array(S.nope_width, E8)), ("scales", Array(n, F32)), ("rope", Array(S.rope_width, BF16)), ("index", I32)),
            _staged(D))


def _row(B, S, nope, scales, rope, last=None):
    """NoPE element d is bf16(e4m3 nope[d]) * scale[d / group_size], the scale an e8m0 byte (flashmla), an f32 rounded to bf16
    (flashmla_v32) or the e8m0 byte shifted into a bf16 exponent (flashmla_prefill's gather, which writes every row), then the
    RoPE elements; +0 when invalid. Under flashmla_v32 the row is valid iff its index is not -1, and the validity is returned
    beside it."""
    o = _Ops(B)
    if S.routine == "flashmla_prefill":
        sc = [o.shl(scales[j]) for j in range(S.nope_width // S.group_size)]
        return array_of([o.bmul(o.cvt(o.e4m3(nope[d])), sc[d // S.group_size]) for d in range(S.nope_width)] +
                        [rope[d] for d in range(S.rope_width)])
    if S.routine == "flashmla":
        valid, sc = last, [o.e8m0(scales[j]) for j in range(S.nope_width // S.group_size)]
    else:
        valid = B.call(BS.BitNot, B.call(BS.I32Eq, last, o.word(M32)))
        sc = [o.cvt(scales[j]) for j in range(S.nope_width // S.group_size)]
    z = o.half(0)
    x = [o.bsel(valid, o.bmul(o.cvt(o.e4m3(nope[d])), sc[d // S.group_size]), z) for d in range(S.nope_width)]
    row = array_of(x + [o.bsel(valid, rope[d], z) for d in range(S.rope_width)])
    return row if S.routine == "flashmla" else tuple_of(row, valid)


MlaDecodeRow = _routed("MlaDecodeRow", ("routine", "nope_width", "rope_width", "group_size"), _row_signature, _row)


# --- FlashMLA: a tile, a split's end, a split -------------------------------------------------------------------------------------

def _tile_signature(S):
    if S.width % 16 or S.tile % 16 or S.step not in INSTRUCTIONS or not 1 <= S.value_width <= S.width:
        raise ValueError(f"MlaDecodeTile: width {S.width} and tile {S.tile} are multiples of 16, value_width "
                         f"{S.value_width} in 1..width, step in {sorted(INSTRUCTIONS)}")
    D, DV = S.width, S.value_width
    if S.routine == "triton":
        if S.tile != TRITON_TILE or not 1 <= S.visible <= S.tile:
            raise ValueError(f"MlaDecodeTile: triton's tile is {TRITON_TILE} keys, 1 <= visible {S.visible} <= tile")
        return ((("q", Array(D, BF16)), ("kv", Array(S.visible, Array(D, BF16))), ("e_max", F32), ("e_sum", F32),
                 ("acc", Array(DV, F32))), Tuple(F32, F32, Array(DV, F32)))
    if S.visible != S.tile:
        raise ValueError("MlaDecodeTile: a FlashMLA tile reads all its rows (validity masks them)")
    state = () if S.first else (("negative_max", F32), ("l_prev", Array(4, F32)), ("o_prev", Array(DV, F32)))
    return (("q", Array(D, BF16)), ("k", Array(S.tile, _staged(D)))) + state, Tuple(F32, Array(4, F32), Array(DV, F32))


def _tile(B, S, q, k, *rest):
    """FlashMLA: s[c] = valid ? dot(q, k[c]) : -inf; m' = fmaxf(max(s) * scale, m); r = exp2f(m - m'); P = exp2f(s * scale -
    m'); l = l r + lane sums of P; o = o r + bf16(P) V over the rows' first value_width elements. The state carries -m; a split's
    first tile starts from m = -1e30, l = o = 0. Triton: `_triton_tile`."""
    if S.routine == "triton":
        return _triton_tile(B, S, q, k, *rest)
    state = rest
    o, D, DV, BN = _Ops(B), S.width, S.value_width, S.tile
    scale = o.word(scale_log2_bits(S.scale))
    DOT = INSTRUCTIONS[S.step]
    dot = bind(BG.DotBf16, K=D, DOT=DOT)
    RS = D * 16 + 1
    ninf = o.word(F_NINF)
    s = [o.sel(k[c][1], B.call(dot, q, k[c][0]), ninf) for c in range(BN)]
    bmax = ninf
    for c in range(BN):
        bmax = o.fmax(bmax, s[c])
    m_old = o.word(F_MAX_INIT) if S.first else o.neg(state[0])
    nm = o.neg(o.fmax(o.mul(bmax, scale), m_old))
    r = None if S.first else o.exp2(o.add(m_old, nm))
    p = [o.exp2(o.fma(s[c], scale, nm)) for c in range(BN)]
    lanes = []
    for t in range(4):
        cols = [c for c in range(BN) if _lane(c) == t]
        acc = p[cols[0]]
        for c in cols[1:]:
            acc = o.add(acc, p[c])
        lanes.append(acc if S.first else o.fma(state[1][t], r, acc))
    pb = [o.cvt(x) for x in p]
    out = [o.word(0)] * DV if S.first else list(B.batch(o._defs["mul"], state[2], r, axes=(0, None)))
    for k0 in range(0, BN, 16):
        prow = Coll(Array(16, BF16), concat([pb[k0 + j].refs for j in range(16)]))
        vt = Coll(Array(DV, Array(16, BF16)), concat([strided_view(k, k0 * RS + d * 16, 16, RS, 1, 256) for d in range(DV)]))
        out = list(B.batch(DOT, array_of(out), prow, vt, axes=(0, None, 0)))
    return tuple_of(nm, array_of(lanes), array_of(out))


def _end(o, partial: bool, nm, l, acc, sink):
    """L = (l0 + l1) + (l2 + l3): bf16(o / (L + exp2f(sink log2 e - m))), or (partial) o / L in f32 and lse = log2f(L) + m;
    L = 0 gives 0 (and lse -inf)."""
    B = o.B
    total = o.add(o.add(l[0], l[1]), o.add(l[2], l[3]))
    empty = o.eq(total, o.word(0))
    mul = o._defs["mul"]
    if not partial:
        weight = o.sel(empty, o.word(0), o.rcp1(o.add(total, o.exp2(o.add(o.mul(sink, o.word(L2E)), nm)))))
        return B.batch(o._defs["cvt"], B.batch(mul, acc, weight, axes=(0, None)), axes=(0,))
    weight = o.sel(empty, o.word(0), o.rcp1(total))
    lse = o.sel(empty, o.word(F_NINF), o.add(o.log2(total), o.neg(nm)))
    return tuple_of(B.batch(mul, acc, weight, axes=(0, None)), lse)


def _split_end_signature(S):
    args = (("negative_max", F32), ("l", Array(4, F32)), ("o", Array(S.value_width, F32)))
    return args, Tuple(Array(S.value_width, F32), F32) if S.partial else Array(S.value_width, BF16)


def _split_end(B, S, nm, l, acc):
    """A split's end with no sink (the sink term on the constant -inf)."""
    o = _Ops(B)
    return _end(o, S.partial, nm, l, acc, None if S.partial else o.word(F_NINF))


MlaDecodeSplitEnd = CompositeDefinition("MlaDecodeSplitEnd", 1, ("value_width", "partial"), _split_end_signature, _split_end,
                                        doc=_split_end.__doc__, conformance="exact-model-tested")


def _split_signature(S):
    if S.tiles < 1:
        raise ValueError(f"MlaDecodeSplit: {S.tiles} tiles")
    args = (("q", Array(S.width, BF16)), ("k", Array(S.tiles * S.tile, _staged(S.width))))
    if S.partial:
        return args, Tuple(Array(S.width, F32), F32)
    return args + (("sink", F32),), Array(S.width, BF16)


def _split(B, S, q, k, *rest):
    """The split's tiles in order, then its end with the sink folded in, or (partial) its f32 partial and lse."""
    sink = rest
    BN = S.tile
    nm = l = acc = None
    for b in range(S.tiles):
        tile = bind(MlaDecodeTile, routine="flashmla", width=S.width, value_width=S.width, tile=BN, visible=BN,
                    first=b == 0, step=S.step, scale=S.scale)
        kb = k[b * BN:(b + 1) * BN]
        res = B.call(tile, q, kb) if b == 0 else B.call(tile, q, kb, nm, l, acc)
        nm, l, acc = res[0], res[1], res[2]
    return _end(_Ops(B), S.partial, nm, l, acc, sink[0] if sink else None)


_TILE = ("routine", "width", "value_width", "tile", "visible", "first", "step", "scale")
MlaDecodeSplit = _routed("MlaDecodeSplit", ("tiles", "width", "tile", "partial", "step", "scale"), _split_signature, _split)


# --- Triton: a tile and its pieces ------------------------------------------------------------------------------------------------

def _ex2_approx(C, t):
    """``ex2.approx.f32`` as ptxas lowers it: below -126 MUFU.EX2 of t / 2, squared."""
    small = f32_gt(C, fp.f32_const(F_NEG126), t)[0]
    y = BM.mufu_ex2(C, mux(C, small, fp.f32_mul(C, t, fp.f32_const(F_HALF)), list(t)))
    return mux(C, small, fp.f32_mul(C, y, y), y)


MlaDecodeExponent = definition("MlaDecodeExponent", 1,
                               lambda C, x, m: _ex2_approx(C, fp.f32_mul(C, fp.f32_sub(C, x, m), fp.f32_const(L2E))),
                               (("x", F32), ("m", F32)), F32, doc="Triton's tl.exp(x - m): ex2.approx.f32(RN(RN(x - m) * log2 e))")


def _gate(C, e_max, e_sum):
    e = e_sum[23:31]
    finite = NOT(and_reduce(C, e_max[23:31]))
    normal = C.AND(NOT(and_reduce(C, e)), or_reduce(C, e))
    return [C.AND(C.AND(finite, normal), NOT(e_sum[31]))]


MlaDecodeGate = definition("MlaDecodeGate", 1, _gate, (("e_max", F32), ("e_sum", F32)), BIT,
                           doc="the split's e_max + logf(e_sum) is finite: e_max finite and e_sum a positive normal (FTZ logf)")


def _output(C, acc, e_sum, rcp, gate):
    t = fp.f32_mul(C, BM.div_full_scale_a(C, acc, e_sum), rcp)
    zero = NOT(or_reduce(C, t[:31]))
    t = list(t[:31]) + [C.AND(t[31], NOT(zero))]
    return mux(C, gate[0], fp.f32_to_bf16(C, t, F2FP_NAN), const_bits(F2FP_NAN, 16))


MlaDecodeOutput = definition("MlaDecodeOutput", 1, _output, (("acc", F32), ("e_sum", F32), ("rcp", F32), ("gate", BIT)), BF16,
                             doc="one output word: gate ? bf16(div.full(acc, e_sum) + 0) : 0x7FFF, rcp = div.full's 1 / e_sum")
def _score(B, S, q, k):
    """RN(dot(q, k) * scale): the k16 steps ascending from zero, then the scale's f32 word, folded in, subnormals kept."""
    dot = B.call(bind(BG.DotBf16, K=S.width, DOT=INSTRUCTIONS[S.step]), q, k)
    return B.call(bind(MF.MulConstantF32, constant=f32_bits(S.scale), flush_to_zero=False), dot)


MlaDecodeScore = CompositeDefinition("MlaDecodeScore", 1, ("width", "step", "scale"),
                                     lambda S: ((("q", Array(S.width, BF16)), ("k", Array(S.width, BF16))), F32),
                                     _score, doc=_score.__doc__, conformance="exact-model-tested")


class _Memo:
    def __init__(self, B):
        self.B, self.done = B, {}

    def __call__(self, fn, *args):
        key = (fn.id, *map(id, args))
        if key not in self.done:
            self.done[key] = (self.B.call(fn, *args), args)
        return self.done[key][0]


def _triton_tile(B, S, q, kv, e_max, e_sum, acc):
    """n = max(scores, e_max), re = exp(e_max - n), p = exp(s - n), acc = DOT steps over RN(acc * re), e_sum = fma(e_sum, re,
    the warps' sums of p); masked keys score -inf with value +0."""
    DL, D, NVIS, BN = S.value_width, S.width, S.visible, S.tile
    DOT = INSTRUCTIONS[S.step]
    call = _Memo(B)
    ninf = Coll(F32, concat([B.call(BL.constant(b)).refs for b in ((F_NINF >> i) & 1 for i in range(32))]))
    s = B.batch(bind(MlaDecodeScore, width=D, step=S.step, scale=S.scale), q, kv, axes=(None, 0))
    m = s[0]
    for j in range(1, NVIS):
        m = B.call(BS.F32Fmaxf, m, s[j])
    if NVIS < BN:
        m = B.call(BS.F32Fmaxf, m, ninf)
    n = B.call(BS.F32Fmaxf, m, e_max)
    re = B.call(MlaDecodeExponent, e_max, n)
    p = B.batch(MlaDecodeExponent, s, n, axes=(0, None))
    pm = B.call(MlaDecodeExponent, ninf, n) if NVIS < BN else None
    cols = [p[j] for j in range(NVIS)] + [pm] * (BN - NVIS)

    def add(a, b):
        return call(EW.F32Add, a, b)
    w = []
    for g in range(4):
        x = cols[8 * g:8 * g + 8]
        w.append(add(add(add(x[0], x[1]), add(x[4], x[5])), add(add(x[2], x[3]), add(x[6], x[7]))))
    e_sum = B.call(EW.F32Fma, e_sum, re, add(add(w[0], w[2]), add(w[1], w[3])))
    acc = B.batch(EW.F32Mul, acc, re, axes=(0, None))
    pb = B.batch(BG.F2fpBf16, p, axes=(0,))
    pmb = B.call(BG.F2fpBf16, pm) if pm is not None else None
    zero16 = _zeros(B, BF16)
    for k0 in range(0, BN, 16):
        prow = Coll(A16, concat([(pb[k0 + j] if k0 + j < NVIS else pmb).refs for j in range(16)]))
        if k0 + 16 <= NVIS:
            vcols = [strided_view(kv, 16 * (k0 * D + d), 16, 16 * D, 1, 256) for d in range(DL)]
        else:
            vcols = [concat([(kv[k0 + j][d] if k0 + j < NVIS else zero16).refs for j in range(16)]) for d in range(DL)]
        acc = B.batch(DOT, acc, prow, Coll(Array(DL, A16), concat(vcols)), axes=(0, None, 0))
    return tuple_of(n, e_sum, acc)


MlaDecodeTile = _routed("MlaDecodeTile", _TILE, _tile_signature, _tile)


# --- FlashMLA prefill: a workspace row's validity and a pair of tiles ---------------------------------------------------------------

def _workspace_valid(C, idx, n, pos, rows):
    """idx in [0, rows) and pos < len, signed."""
    flip = lambda x: list(x[:31]) + [NOT(x[31])]  # noqa: E731
    return [and_reduce(C, [NOT(idx[31]), sub(C, flip(idx), flip(rows), 32)[1], sub(C, flip(pos), flip(n), 32)[1]])]


MlaDecodeWorkspaceValid = definition("MlaDecodeWorkspaceValid", 1, _workspace_valid,
                                     (("index", I32), ("length", I32), ("position", I32), ("rows", I32)), BIT,
                                     doc="A workspace row is valid iff its index lies in [0, rows) and its position below the length.")


def _pair_signature(S):
    if S.width % 32 or S.width < 32 or S.tile % 16 or S.step not in INSTRUCTIONS:
        raise ValueError(f"MlaDecodeTilePair: width {S.width} a multiple of 32 (two halves), tile {S.tile} of 16")
    D = S.width
    state = () if S.first else (("negative_max", F32), ("l_prev", Array(8, F32)), ("o_prev", Array(D, F32)))
    return (("q", Array(D, BF16)), ("k", Array(2 * S.tile, _staged(D)))) + state, Tuple(F32, Array(8, F32), Array(D, F32))


def _lane_sums(o, p, BN: int) -> list:
    lanes = []
    for t in range(4):
        pairs = [o.add(p[8 * j + 2 * t], p[8 * j + 2 * t + 1]) for j in range(BN // 8)]
        acc = pairs[0]
        for x in pairs[1:]:
            acc = o.add(acc, x)
        lanes.append(acc)
    return lanes


def _pv(o, S, acc, pb, k, b: int, cols: range) -> list:
    B, BN, DOT = o.B, S.tile, INSTRUCTIONS[S.step]
    RS = S.width * 16 + 1
    for ks in range(BN // 16):
        r0 = b * BN + 16 * ks
        prow = Coll(Array(16, BF16), concat([pb[16 * ks + j].refs for j in range(16)]))
        vt = Coll(Array(len(cols), Array(16, BF16)), concat([strided_view(k, r0 * RS + d * 16, 16, RS, 1, 256) for d in cols]))
        acc = list(B.batch(DOT, array_of(acc), prow, vt, axes=(0, None, 0)))
    return acc


def _pair(B, S, q, k, *rest):
    """Two tiles, one per warpgroup, each warpgroup half the output columns: the second tile's scores over the key rotated by
    half; m0 = fmaxf(m, c0), m1 = fmaxf(m0, c1) of the tiles' scaled maxima; P_i = exp2f(s_i * scale - m_i), sf =
    exp2f(m0 - m1); the lanes' sums of column pairs; o's first half takes tile 0 then, scaled by sf, tile 1, its second half
    tile 1 then tile 0's P scaled by sf. The state carries -m; the first pair starts from m = -1e30, l = o = 0."""
    state = rest
    o, D, BN = _Ops(B), S.width, S.tile
    scale = o.word(scale_log2_bits(S.scale))
    H = D // 2
    dot = bind(BG.DotBf16, K=D, DOT=INSTRUCTIONS[S.step])
    ninf, mul = o.word(F_NINF), o._defs["mul"]
    rot = lambda x: Coll(x.type, concat([x[H:].refs, x[:H].refs]))  # noqa: E731
    qr = rot(q)
    s0 = [o.sel(k[c][1], B.call(dot, q, k[c][0]), ninf) for c in range(BN)]
    s1 = [o.sel(k[BN + c][1], B.call(dot, qr, rot(k[BN + c][0])), ninf) for c in range(BN)]
    cur = []
    for s in (s0, s1):
        mx = ninf
        for x in s:
            mx = o.fmax(mx, x)
        cur.append(o.mul(mx, scale))
    m = o.word(F_MAX_INIT) if S.first else o.neg(state[0])
    m0 = o.fmax(m, cur[0])
    nm0 = o.neg(m0)
    m1 = o.fmax(m0, cur[1])
    nm1 = o.neg(m1)
    sf = o.exp2(o.add(m0, nm1))
    p0 = [o.exp2(o.fma(x, scale, nm0)) for x in s0]
    p1 = [o.exp2(o.fma(x, scale, nm1)) for x in s1]
    u0, u1 = _lane_sums(o, p0, BN), _lane_sums(o, p1, BN)
    if S.first:
        l0, l1 = [o.mul(u, sf) for u in u0], u1
        lo, hi = [o.word(0)] * H, [o.word(0)] * (D - H)
    else:
        l_prev, o_prev = state[1], state[2]
        so0, so1 = o.exp2(o.add(m, nm0)), o.exp2(o.add(m, nm1))
        l0 = [o.mul(o.fma(l_prev[t], so0, u0[t]), sf) for t in range(4)]
        l1 = [o.fma(l_prev[4 + t], so1, u1[t]) for t in range(4)]
        lo = list(B.batch(mul, o_prev[:H], so0, axes=(0, None)))
        hi = list(B.batch(mul, o_prev[H:], so1, axes=(0, None)))
    pb1 = [o.cvt(x) for x in p1]
    lo = _pv(o, S, lo, [o.cvt(x) for x in p0], k, 0, range(H))
    lo = _pv(o, S, list(B.batch(mul, array_of(lo), sf, axes=(0, None))), pb1, k, 1, range(H))
    hi = _pv(o, S, hi, pb1, k, 1, range(H, D))
    hi = _pv(o, S, hi, [o.cvt(o.mul(x, sf)) for x in p0], k, 0, range(H, D))
    return tuple_of(nm1, array_of(l0 + l1), array_of(lo + hi))


MlaDecodeTilePair = _routed("MlaDecodeTilePair", ("width", "tile", "first", "step", "scale"), _pair_signature, _pair)


# --- the combines -------------------------------------------------------------------------------------------------------------------

def _halving(vals: list, op):
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [op(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


def _negative_g(o, NS: int, lse, sink=None):
    """-g, split s weighing exp2f(lse[s] - g): g the log2 of the splits' sum of exp2f(lse - max) (32 lanes, then a halving tree)
    plus max, the sink folded in when there is one."""
    mx = o.word(F_NINF)
    for s in range(NS):
        mx = o.fmax(mx, lse[s])
    mx = o.guard(mx)
    nmx = o.neg(mx)
    e = [o.exp2(o.add(lse[s], nmx)) for s in range(NS)]
    lanes = []
    for ln in range(32):
        acc = None
        for s in range(ln, NS, 32):
            acc = e[s] if acc is None else o.add(acc, e[s])
        lanes.append(acc)
    total = _halving(lanes, lambda a, b: a if b is None else b if a is None else o.add(a, b))
    g = o.sel(o.eq(total, o.word(0)), o.word(F_PINF), o.add(o.log2(total), mx))
    if sink is not None:
        sl2e = o.word(L2E)
        g_sink = o.add(g, o.log2(o.add(o.word(F_ONE), o.exp2(o.fma(sink, sl2e, o.neg(g))))))
        g_none = o.sel(o.eq(sink, o.word(F_NINF)), o.word(F_PINF), o.mul(sink, sl2e))
        g = o.sel(o.eq(g, o.word(F_PINF)), g_none, g_sink)
    return o.neg(g)


def _combine_signature(S):
    if S.splits < 2:
        raise ValueError(f"MlaDecodeCombine: {S.splits} splits (one split writes its own output)")
    return ((("lse", Array(S.splits, F32)), ("partial", Array(S.splits, Array(S.width, F32))), ("sink", F32)),
            Array(S.width, BF16))


def _combine(B, S, lse, partial, sink):
    """out = bf16(fma chain over the splits of exp2f(lse[s] - g) partial[s]), g with the sink."""
    o = _Ops(B)
    ng = _negative_g(o, S.splits, lse, sink)
    res = o.word(0)
    for s in range(S.splits):
        res = B.batch(o._defs["fma"], o.exp2(o.add(lse[s], ng)), partial[s], res, axes=(None, 0, None if s == 0 else 0))
    return B.batch(o._defs["cvt"], res, axes=(0,))


MlaDecodeCombine = _routed("MlaDecodeCombine", ("splits", "width"), _combine_signature, _combine)


def _weights(B, S, lse):
    """Split s's weight exp2f(lse[s] - g), with no sink."""
    o = _Ops(B)
    ng = _negative_g(o, S.splits, lse)
    return array_of([o.exp2(o.add(lse[s], ng)) for s in range(S.splits)])


MlaDecodeCombineWeights = CompositeDefinition(
    "MlaDecodeCombineWeights", 1, ("splits",), lambda S: ((("lse", Array(S.splits, F32)),), Array(S.splits, F32)), _weights,
    doc=_weights.__doc__, conformance="exact-model-tested")


def _values(B, S, w, partial):
    """``columns`` output columns: from 0 one FFMA a split in split order, then bf16."""
    if S.splits < 2 or S.columns < 1:
        raise ValueError(f"MlaDecodeCombineValues: {S.splits} splits (at least two) over {S.columns} columns")
    o = _Ops(B)
    res = o.word(0)
    for s in range(S.splits):
        res = B.batch(o._defs["fma"], w[s], partial[s], res, axes=(None, 0, None if s == 0 else 0))
    return B.batch(o._defs["cvt"], res, axes=(0,))


MlaDecodeCombineValues = CompositeDefinition(
    "MlaDecodeCombineValues", 1, ("splits", "columns"),
    lambda S: ((("w", Array(S.splits, F32)), ("partial", Array(S.splits, Array(S.columns, F32)))), Array(S.columns, BF16)),
    _values, doc=_values.__doc__, conformance="exact-model-tested")


# --- a head ---------------------------------------------------------------------------------------------------------------------------

def _value_size(S) -> int:
    return S.width if S.routine == "flashmla" else S.value_width


def _head_signature(S):
    D, DV = S.width, _value_size(S)
    if S.routine == "triton":
        return (("q", Array(D, BF16)), ("kv", Array(S.keys, Array(D, BF16)))), Array(DV, BF16)
    if S.routine == "flashmla_prefill" and (len(S.splits) != 2 or S.splits[1] % 2):
        raise ValueError(f"MlaDecodeHead: flashmla_prefill runs one split of whole tile pairs, not {S.splits}")
    if _check_splits(S.splits) * S.tile != S.keys:
        raise ValueError(f"MlaDecodeHead: keys {S.keys} are the splits' {S.splits[-1]} tiles of {S.tile}")
    sink = (("sink", F32),) if S.routine in ("flashmla", "flashmla_prefill") else ()
    return (("q", Array(D, BF16)), ("k", Array(S.keys, _staged(D)))) + sink, Array(DV, BF16)


def _head(B, S, q, k, *rest):
    """flashmla_prefill: the tile pairs in order, then bf16(o * (L == 0 ? 0 : 1 / (L + exp2f(sink log2 e - m)))), the divide
    IEEE. flashmla: one split writing bf16, or each split's partial and lse and the combine. flashmla_v32: each split's tiles
    and end, past one split the weights and the values, `COMBINE_COLUMNS` columns a Call. triton: the tiles ascending from
    (-inf, 0, 0), then each output word."""
    sp, BN, D, DV = tuple(S.splits), S.tile, S.width, _value_size(S)
    if S.routine == "triton":
        e_max = Coll(F32, concat([B.call(BL.constant(b)).refs for b in ((F_NINF >> i) & 1 for i in range(32))]))
        e_sum, acc = _zeros(B, F32), _zeros(B, Array(DV, F32))
        for lo in range(0, S.keys, BN):
            hi = min(S.keys, lo + BN)
            tile = bind(MlaDecodeTile, routine="triton", width=D, value_width=DV, tile=BN, visible=hi - lo, first=lo == 0,
                        step=S.step, scale=S.scale)
            st = B.call(tile, q, k[lo:hi], e_max, e_sum, acc)
            e_max, e_sum, acc = st[0], st[1], st[2]
        rcp = B.call(BM.DivFullRcp, e_sum)
        gate = B.call(MlaDecodeGate, e_max, e_sum)
        return B.batch(MlaDecodeOutput, acc, e_sum, rcp, gate, axes=(0, None, None, None))
    if S.routine == "flashmla_prefill":
        (sink,) = rest
        o = _Ops(B)
        nm = l = acc = None
        for j in range(sp[1] // 2):
            pair = bind(MlaDecodeTilePair, width=D, tile=BN, first=j == 0, step=S.step, scale=S.scale)
            kj = k[2 * j * BN:2 * (j + 1) * BN]
            res = B.call(pair, q, kj) if j == 0 else B.call(pair, q, kj, nm, l, acc)
            nm, l, acc = res[0], res[1], res[2]
        total = o.add(o.add(o.add(l[0], l[1]), o.add(l[2], l[3])), o.add(o.add(l[4], l[5]), o.add(l[6], l[7])))
        den = o.add(total, o.exp2(o.add(o.mul(sink, o.word(L2E)), nm)))
        weight = o.sel(o.eq(total, o.word(0)), o.word(0), o.div(o.word(F_ONE), den))
        return B.batch(o._defs["cvt"], B.batch(o._defs["mul"], acc, weight, axes=(0, None)), axes=(0,))
    if S.routine == "flashmla":
        (sink,) = rest

        def split(n, partial):
            return bind(MlaDecodeSplit, tiles=n, width=D, tile=BN, partial=partial, step=S.step, scale=S.scale)
        if len(sp) == 2:
            return B.call(split(sp[1], False), q, k, sink)
        parts = [B.call(split(b - a, True), q, k[a * BN:b * BN]) for a, b in zip(sp, sp[1:])]
        partial = Coll(Array(len(parts), Array(D, F32)), concat([p[0].refs for p in parts]))
        return B.call(bind(MlaDecodeCombine, splits=len(parts), width=D), array_of([p[1] for p in parts]), partial, sink)
    def run(a: int, b: int, partial: bool):
        nm = l = acc = None
        for t in range(a, b):
            tile = bind(MlaDecodeTile, routine="flashmla_v32", width=D, value_width=DV, tile=BN, visible=BN, first=t == a,
                        step=S.step, scale=S.scale)
            kb = k[t * BN:(t + 1) * BN]
            res = B.call(tile, q, kb) if t == a else B.call(tile, q, kb, nm, l, acc)
            nm, l, acc = res[0], res[1], res[2]
        return B.call(bind(MlaDecodeSplitEnd, value_width=DV, partial=partial), nm, l, acc)
    if len(sp) == 2:
        return run(0, sp[1], False)
    parts = [run(a, b, True) for a, b in zip(sp, sp[1:])]
    NS, G = len(parts), min(DV, COMBINE_COLUMNS)
    if DV % G:
        raise ValueError(f"MlaDecodeHead: value_width {DV} is a multiple of {COMBINE_COLUMNS} past it")
    w = B.call(bind(MlaDecodeCombineWeights, splits=NS), array_of([p[1] for p in parts]))
    cols = [B.call(bind(MlaDecodeCombineValues, splits=NS, columns=G), w,
                   Coll(Array(NS, Array(G, F32)), concat([p[0][c:c + G].refs for p in parts]))) for c in range(0, DV, G)]
    return Coll(Array(DV, BF16), concat([c.refs for c in cols]))


MlaDecodeHead = _routed("MlaDecodeHead", ("routine", "keys", "splits", "width", "value_width", "tile", "step", "scale"),
                        _head_signature, _head)


# --- the operation ----------------------------------------------------------------------------------------------------------------

def _signature(S):
    if S.routine not in ROUTINES:
        raise ValueError(f"MlaDecode: no routine {S.routine!r} ({ROUTINES})")
    N, D = S.keys, S.nope_width + S.rope_width
    q = (("q", Array(S.heads, Array(D, BF16))),)
    if S.routine == "triton":
        if tuple(S.splits) != (0, -(-N // S.tile)) or S.window is not None or S.group_size is not None:
            raise ValueError("MlaDecode: triton runs one split and has no window or scale groups")
        return q + (("kv", Array(N, Array(D, BF16))),), Array(S.heads, Array(S.nope_width, BF16))
    if _check_splits(S.splits) * S.tile != N:
        raise ValueError(f"MlaDecode: keys {N} are the splits' {S.splits[-1]} tiles of {S.tile}")
    if S.routine == "flashmla_prefill":
        if S.window is not None or S.group_size is not None:
            raise ValueError("MlaDecode: flashmla_prefill reads gathered rows, with no window or scale groups")
        return q + (("kv", Array(N, Array(D, BF16))), ("index", Array(N, I32)), ("length", I32), ("rows", I32),
                    ("sink", Array(S.heads, F32))), Array(S.heads, Array(D, BF16))
    rows = (("nope", Array(N, Array(S.nope_width, E8))),
            ("scales", Array(N, Array(S.nope_width // S.group_size, E8 if S.routine == "flashmla" else F32))),
            ("rope", Array(N, Array(S.rope_width, BF16))), ("index", Array(N, I32)))
    if S.routine == "flashmla_v32":
        if S.window is not None:
            raise ValueError("MlaDecode: flashmla_v32 has no window")
        return q + rows, Array(S.heads, Array(S.nope_width, BF16))
    if S.window % S.tile or not S.tile <= S.window <= N:
        raise ValueError(f"MlaDecode: window {S.window} is a multiple of tile {S.tile} in [tile, {N}]")
    lengths = (("window_length", I32),) + ((("extra_length", I32),) if N > S.window else ())
    return q + rows + lengths + (("sink", Array(S.heads, F32)),), Array(S.heads, Array(D, BF16))


def _head_of(S):
    return bind(MlaDecodeHead, routine=S.routine, keys=S.keys, splits=tuple(S.splits), width=S.nope_width + S.rope_width,
                value_width=S.nope_width + (S.rope_width if S.routine == "flashmla_prefill" else 0), tile=S.tile,
                step=S.step, scale=S.scale)


def _body(B, S, q, *rest):
    """flashmla: each row's validity (window rows against window_length, extra rows against extra_length from position 0)
    and staging once, then `MlaDecodeHead_v1` per head. flashmla_prefill: each gathered row's validity and masking once. flashmla_v32: each row staged with its validity once, then the heads.
    triton: the heads over the rows."""
    if S.routine == "triton":
        (kv,) = rest
        return B.batch(_head_of(S), q, kv, axes=(0, None))
    if S.routine == "flashmla_prefill":
        kv, index, length, rows_, sink = rest
        o, N = _Ops(B), S.keys
        z = o.half(0)
        valid = [B.call(MlaDecodeWorkspaceValid, index[r], length, o.word(r), rows_) for r in range(N)]
        masked = [B.batch(o._defs["bsel"], valid[r], kv[r], z, axes=(None, 0, None)) for r in range(N)]
        staged = Coll(Array(N, _staged(S.nope_width + S.rope_width)), concat([x for r in range(N) for x in (masked[r].refs, valid[r].refs)]))
        return B.batch(_head_of(S), q, staged, sink, axes=(0, None, 0))
    row = bind(MlaDecodeRow, routine=S.routine, nope_width=S.nope_width, rope_width=S.rope_width, group_size=S.group_size)
    nope, scales, rope, index, *rest = rest
    if S.routine == "flashmla_v32":
        return B.batch(_head_of(S), q, B.batch(row, nope, scales, rope, index, axes=(0, 0, 0, 0)), axes=(0, None))
    *lengths, sink = rest
    o, NW, N = _Ops(B), S.window, S.keys
    valid = [B.call(MlaDecodeRowValid, index[r], lengths[0], o.word(r)) if r < NW else
             B.call(MlaDecodeRowValid, index[r], lengths[1], o.word(r - NW)) for r in range(N)]
    rows = B.batch(row, nope, scales, rope, Coll(Array(N, BIT), concat([v.refs for v in valid])), axes=(0, 0, 0, 0))
    staged = Coll(Array(N, _staged(S.nope_width + S.rope_width)), concat([x for r in range(N) for x in (rows[r].refs, valid[r].refs)]))
    return B.batch(_head_of(S), q, staged, sink, axes=(0, None, 0))


MlaDecode = _routed("MlaDecode", ("routine", "heads", "keys", "splits", "window", "nope_width", "rope_width", "group_size", "tile",
                                  "step", "scale"), _signature, _body)


# --- the launch rule ---------------------------------------------------------------------------------------------------------------

def launch(routine: str, heads: int, keys: int, splits=None, window: int | None = None, nope_width: int = 512,
           rope_width: int = 64, group_size: int | None = None, tile: int | None = None, scale: float | None = None) -> dict:
    """The statics of one token: FlashMLA's sm90 sparse FP8 decode (its padded window rows and its split boundaries, the
    scheduler's), its V32 instance (the step's split boundaries, every token the same), its sparse prefill (splits (0, 2 NP),
    NP = ceil(ceil(topk_length / 64) / 2) tile pairs), or Triton's MLA decode in one split of 32-key tiles. ``scale`` is the
    launch's softmax scale, by default (nope_width + rope_width) ** -0.5."""
    scale = (nope_width + rope_width) ** -0.5 if scale is None else scale
    if routine == "triton":
        tile = TRITON_TILE
        return dict(routine=routine, heads=heads, keys=keys, splits=(0, -(-keys // tile)), window=None, nope_width=nope_width,
                    rope_width=rope_width, group_size=None, tile=tile, step="hopper_wgmma", scale=scale)
    if routine not in ROUTINES:
        raise ValueError(f"no MLA decode rule for {routine!r}")
    tile = 64 if tile is None else tile
    if _check_splits(splits) * tile != keys:
        raise ValueError(f"{keys} keys are not the splits' {splits[-1]} tiles of {tile}")
    if routine == "flashmla_prefill":
        return dict(routine=routine, heads=heads, keys=keys, splits=tuple(splits), window=None, nope_width=nope_width,
                    rope_width=rope_width, group_size=None, tile=tile, step="hopper_wgmma", scale=scale)
    default_group = 64 if routine == "flashmla" else 128
    return dict(routine=routine, heads=heads, keys=keys, splits=tuple(splits), window=window if routine == "flashmla" else None,
                nope_width=nope_width, rope_width=rope_width, group_size=default_group if group_size is None else group_size, tile=tile,
                step="hopper_wgmma", scale=scale)

