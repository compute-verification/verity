"""Sparse MLA attention: one query token's heads over the key rows the indexer selected (MLA's one latent KV head), each
row [kv_c | k_pe], on bits.

    SparseMlaAttention_v1{keys, heads, rope_width, latent_width, tile, step, routine, format, split, scale,
                          output_scale}
        (query_latent: heads x latent_width, query_rope: heads x rope_width, rows: keys x (latent_width + rope_width))
        -> heads x latent_width bf16
    SparseMlaAttentionHead_v1: one head, the same statics but heads
    SparseMlaAttentionQueryHead_v1{latent_width, rope_width, query_scale}
        (nope: latent_width bf16, rope: rope_width bf16, rotary: rope_width bf16) -> latent_width + rope_width e4m3
    SparseMlaAttentionQuery_v1{heads, latent_width, rope_width, query_scale}   a token's heads of it, the e4m3 query

``routine`` is the kernel: ``fa3`` (FlashAttention 3's sparse MLA on sm_90: key blocks visited last to first, the online
softmax of four lane sums, ``split`` the token's split count, merged by the combine kernel) or ``trtllm`` (TRT-LLM-gen's
sparse MLA generation kernels on cc 10.x: tiles ascending, tile / 4 lane sums, ``split`` the launch's bound on a row's
CTAs, merged in CTA order).  ``format`` is the words of the query and the rows: ``bf16``, or ``e4m3`` (``trtllm`` only, P
quantized to e4m3 too, ``output_scale`` the output scale; None elsewhere).  ``step`` is the tensor-core step.  In the bodies
T, NH, DR, DV, BN, NVIS and G are keys, heads, rope_width, latent_width, tile, visible and columns.

Under ``fa3`` a head and a token are each one traced circuit, as are the ends and the merge; the units its chain is cut into
(`chain`) are Calls: `SparseMlaAttentionBlock_v1`, or that block cut at P, `SparseMlaAttentionBlockScores_v1` and
`SparseMlaAttentionValues_v1` on column blocks reading the key rows' writers `SparseMlaAttentionKeyRows_v1`, then
`SparseMlaAttentionEnd_v1`, or per split `SparseMlaAttentionSplitEnd_v1` and `SparseMlaAttentionMerge_v1`.  ``live`` units
select their outputs by a decode step's bit.  Under ``trtllm`` a head is Calls of `SparseMlaAttentionTileScores_v1`,
`SparseMlaAttentionTileSoftmax_v1`, `SparseMlaAttentionValues_v1` and the ends and merge, each its word steps on their
Boolean versions.  `launch` binds the statics from a launch; `sparse_mla_reference` evaluates words.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits
from verity.circuits.boolean.trace import emit, trace
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import bits as BS
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as BSC
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.mufu import DivFullRcp, MufuEx2Ftz, MufuRcpFtz
from verity.circuits.ops.prims import Bf16ToF32, F2fpBf16, F32ToE4m3Sat, const
from verity.circuits.ops.scalar import I32Eq, SelectF32
from verity.circuits.refs import Coll, array_of, broadcast, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.math.bits import Bits

from operations.attention import indexer as IX
from operations.math import float as MF
from operations.math import libdevice as ML
from operations.replay import own_gates, replay

__all__ = ["SparseMlaAttention", "SparseMlaAttentionHead", "SparseMlaAttentionQuery", "SparseMlaAttentionQueryHead", "SparseMlaAttentionBlock", "SparseMlaAttentionBlockScores", "SparseMlaAttentionTileScores",
           "SparseMlaAttentionTileSoftmax", "SparseMlaAttentionValues", "SparseMlaAttentionKeyRows", "SparseMlaAttentionEnd", "SparseMlaAttentionSplitEnd", "SparseMlaAttentionMerge",
           "ROUTINES", "chain", "launch"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = Array(32, BIT)
E4M3 = Array(8, BIT)
LIVE_WORD = Array(16, BIT)

#: each kernel's formats
ROUTINES = {"fa3": ("bf16",), "trtllm": ("bf16", "e4m3")}
_ELEM = {"bf16": BF16, "e4m3": E4M3}

NEG_INF, LN2, LOG2E = 0xFF800000, 0x3F317218, 0x3FB8AA3B
NEG_MAX = 0xFF7FFFFF
#: 448, e4m3's largest finite, and log2(448): the e4m3 kernels' P scale and its exponent offset
P_MAX, LOG2_P_MAX = 0x43E00000, 0x410CEAED
#: the combine kernel's warp, the trtllm warp's lanes of a tile's 32 keys
WARP, WARP_LANES = 32, 8
#: keys a trtllm scores unit takes at most, the widest column block of its values units, the merge's column block under fa3
SCORE_KEYS, TRTLLM_COLS, MERGE_COLS = 64, 256, 64


def f32_bits(x: float) -> int:
    return int(np.array([x], np.float32).view(np.uint32)[0])


def scale_log2_bits(scale: float) -> int:
    """``float(scale) * M_LOG2E`` in double, narrowed to f32."""
    return f32_bits(float(np.float32(scale)) * 1.4426950408889634)


def lse_scale_bits(scale: float) -> int:
    """``scale_log2 * float(M_LN2)``, FMUL.FTZ of two normal words."""
    c = np.array([scale_log2_bits(scale), LN2], np.uint32).view(np.float32)
    return f32_bits(float(np.float32(c[0] * c[1])))

# --- the pieces an fa3 block shares with FlashAttention, and its rows cut at the operand they share ---------------------------

def _flash():
    """`flash`, which reads this module's constants."""
    from operations.attention import flash

    return flash


def _instruction(step) -> str:
    """`flash`'s name of the k16 step ``step``."""
    for name, d in _flash().INSTRUCTIONS.items():
        if d is step:
            return name
    raise ValueError(f"fa3's k16 step is one of flash's instructions, not {step.id}")


def _step_row(B, step, a: Coll, bs: Coll, acc: Coll | None, axis: int = 0) -> Coll:
    """One `FlashAttentionStep_v1` per member of a row sharing ``a``, whose own gates are computed once: ``bs`` (along
    ``axis``) and ``acc`` (None: +0) hold one member each."""
    S = dict(step=_instruction(step), width=a.type.n, accumulate=acc is not None)
    own = B.call(bind(_flash().FlashAttentionStepShared, **S), a)
    if acc is None:
        return B.batch(bind(_flash().FlashAttentionStep, **S), a, bs, own, axes=(None, axis, None))
    return B.batch(bind(_flash().FlashAttentionStep, **S), a, bs, acc, own, axes=(None, axis, 0, None))


def _full_step(S):
    return bind(_flash().FlashAttentionStep, step=_instruction(S.step), width=16, accumulate=True)


def _full_step_gates(S):
    c = BS.compile(_full_step(S))
    return lambda C, *elements: replay(c, C, [f for e in elements for f in e])


SparseMlaAttentionStepKey, SparseMlaAttentionStep = EW.shared_specialized(
    ("SparseMlaAttentionStepKey", "SparseMlaAttentionStep"), 1, ("step",), _full_step_gates, lambda S: _full_step(S).signature(), 1,
    ("The gates of the k16 step DOT(acc, a, b) that read only one bf16 word of b, once a word whichever steps read it.",
     "The k16 step DOT(acc, a, b) from a's own gates (`FlashAttentionStepShared_v1`) and each word of b's (keyed)."),
    by_element=True)
SparseMlaAttentionStepKey.build = own_gates(SparseMlaAttentionStepKey)  # type: ignore[attr-defined]
SparseMlaAttentionStep.build = own_gates(SparseMlaAttentionStep)  # type: ignore[attr-defined]

SparseMlaAttentionRescaleShared, SparseMlaAttentionRescale = EW.shared_operand(
    ("SparseMlaAttentionRescaleShared", "SparseMlaAttentionRescale"), 1, BA.F32MulFtz.build, (("x", F32), ("scale", F32)), F32, 1,
    ("The gates of FMUL.FTZ(x, scale) that read only the scale, once a row.", "FMUL.FTZ(x, scale) from the scale's own gates."))
SparseMlaAttentionExponentShared, SparseMlaAttentionExponent = EW.shared_specialized(
    ("SparseMlaAttentionExponentShared", "SparseMlaAttentionExponent"), 1, ("constant",),
    lambda S: lambda C, score, maximum: BA.F32FmaSubFtz.build(C, score, const_bits(S.constant, 32), maximum),
    lambda S: ((("score", F32), ("maximum", F32)), F32), 1,
    ("The gates of FFMA.FTZ(score, constant, -maximum) that read only the maximum, once a row.",
     "FFMA.FTZ(score, constant, -maximum), the f32 word constant folded, from the maximum's own gates."))
SparseMlaAttentionLaneRescaleShared, SparseMlaAttentionLaneRescale = EW.shared_operand(
    ("SparseMlaAttentionLaneRescaleShared", "SparseMlaAttentionLaneRescale"), 1, BA.F32FmaFtz.build,
    (("scale", F32), ("lane", F32), ("sum", F32)), F32, 0,
    ("The gates of FFMA.FTZ(scale, lane, sum) that read only the scale, once a row.",
     "FFMA.FTZ(scale, lane, sum) from the scale's own gates."))


def _scale_row(B, xs: Coll, scale: Coll) -> Coll:
    return B.batch(SparseMlaAttentionRescale, xs, scale, B.call(SparseMlaAttentionRescaleShared, scale), axes=(0, None, None))


def _online_softmax(B, c: Bits, NVIS: int, FIRST: bool, scores: Coll, m_prev, l_prev, K: int):
    """An fa3 block's online softmax between its scores and its P V steps: the running max (guarded against -inf in a first
    block only), the rescale ex2((m_prev - max) K) (none in a first block), P = ex2(s K - max K) and the four lane sums, K the
    f32 word scale log2(e), folded. Returns (the max, the lanes, bf16(P) by column, the rescale or None)."""
    s = list(scores)
    bmax = s[0]
    for j in range(1, NVIS):
        bmax = B.call(BA.F32Max, bmax, s[j])
    m_new = bmax if FIRST else B.call(BA.F32Max, m_prev, bmax)
    by_scale = bind(MF.MulConstantF32, constant=K, flush_to_zero=True)
    rescale = None if FIRST else B.call(BM.MufuEx2Ftz, B.call(by_scale, B.call(BA.F32SubFtz, m_prev, m_new)))
    max_scaled = B.call(by_scale, B.call(BA.GuardNegInfZero, m_new) if FIRST else m_new)
    exponent, own = bind(SparseMlaAttentionExponent, constant=K), bind(SparseMlaAttentionExponentShared, constant=K)
    p = list(B.batch(BM.MufuEx2Ftz, B.batch(exponent, scores, max_scaled, B.call(own, max_scaled), axes=(0, None, None)),
                     axes=(0,)))
    columns = [[j for j in range(NVIS) if (j % 8) // 2 == lane] for lane in range(4)]
    lanes = [p[cs[0]] if cs else c.zeros(F32) for cs in columns]
    if not FIRST:
        lanes = list(B.batch(SparseMlaAttentionLaneRescale, rescale, l_prev, array_of(lanes),
                             B.call(SparseMlaAttentionLaneRescaleShared, rescale), axes=(None, 0, 0, None)))
    for lane, cs in enumerate(columns):
        for j in cs[1:]:
            lanes[lane] = B.call(BA.F32AddFtz, lanes[lane], p[j])
    return m_new, lanes, [B.call(BG.F2fpBf16, x) for x in p], rescale


# --- the steps -----------------------------------------------------------------------------------------------------------------

class Steps:
    """The callees of a body: ``defs[name]`` by attribute (``st.mul(a, b)``), ``word(bits)`` an f32 constant (each once),
    ``zero()`` the zero operand word, ``elem`` the operand words' type."""

    def __init__(self, B, defs: dict, word, zero, elem):
        self.B, self.defs, self._word, self._zero, self.elem = B, defs, word, zero, elem
        self._words: dict = {}
        self._z = None

    def word(self, bits: int):
        if bits not in self._words:
            self._words[bits] = self._word(bits)
        return self._words[bits]

    def zero(self):
        if self._z is None:
            self._z = self._zero()
        return self._z

    def __getattr__(self, name: str):
        d = self.defs[name]
        return lambda *a: self.B.call(d, *a)


FA3 = dict(max=BA.F32Max, guard=BA.GuardNegInfZero, ex2=BM.MufuEx2Ftz, mul=BA.F32MulFtz, sub=BA.F32SubFtz,
           fmasub=BA.F32FmaSubFtz, fma=BA.F32FmaFtz, add=BA.F32AddFtz, cvt=BG.F2fpBf16, lg2=bind(ML.SpecialFunctionLog2F32),
           nez=bind(MF.CompareZeroF32, comparison="not_equal", flush_to_zero=True),
           gtz=bind(MF.CompareZeroF32, comparison="greater", flush_to_zero=True), sel=BSC.SelectI32)


def fa3_steps(B) -> Steps:
    c = Bits(B)
    return Steps(B, FA3, lambda bits: c.word(bits, 32), lambda: c.word(0, 16), BF16)


@lru_cache(maxsize=None)
def _trtllm_defs() -> dict:
    """The trtllm steps' word Definitions, each read as its Boolean version."""
    words = dict(max=W.F32Max, ex2=MufuEx2Ftz, rcp=MufuRcpFtz, eq=I32Eq, sel=SelectF32, cvt=F2fpBf16, widen=Bf16ToF32,
                 add=W.F32AddV2, mul=W.F32MulV2, fma=W.F32FmaV2, sub_ftz=W.F32SubFtzV2, mul_ftz=W.F32MulFtzV2,
                 fma_ftz=W.F32FmaFtzV2, e4m3=F32ToE4m3Sat)
    return {k: boolean_version(v) for k, v in words.items()}


def trtllm_steps(B, fmt: str = "bf16") -> Steps:
    elem = _ELEM[fmt]
    return Steps(B, _trtllm_defs(), lambda bits: B.call(boolean_version(const(32, bits))),
                 lambda: B.call(boolean_version(const(elem.n, 0))), elem)


def _traced(name: str, statics: tuple[str, ...], signature, body):
    """``body`` (over Boolean Definitions) compiled and its gates traced as one circuit per binding, with ``signature``."""
    inner = CompositeDefinition(name, 1, statics, signature, body, register=False)
    made: dict = {}

    def traced(S):
        key = tuple(getattr(S, k) for k in statics)
        if key not in made:
            c = BS.compile(bind(inner, **dict(zip(statics, key))))
            params, ret = signature(S)
            widths = BL.elements(ret)
            ends = [sum(widths[:i + 1]) for i in range(len(widths))]

            def run(C, *elements):
                out = replay(c, C, [f for e in elements for f in e])
                return [out[e - w:e] for w, e in zip(widths, ends)]
            made[key] = trace(run, [t for _, t in params], ret)
        return made[key]
    return traced


def _definition(name: str, statics: tuple[str, ...], signature, body, flat=lambda S: True, conformance: str = ""):
    """``name_v1``: ``body`` traced as one circuit where ``flat(S)``, its Calls elsewhere."""
    traced = _traced(name, statics, signature, body)

    def outer(B, S, *c):
        if not flat(S):
            return body(B, S, *c)
        params, ret = signature(S)
        return emit(traced(S), [t for _, t in params], ret, B, *c)
    return CompositeDefinition(name, 1, statics, signature, outer, doc=body.__doc__ or "",
                               conformance=conformance or _CONF)


_CONF = ("exact-model-tested: fa3 read from vllm-flash-attn's FA3 sparse MLA mainloop, split epilogue, combine kernel and their "
         "SASS at hdim 64 / hdimv 512; trtllm compared with captures of TRT-LLM-gen's sparse MLA generation kernels on cc 10.3 "
         "on the bf16 and the fp8 cache, every output word equal")


def _check(S, name: str, routines=tuple(ROUTINES)) -> None:
    if S.routine not in routines or S.format not in ROUTINES[S.routine]:
        raise ValueError(f"{name}: no routine {S.routine!r} on {S.format!r} (routines: {ROUTINES}, here {routines})")


def _unread(S, name: str, **want) -> None:
    for k, v in want.items():
        if getattr(S, k) != v:
            raise ValueError(f"{name}: {k}={getattr(S, k)!r} is not read here; bind {v!r}")


# --- the key block's steps (fa3), written once over `Steps` ----------------------------------------------------------------------

def lane(c: int) -> int:
    """Key c's lane sum of an fa3 block."""
    return (c % 8) // 2


def check_block(DR: int, DV: int, NVIS: int, BN: int) -> None:
    if DR % 16 or DV % 16 or BN % 16 or not 1 <= NVIS <= BN:
        raise ValueError(f"sparse MLA block: rope_width={DR}, latent_width={DV}, tile={BN} must be multiples of 16 and 1 <= visible={NVIS} <= BN")


def scores(st: Steps, S, step, q, kv, m_prev=None, l_prev=None):
    """A block up to P: S[c] the chain over [q_rope | q_nope] . [k_pe | kv_c], the running max (guarded in the first visited
    block), P = ex2(s * scale - max * scale), the four lane sums, bf16(P) and, past the first block, the rescale."""
    B, DR, DV, NVIS, FIRST = st.B, S.rope_width, S.latent_width, S.visible, S.first
    KW = DR + DV
    s = [B.call(step, q, Coll(Array(KW, st.elem), concat([kv[c][DV:KW].refs, kv[c][0:DV].refs]))) for c in range(NVIS)]
    bmax = s[0]
    for c in range(1, NVIS):
        bmax = st.max(bmax, s[c])
    m_new = bmax if FIRST else st.max(m_prev, bmax)
    m_use = st.guard(m_new) if FIRST else m_new
    scale_log2 = st.word(scale_log2_bits(S.scale))
    rescale = None if FIRST else st.ex2(st.mul(st.sub(m_prev, m_use), scale_log2))
    max_scaled = st.mul(m_use, scale_log2)
    p = [st.ex2(st.fmasub(s[c], scale_log2, max_scaled)) for c in range(NVIS)]
    lanes = []
    for ln in range(4):
        cols = [c for c in range(NVIS) if lane(c) == ln]
        first = p[cols[0]] if cols else st.word(0)
        acc = first if FIRST else st.fma(rescale, l_prev[ln], first)
        for c in cols[1:]:
            acc = st.add(acc, p[c])
        lanes.append(acc)
    return m_new, lanes, [st.cvt(x) for x in p], rescale


def values(st: Steps, S, DOT, p, rows, rescale=None, o_prev=None, g: int | None = None, every_step: bool = False, k: int = 16,
           visible_only: bool = False):
    """P V on columns of O: each column of the O before times the rescale (zero in a first block), then += P kv_c over BN / k
    ascending k-steps (``step``).  ``rows`` is the block's BN rows whole, or with ``g`` the keys' kv_c on ``g`` columns;
    with ``visible_only`` its visible rows only, the rest the zero word (`padded`'s rows).  fa3 skips a k-step of masked keys
    alone; ``every_step`` (trtllm) issues it."""
    B, NVIS, FIRST, BN, L = st.B, S.visible, S.first, S.tile, st.elem.leaves
    KW, g = (S.rope_width + S.latent_width, S.latent_width) if g is None else (g, g)
    o = [st.word(0) for _ in range(g)] if FIRST else [st.mul(o_prev[d], rescale) for d in range(g)]
    for ks in range(BN // k):
        k0 = k * ks
        if k0 >= NVIS and not every_step:
            break  # all-masked k-step: P = 0 exactly, no accumulator change
        prow = Coll(Array(k, st.elem), concat([(p[k0 + j] if k0 + j < NVIS else st.zero()).refs for j in range(k)]))
        n = max(0, min(k, NVIS - k0)) if visible_only else k
        # a view of the visible rows and the zero word past them: a view across `padded`'s concatenation is a ref a leaf
        vt = Coll(Array(g, Array(k, st.elem)), concat([x for d in range(g) for x in
                                                       ([strided_view(rows, ((k0 * KW) + d) * L, L, KW * L, 1, n * L)] if n else [])
                                                       + ([st.zero().refs] * (k - n) if n < k else [])]))
        o = list(B.batch(DOT, array_of(o), prow, vt, axes=(0, None, 0)))
    return o


def padded(st: Steps, rows, nvis: int, BN: int, KW: int):
    """A block's ``nvis`` key rows as the BN rows the kernel loads, the rest zero (masked, never read; zero P times zero V)."""
    if nvis == BN:
        return rows
    row = Coll(Array(KW, st.elem), concat([st.zero().refs] * KW))
    return Coll(Array(BN, Array(KW, st.elem)), concat([rows.refs] + [row.refs] * (BN - nvis)))


def _query(st: Steps, KW: int, q_nope, q_rope):
    return Coll(Array(KW, st.elem), concat([q_rope.refs, q_nope.refs]))


def visits(T: int, BN: int) -> list[tuple[int, int]]:
    """A head's key blocks over its T keys in fa3's order, last to first: each one's keys [lo, hi)."""
    if T < 1:
        raise ValueError(f"sparse MLA: keys={T} selected keys")
    return [(b * BN, min(T, (b + 1) * BN)) for b in range((T + BN - 1) // BN - 1, -1, -1)]


def split_blocks(T: int, NS: int, BN: int) -> list[tuple[int, int]]:
    """fa3's non-empty splits of T keys in NS: [b0, b1) block ranges in split order."""
    nb = -(-T // BN)
    per = -(-nb // NS)
    return [(s * per, min((s + 1) * per, nb)) for s in range(NS) if s * per < nb]


def cta_tiles(T: int, NS: int, BN: int) -> list[tuple[int, int]]:
    """trtllm's tile ranges [t0, t1) of a row's CTAs over its T keys, in CTA order."""
    if T < 1 or NS < 1:
        raise ValueError(f"sparse MLA: keys={T} keys over split={NS} CTAs")
    tiles = -(-T // BN)
    n = min(tiles, NS)
    per = -(-tiles // n)
    return [(min(c * per, tiles), min((c + 1) * per, tiles)) for c in range(n)]


# --- fa3: the traced key block, head and token -----------------------------------------------------------------------------------

def _state(S):
    return () if S.first else (("running_max", F32), ("lane_sums", Array(4, F32)), ("accumulator", Array(S.latent_width, F32)))


def _whole_block_type(S):
    KW = S.rope_width + S.latent_width
    return ((("query", Array(KW, BF16)), ("rows", Array(S.tile, Array(KW, BF16)))) + _state(S), Tuple(F32, Array(4, F32), Array(S.latent_width, F32)))


def _whole_block(B, S, q, rows, m_prev=None, l_prev=None, o_prev=None):
    """One fa3 key block on the head's query and its BN rows (zero-padded): `scores`, then `values` on every column."""
    check_block(S.rope_width, S.latent_width, S.visible, S.tile)
    st = fa3_steps(B)
    m_new, lanes, p, rescale = scores(st, S, bind(BG.DotBf16, K=S.rope_width + S.latent_width, DOT=S.step), q, rows, m_prev, l_prev)
    return tuple_of(m_new, array_of(lanes), array_of(values(st, S, S.step, p, rows, rescale, o_prev)))


_BLOCK_STATICS = ("rope_width", "latent_width", "visible", "first", "tile", "step", "scale")
_WholeBlock = CompositeDefinition("SparseMlaWholeBlock", 1, _BLOCK_STATICS, _whole_block_type,
                                  lambda B, S, *c: emit(_whole_block_gates(S), *_types(_whole_block_type, S), B, *c),
                                  register=False)
_whole_block_gates = _traced("SparseMlaWholeBlock", _BLOCK_STATICS, _whole_block_type, _whole_block)


def _types(signature, S):
    params, ret = signature(S)
    return [t for _, t in params], ret


def end(st: Steps, l, o):
    """An fa3 head's epilogue: bf16(o * FlashAttentionInverse((l0 + l2) + (l1 + l3)))."""
    B = st.B
    inv = B.call(_flash().FlashAttentionInverse, st.add(st.add(l[0], l[2]), st.add(l[1], l[3])))
    return B.batch(st.defs["cvt"], B.batch(st.defs["mul"], o, inv, axes=(0, None)), axes=(0,))


def partial_end(st: Steps, S, m, l, o):
    """An fa3 split's end: sum = (l0 + l2) + (l1 + l3), o * FlashAttentionInverse(sum), lse = sum != 0 ? fma(m, scale_log2 LN2,
    lg2(sum) LN2) : -inf."""
    tot = st.add(st.add(l[0], l[2]), st.add(l[1], l[3]))
    part = st.B.batch(st.defs["mul"], o, st.B.call(_flash().FlashAttentionInverse, tot), axes=(0, None))
    lse = st.sel(st.nez(tot), st.fma(m, st.word(lse_scale_bits(S.scale)), st.mul(st.lg2(tot), st.word(LN2))), st.word(NEG_INF))
    return tuple_of(part, lse)


def _butterfly(op, lanes: list, keys: list):
    """Lane 0's value after the warp butterfly of ``op`` over ``lanes``, each distinct (own, partner) pair once."""
    memo: dict = {}
    off = len(lanes) // 2
    while off:
        nxt, nk = [], []
        for i in range(off):
            k = (keys[i], keys[i + off])
            if k not in memo:
                memo[k] = op(lanes[i], lanes[i + off])
            nxt.append(memo[k])
            nk.append(k)
        lanes, keys, off = nxt, nk, off // 2
    return lanes[0]


def combine(st: Steps, S, lse, o):
    """fa3's combine of its splits: the warp max of the lse (pads -inf) guarded, scale_i = ex2((lse_i - max) LOG2E), the
    butterfly sum of 0 + scale_i, w_i = scale_i FlashAttentionInverse(sum), acc = w > 0 ? fma(w, o_s, acc) : acc from +0 in split order,
    bf16(acc); with lse also fma(lg2(sum), LN2, the unguarded max)."""
    N, DV, B = S.split, S.latent_width, st.B
    pad = st.word(NEG_INF)
    vals, keys = [lse[i] for i in range(N)] + [pad] * (WARP - N), list(range(N)) + ["pad"] * (WARP - N)
    mx = _butterfly(st.max, vals, keys)
    cur = st.guard(mx)
    log2e, zero = st.word(LOG2E), st.word(0)
    scale = [st.ex2(st.mul(st.sub(lse[i], cur), log2e)) for i in range(N)]
    pad_scale = st.add(zero, st.ex2(st.mul(st.sub(pad, cur), log2e))) if N < WARP else None
    tot = _butterfly(st.add, [st.add(zero, s) for s in scale] + [pad_scale] * (WARP - N), keys)
    inv = B.call(_flash().FlashAttentionInverse, tot)
    acc = array_of([zero] * DV)
    for s in range(N):
        w = st.mul(scale[s], inv)
        acc = B.batch(st.defs["sel"], st.gtz(w), B.batch(st.defs["fma"], w, o[s], acc, axes=(None, 0, 0)), acc, axes=(None, 0, 0))
    out = B.batch(st.defs["cvt"], acc, axes=(0,))
    if not S.lse:
        return out
    return tuple_of(out, B.call(boolean_version(W.F32FmaFtzV2), st.lg2(tot), st.word(LN2), mx))


def _fa3_head(B, S, q_nope, q_rope, rows):
    """fa3: split = 1, the key blocks last to first then the epilogue; else each split's blocks, its partial end, and the
    merge of the non-empty splits."""
    st, T, BN, KW = fa3_steps(B), S.keys, S.tile, S.rope_width + S.latent_width
    q = _query(st, KW, q_nope, q_rope)

    def chain(b0: int, b1: int):
        m = l = o = None
        for b in range(b1 - 1, b0 - 1, -1):
            lo, hi = b * BN, min(T, (b + 1) * BN)
            blk = bind(_WholeBlock, rope_width=S.rope_width, latent_width=S.latent_width, visible=hi - lo, first=b == b1 - 1, tile=BN, step=S.step, scale=S.scale)
            rb = padded(st, rows[lo:hi], hi - lo, BN, KW)
            r = B.call(blk, q, rb) if b == b1 - 1 else B.call(blk, q, rb, m, l, o)
            m, l, o = r[0], r[1], r[2]
        return m, l, o

    if S.split == 1:
        _, l, o = chain(0, -(-T // BN))
        return end(st, l, o)
    pe = bind(SparseMlaAttentionSplitEnd, latent_width=S.latent_width, columns=S.latent_width, column_block=0, lanes=4, routine="fa3", format="bf16", scale=S.scale, output_scale=None)
    lses, parts = [], []
    for b0, b1 in split_blocks(T, S.split, BN):
        e = B.call(pe, *chain(b0, b1))
        parts.append(e[0])
        lses.append(e[1])
    mg = bind(SparseMlaAttentionMerge, split=len(parts), latent_width=S.latent_width, routine="fa3", format="bf16", scale=None, lse=False)
    return B.call(mg, array_of(lses), array_of(parts))


# --- trtllm: the head's units --------------------------------------------------------------------------------------------------

def trtllm_cols(DV: int) -> int:
    """The columns of each of a trtllm head's values units."""
    return math.gcd(DV, TRTLLM_COLS)


def softmax(st: Steps, S, s, m_prev=None, l_prev=None):
    """A trtllm tile's online softmax on its NVIS visible keys' scores: masked keys -FLT_MAX, m_use = m == -FLT_MAX ? 0 : m,
    P = ex2(fma(s, scale_log2, m_use * -scale_log2)) (FTZ for each 32 keys' first eight; e4m3: the offset fma(m_use,
    -scale_log2, log2 448)), the lane sums, bf16(P) or e4m3(P), and past the first tile the correction."""
    NVIS, FIRST, BN, e4m3 = S.visible, S.first, S.tile, S.format == "e4m3"
    neg_max = st.word(NEG_MAX)
    m_new = s[0]
    for c in range(1, NVIS):
        m_new = st.max(m_new, s[c])
    if FIRST or NVIS < BN:
        m_new = st.max(m_new, neg_max)
    if not FIRST:
        m_new = st.max(m_prev, m_new)
    zero = st.word(0)
    m_use = st.sel(st.eq(m_new, neg_max), zero, m_new)
    scale = st.word(scale_log2_bits(S.scale))
    neg_scale = st.word(scale_log2_bits(S.scale) ^ 0x80000000)
    neg_ms = st.fma(m_use, neg_scale, st.word(LOG2_P_MAX)) if e4m3 else st.mul(m_use, neg_scale)
    p = [st.ex2((st.fma_ftz if (c % 32) // 8 == 0 else st.fma)(s[c], scale, neg_ms)) for c in range(NVIS)]
    corr = None if FIRST else st.ex2(st.mul(st.add(m_prev, st.sub_ftz(st.word(0x80000000), m_new)), scale))
    lanes = []
    for ln in range(WARP_LANES * BN // 32):
        keys = [32 * (ln // WARP_LANES) + 8 * j + ln % WARP_LANES for j in range(4)]
        p0 = p[keys[0]] if keys[0] < NVIS else zero
        acc = p0 if FIRST else st.fma(corr, l_prev[ln], p0)
        for k in keys[1:]:
            if k < NVIS:
                acc = st.add(acc, p[k])
        lanes.append(acc)
    pq = [st.e4m3(x) if e4m3 else st.cvt(x) for x in p]
    return tuple_of(m_new, array_of(lanes), array_of(pq), *(() if FIRST else (corr,)))


def lane_sum(st: Steps, l):
    """A trtllm CTA's sum of its lanes: each warp's ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)), the warps in order."""
    if len(l) == 1:
        return l[0]
    tot = None
    for w in range(len(l) // WARP_LANES):
        v = [l[WARP_LANES * w + i] for i in range(WARP_LANES)]
        part = st.add(st.add(st.add(v[0], v[4]), st.add(v[2], v[6])), st.add(st.add(v[1], v[5]), st.add(v[3], v[7])))
        tot = part if tot is None else st.add(tot, part)
    return tot


def _scaled(st: Steps, o, f):
    return st.B.batch(st.defs["cvt"], st.B.batch(st.defs["mul"], o, f, axes=(0, None)), axes=(0,))


def merge(st: Steps, S, m, l, o):
    """trtllm's merge of a row's CTAs in CTA order from (-FLT_MAX, +0, +0): m' = max(m_i, m), a = ex2((m - m') scale),
    b = ex2((m_i - m') scale), l = fma(a, l, l_i b), acc = fma(o_i, b, acc a); a pad past a multiple of four adds the last
    O at weight +0; bf16(acc rcp(l)), e4m3: bf16(acc ftz(rcp(l) 448))."""
    B, N, DV = st.B, S.split, S.latent_width
    scale, zero = st.word(scale_log2_bits(S.scale)), st.word(0)
    mr, lr, acc = st.word(NEG_MAX), zero, array_of([zero] * DV)
    for i in range(N):
        m_new = st.max(m[i], mr)
        a = st.ex2(st.mul_ftz(st.sub_ftz(mr, m_new), scale))
        b = st.ex2(st.mul_ftz(st.sub_ftz(m[i], m_new), scale))
        lr = st.fma_ftz(a, lr, st.mul_ftz(l[i], b))
        acc = B.batch(st.defs["fma"], B.batch(st.defs["widen"], o[i], axes=(0,)), b,
                      B.batch(st.defs["mul"], acc, a, axes=(0, None)), axes=(0, None, 0))
        mr = m_new
    if N % 4:
        last = B.batch(st.defs["widen"], o[N - 1], axes=(0,))
        for _ in range(4 - N % 4):
            acc = B.batch(st.defs["fma"], last, zero, acc, axes=(0, None, 0))
    inv = st.rcp(lr)
    if S.format == "e4m3":
        inv = st.mul_ftz(inv, st.word(P_MAX))
    return _scaled(st, acc, inv)


def _trtllm_head(B, S, q_nope, q_rope, rows):
    """trtllm: each CTA's tiles (`cta_tiles`), each its scores units of at most `SCORE_KEYS` keys, its softmax and its values
    units on each column block; on each column block, at split = 1 the end, else each CTA's partial end and the merge."""
    st = trtllm_steps(B, S.format)
    T, NS, DR, DV, BN = S.keys, S.split, S.rope_width, S.latent_width, S.tile
    G, NL, ctas = trtllm_cols(DV), WARP_LANES * BN // 32, cta_tiles(T, NS, BN)
    nb, fmt, osc = DV // G, S.format, S.output_scale
    unit = dict(routine="trtllm", format=fmt)

    def run(t0: int, t1: int):
        m = l = None
        o: list = [None] * nb
        for t in range(t0, t1):
            lo, hi = t * BN, min(T, (t + 1) * BN)
            first = t == t0
            s = []
            for k in range(lo, hi, SCORE_KEYS):
                nk = min(hi, k + SCORE_KEYS) - k
                s += list(B.call(bind(SparseMlaAttentionTileScores, rope_width=DR, latent_width=DV, keys=nk, step=S.step, format=fmt), q_nope, q_rope, rows[k:k + nk]))
            sm = bind(SparseMlaAttentionTileSoftmax, visible=hi - lo, first=first, tile=BN, scale=S.scale, format=fmt)
            r = B.call(sm, array_of(s)) if first else B.call(sm, array_of(s), m, l)
            m, l, p = r[0], r[1], r[2]
            for c in range(nb):
                vals = bind(SparseMlaAttentionValues, visible=hi - lo, first=first, tile=BN, step=S.step, columns=G, column_block=c, **unit)
                cols = Coll(Array(hi - lo, Array(G, st.elem)), concat([rows[k][c * G:(c + 1) * G].refs for k in range(lo, hi)]))
                o[c] = B.call(vals, p, cols) if first else B.call(vals, p, cols, r[3], o[c])
        return m, l, o

    def out(parts):
        return Coll(Array(DV, BF16), concat([x.refs for x in parts]))

    if NS == 1:
        _, l, o = run(*ctas[0])
        e = bind(SparseMlaAttentionEnd, latent_width=G, lanes=NL, output_scale=osc, **unit)
        return out([B.call(e, l, o[c]) for c in range(nb)])
    ms, ls, os = [], [[] for _ in range(nb)], [[] for _ in range(nb)]
    pe = bind(SparseMlaAttentionSplitEnd, latent_width=G, columns=G, column_block=0, lanes=NL, scale=None, output_scale=osc, **unit)
    for t0, t1 in ctas:
        if t0 == t1:  # a CTA past the row's tiles: (-FLT_MAX, +0, +0)
            ms.append(st.word(NEG_MAX))
            z16 = B.call(boolean_version(const(16, 0)))
            for c in range(nb):
                ls[c].append(st.word(0))
                os[c].append(array_of([z16] * G))
            continue
        m, l, o = run(t0, t1)
        ms.append(m)
        for c in range(nb):
            e = B.call(pe, l, o[c])
            ls[c].append(e[0])
            os[c].append(e[1])
    mg = bind(SparseMlaAttentionMerge, split=len(ctas), latent_width=G, scale=S.scale, lse=False, **unit)
    return out([B.call(mg, array_of(ms), array_of(ls[c]), array_of(os[c])) for c in range(nb)])


# --- the operation -------------------------------------------------------------------------------------------------------------

_HEAD_STATICS = ("keys", "rope_width", "latent_width", "tile", "step", "routine", "format", "split", "scale", "output_scale")


def _check_head(S, name: str) -> None:
    _check(S, name)
    if S.keys < 1 or S.split < 1 or (S.routine == "fa3" and S.split > WARP):
        raise ValueError(f"{name}: keys={S.keys} keys in split={S.split} split (fa3: at most {WARP})")
    _unread(S, name, **({} if (S.routine, S.format) == ("trtllm", "e4m3") else {"output_scale": None}))


def _head_type(S):
    _check_head(S, "SparseMlaAttentionHead")
    e = _ELEM[S.format]
    return ((("query_latent", Array(S.latent_width, e)), ("query_rope", Array(S.rope_width, e)), ("rows", Array(S.keys, Array(S.rope_width + S.latent_width, e)))),
            Array(S.latent_width, BF16))


def _head(B, S, q_nope, q_rope, rows):
    """One head over its row's T selected key rows: fa3's chains and merge, or trtllm's CTAs and merge."""
    return (_fa3_head if S.routine == "fa3" else _trtllm_head)(B, S, q_nope, q_rope, rows)


SparseMlaAttentionHead = _definition("SparseMlaAttentionHead", _HEAD_STATICS, _head_type, _head, lambda S: S.routine == "fa3")


def _type(S):
    _check_head(S, "SparseMlaAttention")
    e = _ELEM[S.format]
    return ((("query_latent", Array(S.heads, Array(S.latent_width, e))), ("query_rope", Array(S.heads, Array(S.rope_width, e))),
             ("rows", Array(S.keys, Array(S.rope_width + S.latent_width, e)))), Array(S.heads, Array(S.latent_width, BF16)))


def _token(B, S, q_nope, q_rope, rows):
    """One query token's NH heads over the same T selected rows: head h `SparseMlaAttentionHead_v1` on q_nope[h], q_rope[h]."""
    hd = bind(SparseMlaAttentionHead, **{k: getattr(S, k) for k in _HEAD_STATICS})
    return B.batch(hd, q_nope, q_rope, rows, axes=(0, 0, None))


SparseMlaAttention = _definition("SparseMlaAttention", ("keys", "heads") + _HEAD_STATICS[1:], _type, _token,
                                 lambda S: S.routine == "fa3")


# --- the units: fa3's key block, its cut at P and the key rows' writers --------------------------------------------------------------

def _rows_live(S, params):
    return params + (("live", LIVE_WORD),) if S.live else params


def _key_block_type(S):
    check_block(S.rope_width, S.latent_width, S.visible, S.tile)
    if S.visible != S.tile and not S.first:
        raise ValueError(f"SparseMlaAttentionBlock: visible={S.visible} keys of tile={S.tile}, and only the first visited block is partial")
    params = (("query_latent", Array(S.latent_width, BF16)), ("query_rope", Array(S.rope_width, BF16)), ("rows", Array(S.visible, Array(S.rope_width + S.latent_width, BF16))))
    return _rows_live(S, params + _state(S)), Tuple(F32, Array(4, F32), Array(S.latent_width, F32))


def _live_words(B, select, zero, live, out):
    """``out`` word for word where bit 0 of ``live`` is 1, ``zero``'s words where it is 0."""
    live = Coll(BIT, live.refs.slice(0, 1))
    if out.type == zero.type:
        return B.call(select, live, out, zero)
    n = out.type.leaves // zero.type.leaves
    return B.batch(select, live, Coll(Array(n, zero.type), out.refs), zero, axes=(None, 0, None)).reshape(out.type)


def _dot_row(B, c: Bits, DOT, a: Coll, b: Coll, bd: Coll, acc: Coll | None, n: int, axis: int) -> Coll:
    """One `SparseMlaAttentionStep_v1` per member of a row of ``n`` that shares the 16 words ``a`` (their own gates once): member j's
    words of ``b`` and their own gates ``bd`` along ``axis``, from ``acc`` (None: +0)."""
    acc = c.zeros(Array(n, F32)) if acc is None else acc
    own_a = bind(_flash().FlashAttentionStepShared, step=_instruction(DOT), width=16, accumulate=True)
    return B.batch(bind(SparseMlaAttentionStep, step=DOT), a, b, acc, B.call(own_a, a), bd, axes=(None, axis, 0, None, axis))


def _words(c: Coll, elem, rows: int, n: int, at: int, stride: int) -> Coll:
    """Elements [at, at + n) of each of ``rows`` rows of ``stride`` elements of ``c``."""
    L = elem.leaves
    return Coll(Array(rows, Array(n, elem)), strided_view(c, L * at, L * n, L * stride, 1, L * n * rows))


def _key_block(B, S, q_nope, q_rope, rows, *rest):
    """One fa3 key block of a head's chain on the head's operands, as Calls: S[c] and P V by rows of `SparseMlaAttentionStep_v1`
    (the query's 16 words of a step decoded once for the NVIS keys, bf16(P)'s once for the DV columns, each key word once
    for the block), a partial P V step by a row of `FlashAttentionStep_v1`, and the online softmax, guarded only in the first visited
    block.  live: that block, then each output word selected by bit 0 of ``live``, the last parameter."""
    if S.live:
        *state, live = rest
        r = B.call(bind(SparseMlaAttentionBlock, **{k: getattr(S, k) for k in _BLOCK_STATICS}, live=False), q_nope, q_rope, rows, *state)
        zero = Bits(B).zeros(F32)
        return tuple_of(*(_live_words(B, BSC.SelectF32, zero, live, r[i]) for i in range(3)))
    m_prev, l_prev, o_prev = rest if rest else (None, None, None)
    DR, DV, NVIS, FIRST, DOT = S.rope_width, S.latent_width, S.visible, S.first, S.step
    c, KW = Bits(B), DR + DV
    kd = B.batch(bind(SparseMlaAttentionStepKey, step=DOT), Coll(Array(NVIS * KW, BF16), rows.refs), axes=(0,))
    D = kd.type.elem

    def words(n: int, per_row: int, at: int) -> tuple[Coll, Coll]:
        return (Coll(Array(n, Array(per_row, BF16)), strided_view(rows, 16 * at, 16 * per_row, 16 * KW, 1, 16 * per_row * n)),
                Coll(Array(n, Array(per_row, D)), strided_view(kd, D.leaves * at, D.leaves * per_row, D.leaves * KW, 1,
                                                               D.leaves * per_row * n)))

    q = Coll(Array(KW, BF16), concat([q_rope.refs, q_nope.refs]))
    sc = None
    for t in range(KW // 16):
        sc = _dot_row(B, c, DOT, q[16 * t:16 * t + 16], *words(NVIS, 16, DV + 16 * t if 16 * t < DR else 16 * t - DR), sc, NVIS, 0)
    m_new, lanes, p, rescale = _online_softmax(B, c, NVIS, FIRST, sc, m_prev, l_prev, scale_log2_bits(S.scale))
    o = None if FIRST else _scale_row(B, o_prev, rescale)
    for k0 in range(0, NVIS, 16):
        nv = min(16, NVIS - k0)
        prow = Coll(Array(nv, BF16), concat([x.refs for x in p[k0:k0 + nv]]))
        v, vd = words(nv, DV, k0 * KW)
        if nv == 16:
            o = _dot_row(B, c, DOT, prow, v, vd, o, DV, 1)
        else:
            v = Coll(Array(16, Array(DV, BF16)), concat([v.refs, c.zeros(Array(16 - nv, Array(DV, BF16))).refs]))
            o = _step_row(B, DOT, prow, v, o, axis=1)
    return tuple_of(m_new, array_of(lanes), o)


SparseMlaAttentionBlock = CompositeDefinition("SparseMlaAttentionBlock", 1, _BLOCK_STATICS + ("live",), _key_block_type, _key_block,
                                        doc=_key_block.__doc__, conformance=_CONF)


def key_blocks(DR: int, DV: int, G: int) -> int:
    """How many column blocks of G columns a key row [kv_c | k_pe] is: one when G is the row, refused unless G divides both
    parts otherwise."""
    if G == DV + DR:
        return 1
    if G < 1 or DV % G or DR % G:
        raise ValueError(f"key rows of DV + DR = {DV} + {DR} columns are not whole column blocks of columns={G}")
    return (DV + DR) // G


def _scores_softmax_type(S):
    check_block(S.rope_width, S.latent_width, S.visible, S.tile)
    if S.visible != S.tile and not S.first:
        raise ValueError(f"SparseMlaAttentionBlockScores: visible={S.visible} keys of tile={S.tile}, and only the first visited block is partial")
    blocks = tuple((f"rows{c}", Array(S.visible, Array(S.columns, BF16))) for c in range(key_blocks(S.rope_width, S.latent_width, S.columns)))
    state = () if S.first else (("running_max", F32), ("lane_sums", Array(4, F32)))
    return ((("query_latent", Array(S.latent_width, BF16)), ("query_rope", Array(S.rope_width, BF16))) + blocks + state,
            Tuple(F32, Array(4, F32), Array(S.visible, BF16), *(() if S.first else (F32,))))


def _scores_softmax(B, S, q_nope, q_rope, *rest):
    """`SparseMlaAttentionBlock_v1` up to P, its key rows in column blocks of G (``rows<c>``, columns [c G, (c + 1) G) of
    [kv_c | k_pe]; G = DR + DV: the rows whole): each key word's own gates once, S[c] by rows of `SparseMlaAttentionStep_v1`, the
    online softmax.  (m, lanes, bf16(P), and past the first block the rescale every column of O takes.)"""
    DR, DV, NVIS, FIRST, DOT = S.rope_width, S.latent_width, S.visible, S.first, S.step
    n = key_blocks(DR, DV, S.columns)
    cols, (m_prev, l_prev) = rest[:n], (rest[n:] if not FIRST else (None, None))
    c, KW = Bits(B), DR + DV
    if S.columns % 16:
        cols = (Coll(Array(NVIS, Array(KW, BF16)), concat([b[k].refs for k in range(NVIS) for b in cols])),)
    G = KW // len(cols)
    kd = [B.batch(bind(SparseMlaAttentionStepKey, step=DOT), Coll(Array(NVIS * G, BF16), kv.refs), axes=(0,)) for kv in cols]
    q = Coll(Array(KW, BF16), concat([q_rope.refs, q_nope.refs]))
    sc = None
    for t in range(KW // 16):
        at = DV + 16 * t if 16 * t < DR else 16 * t - DR
        b, at = divmod(at, G)
        sc = _dot_row(B, c, DOT, q[16 * t:16 * t + 16], _words(cols[b], BF16, NVIS, 16, at, G),
                      _words(kd[b], kd[b].type.elem, NVIS, 16, at, G), sc, NVIS, 0)
    m_new, lanes, p, rescale = _online_softmax(B, c, NVIS, FIRST, sc, m_prev, l_prev, scale_log2_bits(S.scale))
    return tuple_of(m_new, array_of(lanes), array_of(p), *(() if FIRST else (rescale,)))


SparseMlaAttentionBlockScores = CompositeDefinition("SparseMlaAttentionBlockScores", 1, _BLOCK_STATICS + ("columns",), _scores_softmax_type,
                                             _scores_softmax, doc=_scores_softmax.__doc__, conformance=_CONF)


def _key_rows_type(S):
    if S.visible < 1 or S.columns < 1 or S.column_block < 0:
        raise ValueError(f"SparseMlaAttentionKeyRows: visible={S.visible} and columns={S.columns} must be >= 1 and column_block={S.column_block} >= 0")
    return _rows_live(S, (("rows", Array(S.visible, Array(S.columns, BF16))),)), Array(S.visible, Array(S.columns, BF16))


def _key_rows(B, S, rows, live=None):
    """Column block C of W columns of a key block's NVIS rows, returned as given (each bit XORed with one constant 0, so
    each returned bit is a gate of its own): the one writer of those columns, which every head's units read.  live: each
    word selected by bit 0 of ``live``."""
    if S.live:
        r = B.call(bind(SparseMlaAttentionKeyRows, visible=S.visible, columns=S.columns, column_block=S.column_block, live=False), rows)
        return _live_words(B, BSC.SelectBf16, Bits(B).zeros(BF16), live, r)
    n = 16 * S.visible * S.columns
    zero = B.call(BL.constant(0))
    pairs = Coll(Array(2, Array(n, BIT)), concat([rows.refs, broadcast(*zero.refs[0], n)]))
    return B.batch(BL.XOR, pairs, axes=(1,)).reshape(Array(S.visible, Array(S.columns, BF16)))


SparseMlaAttentionKeyRows = CompositeDefinition("SparseMlaAttentionKeyRows", 1, ("visible", "columns", "column_block", "live"), _key_rows_type, _key_rows,
                                       doc=_key_rows.__doc__, conformance=_CONF)


# --- the units both kernels have: values, ends and the merge -------------------------------------------------------------------

_VALUES_STATICS = ("visible", "first", "tile", "step", "columns", "column_block", "routine", "format")


def _values_type(S):
    _check(S, "SparseMlaAttentionValues")
    k = 32 if S.format == "e4m3" else 16
    if S.tile % k or not 1 <= S.visible <= S.tile or S.columns < 1 or S.column_block < 0:
        raise ValueError(f"SparseMlaAttentionValues: tile={S.tile} must be a multiple of {k}, 1 <= visible={S.visible} <= BN, columns={S.columns} >= 1 and "
                         f"C={S.column_block} >= 0")
    if S.routine == "fa3" and S.visible != S.tile and not S.first:
        raise ValueError(f"SparseMlaAttentionValues: visible={S.visible} keys of tile={S.tile}, and only fa3's first visited block is partial")
    e = _ELEM[S.format]
    state = () if S.first else (("rescale", F32), ("accumulator", Array(S.columns, F32)))
    return ((("probabilities", Array(S.visible, e)), ("rows", Array(S.visible, Array(S.columns, e)))) + state, Array(S.columns, F32))


def _values(B, S, p, rows, rescale=None, o_prev=None):
    """G columns of a block's O, column block C: those columns of the O before times the rescale (zero in a first block),
    then += P kv_c over the block's k-steps on those columns of its keys.  fa3: rows of `SparseMlaAttentionStep_v1` sharing P's 16
    words, a partial step a row of `FlashAttentionStep_v1` over zero rows; trtllm: every k16 (e4m3: k32) step issued."""
    if S.routine == "trtllm":
        st = trtllm_steps(B, S.format)
        if S.visible < S.tile:
            st.zero()  # made where `padded` makes it, before the block's other nodes
        return array_of(values(st, S, S.step, p, rows, rescale, o_prev, S.columns, every_step=True,
                               k=32 if S.format == "e4m3" else 16, visible_only=True))
    NVIS, DOT, G = S.visible, S.step, S.columns
    c, whole = Bits(B), NVIS - NVIS % 16
    if whole:
        kd = B.batch(bind(SparseMlaAttentionStepKey, step=DOT), Coll(Array(whole * G, BF16), _words(rows, BF16, whole, G, 0, G).refs),
                     axes=(0,))
    o = None if S.first else _scale_row(B, o_prev, rescale)
    for k0 in range(0, NVIS, 16):
        nv = min(16, NVIS - k0)
        v = _words(rows, BF16, nv, G, k0 * G, G)
        if nv == 16:
            o = _dot_row(B, c, DOT, p[k0:k0 + 16], v, _words(kd, kd.type.elem, 16, G, k0 * G, G), o, G, 1)
        else:
            v = Coll(Array(16, Array(G, BF16)), concat([v.refs, c.zeros(Array(16 - nv, Array(G, BF16))).refs]))
            o = _step_row(B, DOT, p[k0:k0 + nv], v, o, axis=1)
    return o


SparseMlaAttentionValues = CompositeDefinition("SparseMlaAttentionValues", 1, _VALUES_STATICS, _values_type, _values, doc=_values.__doc__,
                                      conformance=_CONF)


def _lanes(S, name: str) -> None:
    if S.routine == "fa3" and S.lanes != 4 or S.routine == "trtllm" and (S.lanes < 1 or S.lanes % WARP_LANES and S.lanes != 1):
        raise ValueError(f"{name}: lanes={S.lanes} (fa3: 4; trtllm: a multiple of {WARP_LANES}, or 1)")


def _end_type(S):
    _check(S, "SparseMlaAttentionEnd")
    _lanes(S, "SparseMlaAttentionEnd")
    _unread(S, "SparseMlaAttentionEnd", **({} if S.format == "e4m3" else {"output_scale": None}))
    return (("lane_sums", Array(S.lanes, F32)), ("accumulator", Array(S.latent_width, F32))), Array(S.latent_width, BF16)


def _end(B, S, l, o):
    """A head's epilogue on its last state's lanes and O: fa3 bf16(o FlashAttentionInverse((l0 + l2) + (l1 + l3))); trtllm
    bf16(o rcp(`lane_sum`)), e4m3 bf16(o ftz(rcp(`lane_sum`) output_scale))."""
    if S.routine == "fa3":
        return end(fa3_steps(B), l, o)
    st = trtllm_steps(B)
    inv = st.rcp(lane_sum(st, l))
    return _scaled(st, o, st.mul_ftz(inv, st.word(f32_bits(S.output_scale))) if S.format == "e4m3" else inv)


SparseMlaAttentionEnd = _definition("SparseMlaAttentionEnd", ("latent_width", "lanes", "routine", "format", "output_scale"), _end_type, _end,
                           lambda S: S.routine == "fa3")


def _partial_end_type(S):
    _check(S, "SparseMlaAttentionSplitEnd")
    _lanes(S, "SparseMlaAttentionSplitEnd")
    if S.columns < 1 or S.latent_width % S.columns or not 0 <= S.column_block < S.latent_width // S.columns:
        raise ValueError(f"SparseMlaAttentionSplitEnd: columns [{S.column_block}·{S.columns}, {S.column_block + 1}·{S.columns}) are not a block of latent_width={S.latent_width}")
    if S.routine == "fa3":
        _unread(S, "SparseMlaAttentionSplitEnd", output_scale=None)
        return ((("running_max", F32), ("lane_sums", Array(4, F32)), ("accumulator", Array(S.latent_width, F32))), Tuple(Array(S.columns, F32), F32))
    _unread(S, "SparseMlaAttentionSplitEnd", columns=S.latent_width, column_block=0, scale=None, **({} if S.format == "e4m3" else {"output_scale": None}))
    return (("lane_sums", Array(S.lanes, F32)), ("accumulator", Array(S.latent_width, F32))), Tuple(F32, Array(S.latent_width, BF16))


def _partial_end(B, S, *a):
    """A split's end, what the merge reads: fa3 columns [C G, (C + 1) G) of o FlashAttentionInverse(sum) and the split's lse (`partial_end`);
    trtllm a CTA's `lane_sum` and bf16(o), e4m3 bf16(o ftz(rcp(448) output_scale))."""
    if S.routine == "fa3":
        m, l, o = a
        return partial_end(fa3_steps(B), S, m, l, o[S.column_block * S.columns:(S.column_block + 1) * S.columns])
    l, o = a
    st = trtllm_steps(B)
    if S.format == "e4m3":
        return tuple_of(lane_sum(st, l), _scaled(st, o, st.mul_ftz(st.rcp(st.word(P_MAX)), st.word(f32_bits(S.output_scale)))))
    return tuple_of(lane_sum(st, l), B.batch(st.defs["cvt"], o, axes=(0,)))


SparseMlaAttentionSplitEnd = _definition("SparseMlaAttentionSplitEnd", ("latent_width", "columns", "column_block", "lanes", "routine", "format", "scale", "output_scale"),
                                  _partial_end_type, _partial_end, lambda S: S.routine == "fa3")


def _merge_type(S):
    _check(S, "SparseMlaAttentionMerge")
    if not 1 <= S.split <= (WARP if S.routine == "fa3" else 1 << 16):
        raise ValueError(f"SparseMlaAttentionMerge: split={S.split} split (fa3's warp holds 1 to {WARP})")
    if S.routine == "fa3":
        _unread(S, "SparseMlaAttentionMerge", scale=None)
        ret = Tuple(Array(S.latent_width, BF16), F32) if S.lse else Array(S.latent_width, BF16)
        return (("lse", Array(S.split, F32)), ("partial", Array(S.split, Array(S.latent_width, F32)))), ret
    _unread(S, "SparseMlaAttentionMerge", lse=False)
    return ((("running_max", Array(S.split, F32)), ("lane_sum", Array(S.split, F32)), ("partial", Array(S.split, Array(S.latent_width, BF16)))),
            Array(S.latent_width, BF16))


def _merge(B, S, *a):
    """A head's splits merged: fa3's combine kernel on each split's (lse, o) (`combine`; lse: with the row's lse), or
    trtllm's merge of its CTAs' (m, l, bf16 o) in CTA order (`merge`)."""
    return combine(fa3_steps(B), S, *a) if S.routine == "fa3" else merge(trtllm_steps(B, S.format), S, *a)


SparseMlaAttentionMerge = _definition("SparseMlaAttentionMerge", ("split", "latent_width", "routine", "format", "scale", "lse"), _merge_type, _merge,
                             lambda S: S.routine == "fa3" and not S.lse)


# --- trtllm's scores and softmax -------------------------------------------------------------------------------------------------

def _scores_type(S):
    if S.format not in ROUTINES["trtllm"]:
        raise ValueError(f"SparseMlaAttentionTileScores: no format {S.format!r}")
    k = 32 if S.format == "e4m3" else 16
    if (S.rope_width + S.latent_width) % k or S.rope_width % 16 or S.latent_width % 16 or S.keys < 1:
        raise ValueError(f"SparseMlaAttentionTileScores: rope_width={S.rope_width}, latent_width={S.latent_width} (DR + DV a multiple of {k}) and keys={S.keys} >= 1")
    e = _ELEM[S.format]
    return ((("query_latent", Array(S.latent_width, e)), ("query_rope", Array(S.rope_width, e)), ("rows", Array(S.keys, Array(S.rope_width + S.latent_width, e)))),
            Array(S.keys, F32))


def _scores(B, S, q_nope, q_rope, rows):
    """trtllm's scores of NK keys: each the chain over [q_nope | q_rope] . [kv_c | k_pe] from +0, bf16 k16 steps
    (`DotBf16{K = DV + DR}`) or e4m3 k32 steps of ``step``."""
    KW = S.rope_width + S.latent_width
    if S.format == "bf16":
        q = Coll(Array(KW, BF16), concat([q_nope.refs, q_rope.refs]))
        step = bind(BG.DotBf16, K=KW, DOT=S.step)
        return array_of([B.call(step, q, rows[c]) for c in range(S.keys)])
    q = Coll(Array(KW, E4M3), concat([q_nope.refs, q_rope.refs]))
    zero, out = trtllm_steps(B).word(0), []
    for c in range(S.keys):
        acc = zero
        for s in range(KW // 32):
            acc = B.call(S.step, acc, q[32 * s:32 * s + 32], rows[c][32 * s:32 * s + 32])
        out.append(acc)
    return array_of(out)


SparseMlaAttentionTileScores = CompositeDefinition("SparseMlaAttentionTileScores", 1, ("rope_width", "latent_width", "keys", "step", "format"), _scores_type, _scores,
                                      doc=_scores.__doc__, conformance=_CONF)


def _softmax_type(S):
    if S.format not in ROUTINES["trtllm"] or S.tile % 32 or not 1 <= S.visible <= S.tile:
        raise ValueError(f"SparseMlaAttentionTileSoftmax: format={S.format!r}, tile={S.tile} a multiple of 32 and 1 <= visible={S.visible} <= BN")
    NL = WARP_LANES * S.tile // 32
    state = () if S.first else (("running_max", F32), ("lane_sums", Array(NL, F32)))
    return ((("scores", Array(S.visible, F32)),) + state,
            Tuple(F32, Array(NL, F32), Array(S.visible, _ELEM[S.format]), *(() if S.first else (F32,))))


def _softmax_body(B, S, s, m_prev=None, l_prev=None):
    """trtllm's tile softmax (`softmax`): (m, the BN / 4 lanes, bf16(P) or e4m3(P), and past a CTA's first tile the
    correction)."""
    return softmax(trtllm_steps(B), S, s, m_prev, l_prev)


SparseMlaAttentionTileSoftmax = CompositeDefinition("SparseMlaAttentionTileSoftmax", 1, ("visible", "first", "tile", "scale", "format"), _softmax_type,
                                       _softmax_body, doc=_softmax_body.__doc__, conformance=_CONF)


# --- the cut --------------------------------------------------------------------------------------------------------------------

def _merged(units: list[tuple[object, int]]) -> list[tuple[object, int]]:
    out: dict = {}
    for u, n in units:
        key = (u.defn.id, tuple(sorted((k, repr(v)) for k, v in u.bindings.items())))
        out.setdefault(key, [u, 0])[1] += n
    return [(u, n) for u, n in out.values()]


def chain(row, cols: int | None = None) -> list[tuple[object, int]]:
    """The units a `SparseMlaAttention_v1` (or `SparseMlaAttentionHead_v1`, one head) binding is staged as, each bound and how
    many of it.  fa3: per head each split's key blocks (`SparseMlaAttentionBlock_v1`, or with ``cols`` = G its
    `SparseMlaAttentionBlockScores_v1{columns}` and DV / G `SparseMlaAttentionValues_v1`, and the key rows' (DV + DR) / G writers once for all the
    heads), then the end on each column block, or per split the partial ends (`MERGE_COLS` columns, or G) and the merges.
    trtllm: the head's own Calls."""
    if getattr(row, "defn", None) not in (SparseMlaAttention, SparseMlaAttentionHead):
        raise ValueError(f"chain cuts a SparseMlaAttention_v1 or SparseMlaAttentionHead_v1 binding, not {row!r}")
    S = row.bindings
    NH = int(S.get("heads", 1))
    T, DR, DV, BN, NS = (int(S[k]) for k in ("keys", "rope_width", "latent_width", "tile", "split"))
    blk = {k: S[k] for k in ("rope_width", "latent_width", "tile", "step", "scale")}
    out: list[tuple[object, int]] = []
    if S["routine"] == "trtllm":
        fmt, G, NL = S["format"], trtllm_cols(DV), WARP_LANES * BN // 32
        unit = dict(routine="trtllm", format=fmt)
        ctas = cta_tiles(T, NS, BN)
        for t0, t1 in ctas:
            for t in range(t0, t1):
                lo, hi = t * BN, min(T, (t + 1) * BN)
                out += [(bind(SparseMlaAttentionTileScores, rope_width=DR, latent_width=DV, keys=min(hi, k + SCORE_KEYS) - k, step=S["step"], format=fmt), NH)
                        for k in range(lo, hi, SCORE_KEYS)]
                out.append((bind(SparseMlaAttentionTileSoftmax, visible=hi - lo, first=t == t0, tile=BN, scale=S["scale"], format=fmt), NH))
                out += [(bind(SparseMlaAttentionValues, visible=hi - lo, first=t == t0, tile=BN, step=S["step"], columns=G, column_block=c, **unit), NH)
                        for c in range(DV // G)]
            if NS > 1 and t0 < t1:
                out.append((bind(SparseMlaAttentionSplitEnd, latent_width=G, columns=G, column_block=0, lanes=NL, scale=None, output_scale=S["output_scale"],
                                 **unit), NH * (DV // G)))
        last = (bind(SparseMlaAttentionEnd, latent_width=G, lanes=NL, output_scale=S["output_scale"], **unit) if NS == 1 else
                bind(SparseMlaAttentionMerge, split=len(ctas), latent_width=G, scale=S["scale"], lse=False, **unit))
        return _merged(out + [(last, NH * (DV // G))])
    G = DV if cols is None else cols
    if G < 1 or DV % G:
        raise ValueError(f"chain: values units of {cols} columns are not latent_width={DV} columns in whole blocks")

    def units(nvis: int, first: bool, blocks: int):
        n = blocks * NH
        if cols is None:
            return [(bind(SparseMlaAttentionBlock, visible=nvis, first=first, live=False, **blk), n)]
        return [(bind(SparseMlaAttentionBlockScores, visible=nvis, first=first, columns=G, **blk), n),
                *((bind(SparseMlaAttentionValues, visible=nvis, first=first, tile=BN, step=S["step"], columns=G, column_block=c, routine="fa3", format="bf16"), n)
                  for c in range(DV // G)),
                *((bind(SparseMlaAttentionKeyRows, visible=nvis, columns=G, column_block=c, live=False), blocks) for c in range(key_blocks(DR, DV, G)))]

    split = split_blocks(T, NS, BN)
    for _b0, b1 in split:
        out += units(min(T, b1 * BN) - (b1 - 1) * BN, True, 1)
    if later := sum(b1 - b0 - 1 for b0, b1 in split):
        out += units(BN, False, later)
    if NS == 1:
        return _merged(out + [(bind(SparseMlaAttentionEnd, latent_width=G, lanes=4, routine="fa3", format="bf16", output_scale=None), NH * (DV // G))])
    E = min(MERGE_COLS, DV) if cols is None else G
    out += [(bind(SparseMlaAttentionSplitEnd, latent_width=DV if cols is None else G, columns=E, column_block=c if cols is None else 0, lanes=4, routine="fa3",
                  format="bf16", scale=S["scale"], output_scale=None), NH * len(split) * (1 if cols is None else DV // G))
            for c in range(DV // E if cols is None else 1)]
    return _merged(out + [(bind(SparseMlaAttentionMerge, split=len(split), latent_width=E, routine="fa3", format="bf16", scale=None, lse=False),
                           NH * (DV // E))])


# --- the launch rule ------------------------------------------------------------------------------------------------------------

def _fa3_static_splits(num_sm: int, max_seqlen_k: int, batch: int, heads: int, dk: int, dv: int, BN: int) -> int:
    """FA3's `get_num_splits` for a varlen decode batch of one-token rows (one KV head, PackGQA), 1 above 992 rows."""
    if batch > 992:
        return 1
    f = np.float32
    m_blocks, n_blocks = -(-heads // 64), -(-max_seqlen_k // BN)
    if f(m_blocks) >= f(0.8) * f(num_sm):
        return 1
    if n_blocks <= 4:
        return 1
    most = min(128, num_sm, n_blocks)
    eff = [f(m_blocks * ns) / f(num_sm) for ns in range(1, most + 1)]
    eff = [w / f(np.ceil(w)) for w in eff]
    best = max(eff)
    return next((ns for ns, e in enumerate(eff, 1) if float(e) >= 0.85 * float(best)), 1)


def _fa3_splits(valid: list[int], num_sm: int, bound: int, BN: int) -> list[int]:
    """FA3's per-row split counts (`prepare_varlen_num_blocks`): blocks_per_sm = ceilf(total 1.1f / num_sm), the divide
    `div.full.f32`, and ns = max(min(ceil(nblk / blocks_per_sm), bound), 1)."""
    if bound <= 1 or len(valid) > 992:
        return [1] * len(valid)
    f = np.float32
    nblk = [-(-t // BN) for t in valid]
    rcp = np.array([DivFullRcp.evaluate(f32_bits(float(num_sm)))], np.uint32).view(np.float32)[0]
    bps = int(np.ceil(f(f(f(sum(nblk)) * f(1.1)) * rcp)))
    if bps <= 0:
        raise ValueError(f"launch: {sum(nblk)} key blocks give blocks_per_sm = {bps}")
    return [max(min((n + bps - 1) // bps, bound), 1) for n in nblk]


def _trtllm_bound(batch: int, sms: int, heads: int, top_k: int, BN: int, dv: int) -> int:
    """TRT-LLM-gen's bound on a row's CTAs (`computeCtaAndClusterConfig`) for one-token rows of eight-head CTAs."""
    if heads % 8 or batch < 1:
        raise ValueError(f"launch: {heads} heads (eight a CTA) and {batch} rows")
    most = (top_k + 2 * BN - 1) // (2 * BN)

    def per_seq(y: int) -> int:
        return min(most, max(1, sms // (y * (heads // 8) * batch)))
    ns = per_seq(1)
    if ns <= 1:
        return 1
    corr = 1 if batch == 1 else 2
    total = ns * (heads // 8) * batch
    if total * corr <= sms:
        ns = per_seq(dv // (128 if total * 2 * corr <= sms else 256))
    return ns


# --- the e4m3 query ----------------------------------------------------------------------------------------------

def _check_query(S) -> None:
    if not (S.latent_width > 0 and S.rope_width > 0 and S.rope_width % 2 == 0 and S.query_scale > 0):
        raise ValueError(f"SparseMlaAttentionQuery: a positive latent_width, an even rope_width and a positive query_scale "
                         f"({S.latent_width}, {S.rope_width}, {S.query_scale})")


def _attention_query_sig(S, heads: bool):
    x, pe, out = Array(S.latent_width, BF16), Array(S.rope_width, BF16), Array(S.latent_width + S.rope_width, E4M3)
    if heads:
        x, pe, out = Array(S.heads, x), Array(S.heads, pe), Array(S.heads, out)
    return (("nope", x), ("rope", pe), ("rotary", Array(S.rope_width, BF16))), out


def _attention_query_head(B, S, nope, rope, rotary):
    """One head: inv = 1 / query_scale (div.rn); [e4m3(f32(nope_i) * inv) | e4m3(r_j * inv)], r the rotation of f32(rope)."""
    _check_query(S)
    o = IX.Ops(B)
    inv = o.div(o.word(f32_bits(1.0)), o.word(f32_bits(S.query_scale)))
    rot = IX.rotate(o, [o.cvt(rope[j]) for j in range(S.rope_width)], rotary, S.rope_width)
    words = [o.e4m3(o.mul(v, inv)) for v in [o.cvt(nope[i]) for i in range(S.latent_width)] + rot]
    return IX._row(S.latent_width + S.rope_width, words, E4M3)


SparseMlaAttentionQueryHead = CompositeDefinition(
    "SparseMlaAttentionQueryHead", 1, ("latent_width", "rope_width", "query_scale"), lambda S: _attention_query_sig(S, False),
    _attention_query_head, doc=_attention_query_head.__doc__, conformance=IX._CONF)


def _attention_query(B, S, nope, rope, rotary):
    """A token's heads: head h `SparseMlaAttentionQueryHead_v1` of nope[h], rope[h] and the token's rotary row."""
    head = bind(SparseMlaAttentionQueryHead, latent_width=S.latent_width, rope_width=S.rope_width, query_scale=S.query_scale)
    return B.batch(head, nope, rope, rotary, axes=(0, 0, None))


SparseMlaAttentionQuery = CompositeDefinition(
    "SparseMlaAttentionQuery", 1, ("heads", "latent_width", "rope_width", "query_scale"), lambda S: _attention_query_sig(S, True),
    _attention_query, doc=_attention_query.__doc__, conformance=IX._CONF)


def launch(routine: str, fmt: str, valid: list[int], sms: int, heads: int, top_k: int, rope: int, latent: int, scale: float,
           step, output_scale: float | None = None, num_splits: int = 0) -> list[dict]:
    """Each row's statics of one sparse MLA decode launch over one-token rows of ``valid`` selected keys each: ``routine`` and
    ``fmt`` the backend and cache words, ``sms`` the device's SMs, ``heads`` the heads a rank, ``top_k`` the indexer's width
    (the launch's max key count), ``rope`` and ``latent`` DR and DV, ``step`` the tensor-core step, ``output_scale`` the e4m3
    cache's k_scale, ``num_splits`` fa3's argument (0: its heuristic)."""
    if routine not in ROUTINES or fmt not in ROUTINES[routine]:
        raise ValueError(f"launch: no routine {routine!r} on {fmt!r} (routines: {ROUTINES})")
    valid = [min(int(t), top_k) for t in valid]
    if routine == "fa3":
        BN = 64
        bound = num_splits or _fa3_static_splits(sms, top_k, len(valid), heads, rope, latent, BN)
        split = _fa3_splits(valid, sms, bound, BN)
    else:
        BN = 128
        split = [_trtllm_bound(len(valid), sms, heads, top_k, BN, latent)] * len(valid)
    osc = output_scale if (routine, fmt) == ("trtllm", "e4m3") else None
    return [dict(keys=t, heads=heads, rope_width=rope, latent_width=latent, tile=BN, step=step, routine=routine, format=fmt, split=ns, scale=scale,
                 output_scale=osc) for t, ns in zip(valid, split)]
