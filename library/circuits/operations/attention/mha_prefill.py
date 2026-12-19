"""Dense multi-head attention of a prefill's query token over its row's keys, as a B300's prefill kernels compute it.

    MultiHeadAttentionPrefill_v1{routine, context, keys, heads, nope_width, rope_width, value_width, tile, step, scale, lse,
                                 rope_layout}
        rope_layout "joined":   (query: heads x (nope + rope), key: keys x heads x (nope + rope), value: keys x heads x value[,
                                mask: keys bits]) -> heads x value bf16 (lse: and heads lse f32)
        rope_layout "separate": (query_nope: heads x nope, query_rope: heads x rope, key_nope: keys x heads x nope,
                                key_rope: keys x rope, value[, mask]) -> as joined; every head reads the one key_rope
        context c:              (query..., context_key...: c keys, context_value: c x heads x value, key..., value[,
                                mask: c + keys bits]) -> heads x value bf16

Head h reads column h of the keys and values; the words are bf16. ``routine`` is the kernel: "trtllm", TRT-LLM-gen's ragged
context kernel, over the row's keys; "flash_attention_4", FA4's masked forward, over the row's keys whose ``mask`` bit is 1.
``rope_layout`` is how the query and the keys arrive: each head's no-rope and rope parts joined in one word list, or the two
parts as separate ports with one rope part a key that every head shares (the dense MHA prefill of a sparse-attention model);
a head reads [nope | rope] either way. ``context`` c is a token with c keys of context: its heads over the context (the
prefix, with lse) and over its new keys (the suffix, with lse), merged by vLLM's `merge_attn_states`; at c = 0 the prefix
is (+0, -inf). ``tile`` is the kernel's key tile, ``step`` the k16 tensor-core step of the scores and the values, ``scale``
the softmax scale.

A head is `MultiHeadAttentionPrefillHead_v1`: per tile of keys, in order, the scores (`SparseMlaDotsTrtllm_v1`'s units of 16
keys), the tile's online softmax (`MultiHeadAttentionPrefillTile_v1`) and O's update (`SparseMlaValuesTrtllm_v1{G = value}`),
then the row's end (`MultiHeadAttentionPrefillRow_v1`).

trtllm: masked keys -FLT_MAX; m the FMNMX.FTZ fold from the running max (-FLT_MAX at first); P = ex2(fma(s, scale_log2,
ftz(m * -scale_log2))), FTZ for a tile's first two keys; the tile's sum over four packed accumulators, key pair j into
accumulator j mod 4, then ((a0 + a1) + (a2 + a3)) per half and ftz(lo + hi) + 0; corr = ex2(ftz(ftz(m_prev - m) *
scale_log2)); l = fma.ftz(corr, l, tile sum). The end is bf16(O * rcp(l)), and the lse ln2 * fma.ftz(log2e, ftz(m *
ftz(scale_log2 * ln2)), lg2(ftz(l + 0))).

flash_attention_4: a key whose mask bit is 0 is -inf; m = fmaxf over the block from the running max (-inf at first), m_safe =
m == -inf ? 0 : m; P = ex2(fma(s, scale_log2, (0 - m_safe) * scale_log2)), MUFU.EX2 or, at the places `emulated` names,
`Ex2Poly3_v1`; corr = ex2(scale_log2 * (m_prev - m_safe)); the block's sum over four accumulators of 32 keys, the first
seeded (l corr / 2, l corr / 2). The end is bf16(O * (1 / l)), 0 for l zero or NaN, and the lse fma(scale, m, lg2(l) * ln2),
-inf there. The reference is `mha_prefill_reference`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.codec import descriptor_id
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import attention as AT
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as GM
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["ROPE_LAYOUTS", "ROUTINES", "MultiHeadAttentionPrefill", "MultiHeadAttentionPrefillHead",
           "MultiHeadAttentionPrefillRow", "MultiHeadAttentionPrefillTile", "emulated", "launch", "scale_log2_bits"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = Array(32, BIT)

ROUTINES = ("trtllm", "flash_attention_4")
ROPE_LAYOUTS = ("joined", "separate")
NEG_MAX, NEG_INF, LOG2E, LN2, ONE, HALF = 0xFF7FFFFF, 0xFF800000, 0x3FB8AA3B, 0x3F317218, 0x3F800000, 0x3F000000
#: trtllm: the tile's keys whose P the kernel computes with FFMA.FTZ (the rest FFMA2)
FTZ_KEYS = 2
#: the tile sum's accumulators
ACCS = 4
#: flash_attention_4: the ex2 emulation's frequency and residue, and its fragment of keys
EMU_FREQ, EMU_RES, FRAG = 14, 6, 32
#: the keys of one `SparseMlaDotsTrtllm_v1` unit
DOT_KEYS = 16


def _foreign():
    """The Boolean Definitions of the scalar routines this module reads from `operations.math`: f32 subtraction, fma rounding
    down and MUFU.LG2."""
    from operations.math import float as MF
    from operations.math import libdevice as MD

    return {"sub": bind(MF.SubtractF32, nan="gpu"), "fma_rm": bind(MF.FmaF32, routine="round_down", nan="gpu"),
            "lg2": bind(MD.SpecialFunctionLog2F32)}


_CALLEES = dict(max=AT.F32Max, ex2=MU.MufuEx2Ftz, rcp=MU.MufuRcpFtz, sel=SC.SelectF32, cvt=GM.F2fpBf16, add=EW.F32AddV4,
                mul=EW.F32MulV4, fma=EW.F32FmaV4, sub_ftz=AT.F32SubFtzV4, mul_ftz=AT.F32MulFtzV4, fma_ftz=AT.F32FmaFtzV4,
                add_ftz=AT.F32AddFtzV4, div=EW.F32DivV4, fmax=SC.F32Fmaxf, shl23=SC.F32BitsShl23, iadd=EW.I32Add,
                feq=SC.F32Eq, ieq=SC.I32Eq, bor=SC.BitOr, bnot=SC.BitNot)


class _Steps:
    """A body's callees by attribute (``st.mul(a, b)``) and its constant words, each called once."""

    def __init__(self, B):
        self.B, self._words, self._z16 = B, {}, None

    def word(self, bits: int):
        if bits not in self._words:
            self._words[bits] = self.B.call(SC.const_word(32, bits))
        return self._words[bits]

    def zero16(self):
        if self._z16 is None:
            self._z16 = self.B.call(SC.const_word(16, 0))
        return self._z16

    def __getattr__(self, name: str):
        d = _CALLEES[name] if name in _CALLEES else _foreign()[name]
        return lambda *a: self.B.call(d, *a)


_LIFTED: dict = {}


def _on_bits(word, **statics):
    """The word Definition ``word`` of another family at ``statics`` on bits: each Call the Boolean version of its
    Definition, and one that has none lifted likewise."""
    from verity.circuits.ops.boolean.versions import NoBooleanVersion, boolean_version, lift

    def callee(f):
        if BL.is_boolean(f):
            return None
        try:
            boolean_version(f)
            return None
        except NoBooleanVersion:
            if not hasattr(f, "body"):
                raise
        fid = descriptor_id(f)
        if fid not in _LIFTED:
            _LIFTED[fid] = lift(f, callee)
        return _LIFTED[fid]

    fn = bind(word, **statics)
    fid = descriptor_id(fn)
    if fid not in _LIFTED:
        _LIFTED[fid] = lift(fn, callee)
    return _LIFTED[fid]


def _dots(DR: int, DN: int, NK: int, DOT):
    from op_circuits.registry.sparse_mla_trtllm import SparseMlaDotsTrtllm

    return _on_bits(SparseMlaDotsTrtllm, DR=DR, DV=DN, NK=NK, DOT=_word(DOT))


def _values(NVIS: int, FIRST: bool, BN: int, DOT, DV: int):
    from op_circuits.registry.sparse_mla_trtllm import SparseMlaValuesTrtllm

    return _on_bits(SparseMlaValuesTrtllm, NVIS=NVIS, FIRST=FIRST, BN=BN, DOT=_word(DOT), G=DV, C=0)


def _end_trtllm(DV: int):
    from op_circuits.registry.sparse_mla_trtllm import SparseMlaEndTrtllm

    return _on_bits(SparseMlaEndTrtllm, NL=1, DV=DV)


def _merge(NH: int, DV: int):
    from op_circuits.registry.merge_attn_states import MergeAttnStates

    return _on_bits(MergeAttnStates, NH=NH, D=DV)


def _ex2_polynomial():
    from op_circuits.registry.masked_mha_fa4 import Ex2Poly3

    return _on_bits(Ex2Poly3)


def _word(dot):
    """The word Definition of the Boolean k16 step ``dot``."""
    from verity.circuits.boolean.trace import word_of

    return word_of(dot)


def scale_log2_bits(scale: float) -> int:
    """`float(softmax_scale) * M_LOG2E` in double, narrowed to f32."""
    return int(np.float32(float(np.float32(scale)) * 1.4426950408889634).view(np.uint32))


def _f32_mul_bits(a: int, b: int) -> int:
    return int((np.uint32(a).view(np.float32) * np.uint32(b).view(np.float32)).view(np.uint32))


def _ftz_bits(a: int) -> int:
    return a & 0x80000000 if a & 0x7F800000 == 0 else a


def emulated(c: int, BN: int) -> bool:
    """flash_attention_4: whether the kernel computes the ex2 of place c of a block of BN by `Ex2Poly3_v1` (else MUFU.EX2)."""
    j, k = c // FRAG, (c % FRAG) & ~1
    return j < BN // FRAG - 1 and k % EMU_FREQ >= EMU_FREQ - EMU_RES


def _check_routine(S) -> None:
    if S.routine not in ROUTINES:
        raise ValueError(f"MultiHeadAttentionPrefill: routine={S.routine!r} is none of {ROUTINES}")


# --- a tile's softmax ----------------------------------------------------------------------------------------------------------

def _tile_sum(st, p, NVIS: int):
    zero = st.word(0)
    acc = [[None, None] for _ in range(ACCS)]
    for c in range(NVIS):
        a, h = acc[(c // 2) % ACCS], c % 2
        a[h] = p[c] if a[h] is None else st.add(a[h], p[c])
    half = [[zero if a[h] is None else a[h] for a in acc] for h in range(2)]
    red = [st.add(st.add(x[0], x[1]), st.add(x[2], x[3])) for x in half]
    return st.add_ftz(zero, st.add_ftz(red[0], red[1]))


def _softmax_trtllm(st, S, s, m_prev=None, l_prev=None):
    NVIS, FIRST, BN = S.visible, S.first, S.tile
    if BN % (2 * ACCS) or not 1 <= NVIS <= BN:
        raise ValueError(f"MultiHeadAttentionPrefillTile: tile={BN} a multiple of {2 * ACCS}, 1 <= visible={NVIS} <= tile")
    m_new = s[0]
    for c in range(1, NVIS):
        m_new = st.max(m_new, s[c])
    if FIRST or NVIS < BN:
        m_new = st.max(m_new, st.word(NEG_MAX))
    if not FIRST:
        m_new = st.max(m_prev, m_new)
    scale = scale_log2_bits(S.scale)
    sc = st.word(scale)
    neg_ms = st.mul_ftz(m_new, st.word(scale ^ 0x80000000))
    p = [st.ex2((st.fma_ftz if c < FTZ_KEYS else st.fma)(s[c], sc, neg_ms)) for c in range(NVIS)]
    ts = _tile_sum(st, p, NVIS)
    pb = array_of([st.cvt(x) for x in p])
    if FIRST:
        return tuple_of(m_new, ts, pb)
    corr = st.ex2(st.mul_ftz(st.sub_ftz(m_prev, m_new), sc))
    return tuple_of(m_new, st.fma_ftz(corr, l_prev, ts), pb, corr)


def _block_sum(st, p, NVIS: int, seed):
    acc = [[seed, seed]] + [[None, None] for _ in range(ACCS - 1)]
    for c in range(NVIS):
        a, h = acc[c // FRAG], c % 2
        a[h] = p[c] if a[h] is None else st.add(a[h], p[c])
    zero = st.word(0)
    half = [[zero if a[h] is None else a[h] for a in acc] for h in range(2)]
    red = [st.add(st.add(x[0], x[1]), st.add(x[2], x[3])) for x in half]
    return st.add(red[0], red[1])


def _softmax_fa4(st, S, s, mask, m_prev=None, l_prev=None):
    NVIS, FIRST, BN = S.visible, S.first, S.tile
    if BN != ACCS * FRAG or not 1 <= NVIS <= BN:
        raise ValueError(f"MultiHeadAttentionPrefillTile: tile={BN} must be {ACCS * FRAG} and 1 <= visible={NVIS} <= BN")
    ninf = st.word(NEG_INF)
    sm = [st.sel(mask[c], s[c], ninf) for c in range(NVIS)]
    m = ninf if FIRST else m_prev
    for c in range(NVIS):
        m = st.fmax(m, sm[c])
    safe = st.sel(st.ieq(m, ninf), st.word(0), m)
    sc = st.word(scale_log2_bits(S.scale))
    minus = st.mul(st.sub(st.word(0), safe), sc)
    x = [st.fma(sm[c], sc, minus) for c in range(NVIS)]
    p = [st.B.call(_ex2_polynomial(), x[c]) if emulated(c, BN) else st.ex2(x[c]) for c in range(NVIS)]
    pb = array_of([st.cvt(v) for v in p])
    if FIRST:
        return tuple_of(m, _block_sum(st, p, NVIS, None), pb)
    corr = st.ex2(st.mul(sc, st.sub(m_prev, safe)))
    seed = st.mul(l_prev, st.mul(corr, st.word(HALF)))
    return tuple_of(m, _block_sum(st, p, NVIS, seed), pb, corr)


def _softmax_signature(S):
    _check_routine(S)
    mask = (("mask", Array(S.visible, BIT)),) if S.routine == "flash_attention_4" else ()
    state = () if S.first else (("max", F32), ("sum", F32))
    out = Tuple(F32, F32, Array(S.visible, BF16), *(() if S.first else (F32,)))
    return (("scores", Array(S.visible, F32)),) + mask + state, out


def _softmax(B, S, s, *rest):
    """A tile's online softmax on the scores of its visible keys, from the running max and sum before it or, first, the row's
    first tile, from the start: the running max, the running sum, bf16(P) of each key and, past the first, the correction
    every column of O takes."""
    st = _Steps(B)
    return _softmax_fa4(st, S, s, *rest) if S.routine == "flash_attention_4" else _softmax_trtllm(st, S, s, *rest)


MultiHeadAttentionPrefillTile = CompositeDefinition(
    "MultiHeadAttentionPrefillTile", 1, ("routine", "visible", "first", "tile", "scale"), _softmax_signature, _softmax,
    doc=_softmax.__doc__, conformance="exact-model-tested")


# --- a row's end ---------------------------------------------------------------------------------------------------------------

def _end_signature(S):
    _check_routine(S)
    out = Tuple(Array(S.value_width, BF16), F32) if S.lse else Array(S.value_width, BF16)
    return (("max", F32), ("sum", F32), ("accumulator", Array(S.value_width, F32))), out


def _end(B, S, m, l, o):
    """A row's output words from its running max, sum and O, and with lse its lse in natural-log units."""
    st = _Steps(B)
    if S.routine == "trtllm":
        out = B.call(_end_trtllm(S.value_width), array_of([l]), o)
        if not S.lse:
            return out
        scale_ln = _f32_mul_bits(_ftz_bits(scale_log2_bits(S.scale)), LN2)
        lt = st.add_ftz(l, st.word(0))
        lse = st.mul(st.fma_ftz(st.word(LOG2E), st.mul_ftz(m, st.word(scale_ln)), st.lg2(lt)), st.word(LN2))
        return tuple_of(out, lse)
    zero = st.word(0)
    bad = st.bor(st.feq(l, zero), st.bnot(st.feq(l, l)))
    inv = st.sel(bad, zero, st.div(st.word(ONE), l))
    out = B.batch(_CALLEES["cvt"], B.batch(_CALLEES["mul"], o, inv, axes=(0, None)), axes=(0,))
    if not S.lse:
        return out
    scale = int(np.float32(S.scale).view(np.uint32))
    lse = st.sel(bad, st.word(NEG_INF), st.fma(st.word(scale), m, st.mul(st.lg2(l), st.word(LN2))))
    return tuple_of(out, lse)


MultiHeadAttentionPrefillRow = CompositeDefinition(
    "MultiHeadAttentionPrefillRow", 1, ("routine", "value_width", "scale", "lse"), _end_signature, _end, doc=_end.__doc__,
    conformance="exact-model-tested")


# --- a head, a token -----------------------------------------------------------------------------------------------------------

HEAD_STATICS = ("routine", "keys", "nope_width", "rope_width", "value_width", "tile", "step", "scale", "lse")


def _head_signature(S):
    _check_routine(S)
    if S.keys < 1 or S.nope_width % 16 or S.rope_width % 16 or S.tile % 16 or S.value_width < 1:
        raise ValueError(f"MultiHeadAttentionPrefillHead: keys={S.keys} >= 1; nope_width={S.nope_width}, "
                         f"rope_width={S.rope_width} and tile={S.tile} multiples of 16")
    D = S.nope_width + S.rope_width
    mask = (("mask", Array(S.keys, BIT)),) if S.routine == "flash_attention_4" else ()
    out = Tuple(Array(S.value_width, BF16), F32) if S.lse else Array(S.value_width, BF16)
    return (("query", Array(D, BF16)), ("key", Array(S.keys, Array(D, BF16))),
            ("value", Array(S.keys, Array(S.value_width, BF16)))) + mask, out


def _head(B, S, q, k, v, mask=None):
    """One query head over the keys its row sees: each tile's scores, `MultiHeadAttentionPrefillTile_v1` and O's update, then
    `MultiHeadAttentionPrefillRow_v1`."""
    T, DN, DR, DV, BN = S.keys, S.nope_width, S.rope_width, S.value_width, S.tile
    q_nope, q_rope = q[0:DN], q[DN:DN + DR]
    m = l = o = None
    for t in range(-(-T // BN)):
        lo, hi = t * BN, min(T, (t + 1) * BN)
        first = t == 0
        s = []
        for c in range(lo, hi, DOT_KEYS):
            nk = min(hi, c + DOT_KEYS) - c
            s += list(B.call(_dots(DR, DN, nk, S.step), q_nope, q_rope, k[c:c + nk]))
        sm = bind(MultiHeadAttentionPrefillTile, routine=S.routine, visible=hi - lo, first=first, tile=BN, scale=S.scale)
        bits = () if mask is None else (mask[lo:hi],)
        r = B.call(sm, array_of(s), *bits) if first else B.call(sm, array_of(s), *bits, m, l)
        m, l = r[0], r[1]
        vals = _values(hi - lo, first, BN, S.step, DV)
        o = B.call(vals, r[2], v[lo:hi]) if first else B.call(vals, r[2], v[lo:hi], r[3], o)
    if S.routine == "trtllm" and not S.lse:
        return B.call(_end_trtllm(DV), array_of([l]), o)
    return B.call(bind(MultiHeadAttentionPrefillRow, routine=S.routine, value_width=DV, scale=S.scale, lse=S.lse), m, l, o)


MultiHeadAttentionPrefillHead = CompositeDefinition(
    "MultiHeadAttentionPrefillHead", 1, HEAD_STATICS, _head_signature, _head, doc=_head.__doc__, conformance="exact-model-tested")


def _per_head(S, n: int, key) -> list:
    """Each head's n keys as [nope | rope] words: column h of a joined key, or column h of key_nope beside the shared key_rope."""
    H, D, L = S.heads, S.nope_width + S.rope_width, BF16.leaves
    if S.rope_layout == "joined":
        return [Coll(Array(n, Array(D, BF16)), strided_view(key, h * D * L, D * L, H * D * L, 1, n * D * L)) for h in range(H)]
    nope, rope = key
    return [Coll(Array(n, Array(D, BF16)), concat([r for t in range(n) for r in (nope[t][h].refs, rope[t].refs)]))
            for h in range(H)]


def _heads(B, S, n: int, lse: bool, query, key, value, *mask):
    H, DV, L = S.heads, S.value_width, BF16.leaves
    hd = bind(MultiHeadAttentionPrefillHead, routine=S.routine, keys=n, nope_width=S.nope_width, rope_width=S.rope_width,
              value_width=DV, tile=S.tile, step=S.step, scale=S.scale, lse=lse)
    D = S.nope_width + S.rope_width
    if S.rope_layout == "joined":
        queries = [query[h] for h in range(H)]
    else:
        queries = [Coll(Array(D, BF16), concat([query[0][h].refs, query[1][h].refs])) for h in range(H)]
    outs, lses = [], []
    for h, kh in enumerate(_per_head(S, n, key)):
        vh = Coll(Array(n, Array(DV, BF16)), strided_view(value, h * DV * L, DV * L, H * DV * L, 1, n * DV * L))
        r = B.call(hd, queries[h], kh, vh, *mask)
        outs.append(r[0] if lse else r)
        if lse:
            lses.append(r[1])
    out = Coll(Array(H, Array(DV, BF16)), concat([o.refs for o in outs]))
    return (out, array_of(lses)) if lse else out


def _ports(S, prefix: str, n: int) -> tuple:
    """The ports of n keys and their values, ``prefix`` naming the context's."""
    H, DN, DR, DV = S.heads, S.nope_width, S.rope_width, S.value_width
    keys = ((f"{prefix}key", Array(n, Array(H, Array(DN + DR, BF16)))),) if S.rope_layout == "joined" else \
        ((f"{prefix}key_nope", Array(n, Array(H, Array(DN, BF16)))), (f"{prefix}key_rope", Array(n, Array(DR, BF16))))
    return keys + ((f"{prefix}value", Array(n, Array(H, Array(DV, BF16)))),)


def _signature(S):
    _check_routine(S)
    if S.rope_layout not in ROPE_LAYOUTS:
        raise ValueError(f"MultiHeadAttentionPrefill: rope_layout={S.rope_layout!r} is none of {ROPE_LAYOUTS}")
    if S.context is not None and (S.context < 0 or S.lse):
        raise ValueError(f"MultiHeadAttentionPrefill: context={S.context} keys (None, or >= 0 with lse False, the merge's output "
                         "alone)")
    H, DN, DR, DV, C = S.heads, S.nope_width, S.rope_width, S.value_width, S.context or 0
    query = (("query", Array(H, Array(DN + DR, BF16))),) if S.rope_layout == "joined" else \
        (("query_nope", Array(H, Array(DN, BF16))), ("query_rope", Array(H, Array(DR, BF16))))
    mask = (("mask", Array(C + S.keys, BIT)),) if S.routine == "flash_attention_4" else ()
    out = Tuple(Array(H, Array(DV, BF16)), Array(H, F32)) if S.lse else Array(H, Array(DV, BF16))
    return query + (_ports(S, "context_", C) if C else ()) + _ports(S, "", S.keys) + mask, out


def _body(B, S, *ports):
    """Each head's `MultiHeadAttentionPrefillHead_v1` over the keys (head h reads column h of the keys and values); with context,
    `MergeAttnStates_v1` of the heads over the context (mask[0:context]) and over the new keys (mask[context:])."""
    ports = list(ports)
    joined = S.rope_layout == "joined"

    def take(k: int):
        out = ports[:k]
        del ports[:k]
        return out[0] if k == 1 else tuple(out)

    query = take(1 if joined else 2)
    C = S.context or 0
    ctx = (take(1 if joined else 2), take(1)) if C else None
    key, value = take(1 if joined else 2), take(1)
    mask = ports
    if S.context is None:
        r = _heads(B, S, S.keys, S.lse, query, key, value, *mask)
        return tuple_of(*r) if S.lse else r
    suf, suf_lse = _heads(B, S, S.keys, True, query, key, value, *(m[C:C + S.keys] for m in mask))
    if C:
        pre, pre_lse = _heads(B, S, C, True, query, *ctx, *(m[0:C] for m in mask))
    else:
        st = _Steps(B)
        pre = Coll(Array(S.heads, Array(S.value_width, BF16)), concat([st.zero16().refs] * (S.heads * S.value_width)))
        pre_lse = array_of([st.word(NEG_INF)] * S.heads)
    return B.call(_merge(S.heads, S.value_width), pre, pre_lse, suf, suf_lse)


MultiHeadAttentionPrefill = CompositeDefinition(
    "MultiHeadAttentionPrefill", 1, ("routine", "context", "keys", "heads", "nope_width", "rope_width", "value_width", "tile",
                                     "step", "scale", "lse", "rope_layout"),
    _signature, _body, doc=_body.__doc__, conformance="exact-model-tested")


def launch(masked: bool, separate_rope: bool, start: int, position: int, heads: int, nope: int, rope: int, value: int, tile: int,
           step, scale: float) -> dict:
    """The statics of a prefill launch's query token at ``position`` of its new keys, with ``start`` keys of context before them:
    FA4's masked forward when the step's prefills run masked, else TRT-LLM-gen's ragged kernel; ``separate_rope`` when the
    launch takes the query's and the keys' rope parts apart from their no-rope parts."""
    return {"routine": "flash_attention_4" if masked else "trtllm", "context": start or None, "keys": position + 1,
            "heads": heads, "nope_width": nope, "rope_width": rope, "value_width": value, "tile": tile, "step": step,
            "scale": scale, "lse": False, "rope_layout": "separate" if separate_rope else "joined"}


def units(row) -> list[tuple[object, int]]:
    """The Calls a `MultiHeadAttentionPrefillHead_v1` or `MultiHeadAttentionPrefill_v1` binding ``row`` is cut into, each
    Definition bound and how many of it: per head and tile its scores' units, `MultiHeadAttentionPrefillTile_v1` and O's
    update, per head its end, and with context the merge."""
    S = row.bindings
    head = row.defn is MultiHeadAttentionPrefillHead
    NH, C = (1, None) if head else (int(S["heads"]), S["context"])
    impl, dot = S["routine"], S["step"]
    DN, DR, DV, BN = (int(S[n]) for n in ("nope_width", "rope_width", "value_width", "tile"))
    calls = [(int(S["keys"]), C is not None or bool(S["lse"]))] + ([(int(C), True)] if C else [])
    out: dict[str, list] = {}

    def add(u, n: int) -> None:
        out.setdefault(descriptor_id(u), [u, 0])[1] += n

    for T, lse in calls:
        for t in range(-(-T // BN)):
            lo, hi = t * BN, min(T, (t + 1) * BN)
            for c in range(lo, hi, DOT_KEYS):
                add(_dots(DR, DN, min(hi, c + DOT_KEYS) - c, dot), NH)
            add(bind(MultiHeadAttentionPrefillTile, routine=impl, visible=hi - lo, first=t == 0, tile=BN, scale=S["scale"]), NH)
            add(_values(hi - lo, t == 0, BN, dot, DV), NH)
        end = _end_trtllm(DV) if impl == "trtllm" and not lse else \
            bind(MultiHeadAttentionPrefillRow, routine=impl, value_width=DV, scale=S["scale"], lse=lse)
        add(end, NH)
    if C is not None:
        add(_merge(NH, DV), 1)
    return [(u, n) for u, n in out.values()]


#: serving stages each as its cut, never whole
CUTS = {"MultiHeadAttentionPrefillHead_v1": units, "MultiHeadAttentionPrefill_v1": units}
