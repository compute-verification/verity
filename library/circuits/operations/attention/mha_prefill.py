"""Dense multi-head attention of a prefill's query token over its row's keys, as a B300's prefill kernels compute it.

    MhaPrefill_v1{IMPL, C, T, NH, DN, DR, DV, BN, DOT, SCALE, LSE}
        C None:  (q: NH x (DN+DR), k: T x NH x (DN+DR), v: T x NH x DV[, mask: T bits]) -> NH x DV bf16 (LSE: and NH lse f32)
        C c:     (q, kc: c x NH x (DN+DR), vc: c x NH x DV, k, v[, mask: c + T bits]) -> NH x DV bf16

Head h reads column h of k and v; the words are bf16. ``IMPL`` is the kernel: "trtllm_ragged", TRT-LLM-gen's ragged context
kernel, over the row's keys; "fa4_masked", FA4's masked forward, over the row's keys whose ``mask`` bit is 1. ``C`` c is a token
with c keys of context: its heads over the context (the prefix, with lse) and over its T new rows (the suffix, with lse),
merged by vLLM's `merge_attn_states`; at c = 0 the prefix is (+0, -inf). ``BN`` is the kernel's key tile, ``DOT`` the k16
tensor-core step of the scores and the values, ``SCALE`` the softmax scale.

A head is `MhaPrefillHead_v1`: per tile of BN keys, in order, the scores (`SparseMlaDotsTrtllm_v1`'s units of 16 keys), the
tile's online softmax (`MhaPrefillSoftmax_v1`) and O's update (`SparseMlaValuesTrtllm_v1{G = DV}`), then the row's end
(`MhaPrefillEnd_v1`).

trtllm_ragged: masked keys -FLT_MAX; m the FMNMX.FTZ fold from the running max (-FLT_MAX at first); P = ex2(fma(s, scale_log2,
ftz(m * -scale_log2))), FTZ for a tile's first two keys; the tile's sum over four packed accumulators, key pair j into
accumulator j mod 4, then ((a0 + a1) + (a2 + a3)) per half and ftz(lo + hi) + 0; corr = ex2(ftz(ftz(m_prev - m) *
scale_log2)); l = fma.ftz(corr, l, tile sum). The end is bf16(O * rcp(l)), and the lse ln2 * fma.ftz(log2e, ftz(m *
ftz(scale_log2 * ln2)), lg2(ftz(l + 0))).

fa4_masked: a key whose mask bit is 0 is -inf; m = fmaxf over the block from the running max (-inf at first), m_safe = m ==
-inf ? 0 : m; P = ex2(fma(s, scale_log2, (0 - m_safe) * scale_log2)), MUFU.EX2 or, at the places `emulated` names,
`Ex2Poly3_v1`; corr = ex2(scale_log2 * (m_prev - m_safe)); the block's sum over four accumulators of 32 keys, the first seeded
(l corr / 2, l corr / 2). The end is bf16(O * (1 / l)), 0 for l zero or NaN, and the lse fma(scale, m, lg2(l) * ln2), -inf
there. The reference is `mha_prefill_reference`.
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

__all__ = ["IMPLS", "MhaPrefill", "MhaPrefillEnd", "MhaPrefillHead", "MhaPrefillSoftmax", "emulated", "launch",
           "scale_log2_bits"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = Array(32, BIT)

IMPLS = ("trtllm_ragged", "fa4_masked")
NEG_MAX, NEG_INF, LOG2E, LN2, ONE, HALF = 0xFF7FFFFF, 0xFF800000, 0x3FB8AA3B, 0x3F317218, 0x3F800000, 0x3F000000
#: trtllm_ragged: the tile's keys whose P the kernel computes with FFMA.FTZ (the rest FFMA2)
FTZ_KEYS = 2
#: the tile sum's accumulators
ACCS = 4
#: fa4_masked: the ex2 emulation's frequency and residue, and its fragment of keys
EMU_FREQ, EMU_RES, FRAG = 14, 6, 32
#: the keys of one `SparseMlaDotsTrtllm_v1` unit
DOT_KEYS = 16


def _foreign():
    """The Boolean Definitions of the scalar routines this module reads from `op_circuits`: f32 subtraction, fma rounding
    down and MUFU.LG2."""
    from op_circuits.registry.boolean_scalar import F32FmaRmV4, F32Sub
    from op_circuits.registry.boolean_sparse_mla_split import MufuLg2Ftz

    return {"sub": F32Sub, "fma_rm": F32FmaRmV4, "lg2": MufuLg2Ftz}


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
    """fa4_masked: whether the kernel computes the ex2 of place c of a block of BN by `Ex2Poly3_v1` (else MUFU.EX2)."""
    j, k = c // FRAG, (c % FRAG) & ~1
    return j < BN // FRAG - 1 and k % EMU_FREQ >= EMU_FREQ - EMU_RES


def _check_impl(S) -> None:
    if S.IMPL not in IMPLS:
        raise ValueError(f"MhaPrefill: IMPL={S.IMPL!r} is none of {IMPLS}")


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
    NVIS, FIRST, BN = S.NVIS, S.FIRST, S.BN
    if BN % (2 * ACCS) or not 1 <= NVIS <= BN:
        raise ValueError(f"MhaPrefillSoftmax: BN={BN} must be a multiple of {2 * ACCS} and 1 <= NVIS={NVIS} <= BN")
    m_new = s[0]
    for c in range(1, NVIS):
        m_new = st.max(m_new, s[c])
    if FIRST or NVIS < BN:
        m_new = st.max(m_new, st.word(NEG_MAX))
    if not FIRST:
        m_new = st.max(m_prev, m_new)
    scale = scale_log2_bits(S.SCALE)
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
    NVIS, FIRST, BN = S.NVIS, S.FIRST, S.BN
    if BN != ACCS * FRAG or not 1 <= NVIS <= BN:
        raise ValueError(f"MhaPrefillSoftmax: BN={BN} must be {ACCS * FRAG} and 1 <= NVIS={NVIS} <= BN")
    ninf = st.word(NEG_INF)
    sm = [st.sel(mask[c], s[c], ninf) for c in range(NVIS)]
    m = ninf if FIRST else m_prev
    for c in range(NVIS):
        m = st.fmax(m, sm[c])
    safe = st.sel(st.ieq(m, ninf), st.word(0), m)
    sc = st.word(scale_log2_bits(S.SCALE))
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
    _check_impl(S)
    mask = (("mask", Array(S.NVIS, BIT)),) if S.IMPL == "fa4_masked" else ()
    state = () if S.FIRST else (("m_prev", F32), ("l_prev", F32))
    return (("s", Array(S.NVIS, F32)),) + mask + state, Tuple(F32, F32, Array(S.NVIS, BF16), *(() if S.FIRST else (F32,)))


def _softmax(B, S, s, *rest):
    """A tile's online softmax on the scores of its NVIS keys, from the running max and sum before it or, FIRST, the row's first
    tile, from the start: the running max, the running sum, bf16(P) of each key and, past the first, the correction every column
    of O takes."""
    st = _Steps(B)
    return _softmax_fa4(st, S, s, *rest) if S.IMPL == "fa4_masked" else _softmax_trtllm(st, S, s, *rest)


MhaPrefillSoftmax = CompositeDefinition("MhaPrefillSoftmax", 1, ("IMPL", "NVIS", "FIRST", "BN", "SCALE"), _softmax_signature,
                                        _softmax, doc=_softmax.__doc__, conformance="exact-model-tested")


# --- a row's end ---------------------------------------------------------------------------------------------------------------

def _end_signature(S):
    _check_impl(S)
    out = Tuple(Array(S.DV, BF16), F32) if S.LSE else Array(S.DV, BF16)
    return (("m", F32), ("l", F32), ("o", Array(S.DV, F32))), out


def _end(B, S, m, l, o):
    """A row's output words from its running (m, l, O), and with LSE its lse in natural-log units."""
    st = _Steps(B)
    if S.IMPL == "trtllm_ragged":
        out = B.call(_end_trtllm(S.DV), array_of([l]), o)
        if not S.LSE:
            return out
        scale_ln = _f32_mul_bits(_ftz_bits(scale_log2_bits(S.SCALE)), LN2)
        lt = st.add_ftz(l, st.word(0))
        lse = st.mul(st.fma_ftz(st.word(LOG2E), st.mul_ftz(m, st.word(scale_ln)), st.lg2(lt)), st.word(LN2))
        return tuple_of(out, lse)
    zero = st.word(0)
    bad = st.bor(st.feq(l, zero), st.bnot(st.feq(l, l)))
    inv = st.sel(bad, zero, st.div(st.word(ONE), l))
    out = B.batch(_CALLEES["cvt"], B.batch(_CALLEES["mul"], o, inv, axes=(0, None)), axes=(0,))
    if not S.LSE:
        return out
    scale = int(np.float32(S.SCALE).view(np.uint32))
    lse = st.sel(bad, st.word(NEG_INF), st.fma(st.word(scale), m, st.mul(st.lg2(l), st.word(LN2))))
    return tuple_of(out, lse)


MhaPrefillEnd = CompositeDefinition("MhaPrefillEnd", 1, ("IMPL", "DV", "SCALE", "LSE"), _end_signature, _end, doc=_end.__doc__,
                                    conformance="exact-model-tested")


# --- a head, a token -----------------------------------------------------------------------------------------------------------

HEAD_STATICS = ("IMPL", "T", "DN", "DR", "DV", "BN", "DOT", "SCALE", "LSE")


def _head_signature(S):
    _check_impl(S)
    if S.T < 1 or S.DN % 16 or S.DR % 16 or S.BN % 16 or S.DV < 1:
        raise ValueError(f"MhaPrefillHead: T={S.T} >= 1 keys, DN={S.DN}, DR={S.DR} and BN={S.BN} multiples of 16")
    D = S.DN + S.DR
    mask = (("mask", Array(S.T, BIT)),) if S.IMPL == "fa4_masked" else ()
    out = Tuple(Array(S.DV, BF16), F32) if S.LSE else Array(S.DV, BF16)
    return (("q", Array(D, BF16)), ("k", Array(S.T, Array(D, BF16))), ("v", Array(S.T, Array(S.DV, BF16)))) + mask, out


def _head(B, S, q, k, v, mask=None):
    """One query head over the T keys its row sees: each tile's scores, `MhaPrefillSoftmax_v1` and O's update, then
    `MhaPrefillEnd_v1`."""
    T, DN, DR, DV, BN = S.T, S.DN, S.DR, S.DV, S.BN
    q_nope, q_rope = q[0:DN], q[DN:DN + DR]
    m = l = o = None
    for t in range(-(-T // BN)):
        lo, hi = t * BN, min(T, (t + 1) * BN)
        first = t == 0
        s = []
        for c in range(lo, hi, DOT_KEYS):
            nk = min(hi, c + DOT_KEYS) - c
            s += list(B.call(_dots(DR, DN, nk, S.DOT), q_nope, q_rope, k[c:c + nk]))
        sm = bind(MhaPrefillSoftmax, IMPL=S.IMPL, NVIS=hi - lo, FIRST=first, BN=BN, SCALE=S.SCALE)
        bits = () if mask is None else (mask[lo:hi],)
        r = B.call(sm, array_of(s), *bits) if first else B.call(sm, array_of(s), *bits, m, l)
        m, l = r[0], r[1]
        vals = _values(hi - lo, first, BN, S.DOT, DV)
        o = B.call(vals, r[2], v[lo:hi]) if first else B.call(vals, r[2], v[lo:hi], r[3], o)
    if S.IMPL == "trtllm_ragged" and not S.LSE:
        return B.call(_end_trtllm(DV), array_of([l]), o)
    return B.call(bind(MhaPrefillEnd, IMPL=S.IMPL, DV=DV, SCALE=S.SCALE, LSE=S.LSE), m, l, o)


MhaPrefillHead = CompositeDefinition("MhaPrefillHead", 1, HEAD_STATICS, _head_signature, _head, doc=_head.__doc__,
                                     conformance="exact-model-tested")


def _heads(B, S, T: int, lse: bool, q, k, v, *mask):
    NH, D, DV, L = S.NH, S.DN + S.DR, S.DV, BF16.leaves
    hd = bind(MhaPrefillHead, IMPL=S.IMPL, T=T, DN=S.DN, DR=S.DR, DV=DV, BN=S.BN, DOT=S.DOT, SCALE=S.SCALE, LSE=lse)
    outs, lses = [], []
    for h in range(NH):
        kh = Coll(Array(T, Array(D, BF16)), strided_view(k, h * D * L, D * L, NH * D * L, 1, T * D * L))
        vh = Coll(Array(T, Array(DV, BF16)), strided_view(v, h * DV * L, DV * L, NH * DV * L, 1, T * DV * L))
        r = B.call(hd, q[h], kh, vh, *mask)
        outs.append(r[0] if lse else r)
        if lse:
            lses.append(r[1])
    out = Coll(Array(NH, Array(DV, BF16)), concat([o.refs for o in outs]))
    return (out, array_of(lses)) if lse else out


def _signature(S):
    _check_impl(S)
    if S.C is not None and (S.C < 0 or S.LSE):
        raise ValueError(f"MhaPrefill: C={S.C} keys of context (None, or C >= 0 with LSE False, the merge's output alone)")
    D, C = S.DN + S.DR, S.C or 0
    ctx = (("kc", Array(C, Array(S.NH, Array(D, BF16)))), ("vc", Array(C, Array(S.NH, Array(S.DV, BF16))))) if C else ()
    mask = (("mask", Array(C + S.T, BIT)),) if S.IMPL == "fa4_masked" else ()
    out = Tuple(Array(S.NH, Array(S.DV, BF16)), Array(S.NH, F32)) if S.LSE else Array(S.NH, Array(S.DV, BF16))
    return ((("q", Array(S.NH, Array(D, BF16))),) + ctx + (("k", Array(S.T, Array(S.NH, Array(D, BF16)))),
                                                           ("v", Array(S.T, Array(S.NH, Array(S.DV, BF16))))) + mask), out


def _body(B, S, q, *ops):
    """Each head's `MhaPrefillHead_v1` over the T keys (head h reads column h of k and v); with context, `MergeAttnStates_v1`
    of the heads over the context (mask[0:C]) and over the new rows (mask[C:])."""
    if S.C is None:
        r = _heads(B, S, S.T, S.LSE, q, *ops)
        return tuple_of(*r) if S.LSE else r
    kc, vc, k, v, *mask = ops if S.C else (None, None, *ops)
    suf, suf_lse = _heads(B, S, S.T, True, q, k, v, *(m[S.C:S.C + S.T] for m in mask))
    if S.C:
        pre, pre_lse = _heads(B, S, S.C, True, q, kc, vc, *(m[0:S.C] for m in mask))
    else:
        st = _Steps(B)
        pre = Coll(Array(S.NH, Array(S.DV, BF16)), concat([st.zero16().refs] * (S.NH * S.DV)))
        pre_lse = array_of([st.word(NEG_INF)] * S.NH)
    return B.call(_merge(S.NH, S.DV), pre, pre_lse, suf, suf_lse)


MhaPrefill = CompositeDefinition("MhaPrefill", 1, ("IMPL", "C", "T", "NH", "DN", "DR", "DV", "BN", "DOT", "SCALE", "LSE"),
                                 _signature, _body, doc=_body.__doc__, conformance="exact-model-tested")


def launch(masked: bool, start: int, position: int, heads: int, nope: int, rope: int, v_head: int, tile: int, dot,
           scale: float) -> dict:
    """The statics of a prefill launch's query token at ``position`` of its new rows, with ``start`` keys of context before them:
    FA4's masked forward when the step's prefills run masked, else TRT-LLM-gen's ragged kernel."""
    return {"IMPL": "fa4_masked" if masked else "trtllm_ragged", "C": start or None, "T": position + 1, "NH": heads, "DN": nope,
            "DR": rope, "DV": v_head, "BN": tile, "DOT": dot, "SCALE": scale, "LSE": False}


def units(row) -> list[tuple[object, int]]:
    """The Calls a `MhaPrefillHead_v1` or `MhaPrefill_v1` binding ``row`` is cut into, each Definition bound and how many of it:
    per head and tile its scores' units, `MhaPrefillSoftmax_v1` and O's update, per head its end, and with context the merge."""
    S = row.bindings
    head = row.defn is MhaPrefillHead
    NH, C = (1, None) if head else (int(S["NH"]), S["C"])
    impl, DN, DR, DV, BN, dot = S["IMPL"], int(S["DN"]), int(S["DR"]), int(S["DV"]), int(S["BN"]), S["DOT"]
    calls = [(int(S["T"]), C is not None or bool(S["LSE"]))] + ([(int(C), True)] if C else [])
    out: dict[str, list] = {}

    def add(u, n: int) -> None:
        out.setdefault(descriptor_id(u), [u, 0])[1] += n

    for T, lse in calls:
        for t in range(-(-T // BN)):
            lo, hi = t * BN, min(T, (t + 1) * BN)
            for c in range(lo, hi, DOT_KEYS):
                add(_dots(DR, DN, min(hi, c + DOT_KEYS) - c, dot), NH)
            add(bind(MhaPrefillSoftmax, IMPL=impl, NVIS=hi - lo, FIRST=t == 0, BN=BN, SCALE=S["SCALE"]), NH)
            add(_values(hi - lo, t == 0, BN, dot, DV), NH)
        end = _end_trtllm(DV) if impl == "trtllm_ragged" and not lse else \
            bind(MhaPrefillEnd, IMPL=impl, DV=DV, SCALE=S["SCALE"], LSE=lse)
        add(end, NH)
    if C is not None:
        add(_merge(NH, DV), 1)
    return [(u, n) for u, n in out.values()]


#: serving stages each as its cut, never whole
CUTS = {"MhaPrefillHead_v1": units, "MhaPrefill_v1": units}
