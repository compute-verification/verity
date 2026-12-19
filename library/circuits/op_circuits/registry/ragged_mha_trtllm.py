"""[GLM-5.3] Dense MHA prefill over at most `TOPK` keys as a B300 runs it: vLLM d9105ea80's `MLACommonImpl.forward_mha` on the
`TRTLLM_RAGGED` prefill backend (cc 10.x), FlashInfer 0.6.18's `trtllm_ragged_attention_deepseek` and its TRT-LLM-gen context
kernels fmhaSm103aKernel_QkvBfloat16OBfloat16H256SeparateQkv{Causal,Dense}VarSeqQ128Kv128PersistentContext (the artifacts
2d6a5a02), bf16, qk 256 = 192 nope + 64 rope, v 256, scale 256^-0.5.

The route (vllm/model_executor/layers/attention/mla_attention.py, `_use_sparse_mha`, `use_dense_mha`): a step whose prefills
each have at most `index_topk` keys runs them all as dense MHA, and no top-k reaches it.  The new rows run causal
(`run_prefill_new_tokens`); with context in the step, each context chunk runs non-causal (`run_prefill_context_chunk`), both with
lse, and `merge_attn_states` (`MergeAttnStates_v1`) merges the context's partial (the prefix) with the new rows' (the suffix).  A
prefill without context in such a step is the prefix (+0, -inf) (`neutralize_empty_context_partials`).  The Context Definition
covers a context in one chunk; one the workspace splits over chunks merges the chunks' partials in turn first, which none states.

A row (query token x head) of either kernel over the T keys it sees (causal: its position + 1; a context chunk: the chunk's keys)
is one function, read from the SASS: 128-key tiles in ascending order; S the bf16 k16 chain over [q_nope | q_rope] .
[k_nope | k_pe] from +0 (`SparseMlaDotsTrtllm_v1`), masked keys -FLT_MAX; m = FMNMX.FTZ over the tile from the running max
(-FLT_MAX at first); P = ex2(fma(s, scale_log2, ftz(m * -scale_log2))), FTZ for a tile's first two keys and not for the rest
(FFMA.FTZ and FFMA2); the tile's sum over four packed accumulators, key pair j of a tile into accumulator j mod 4 in ascending
order from +0, then ((a0 + a1) + (a2 + a3)) per half and ftz(lo + hi) + 0; corr = ex2(ftz(ftz(m_prev - m) * scale_log2)); l =
fma.ftz(corr, l, tile sum); O = O * corr + bf16(P) V over the tile's eight k16 steps (`SparseMlaValuesTrtllm_v1`).  The
end is bf16(O * rcp(l)) (`SparseMlaEndTrtllm_v1{NL = 1}`: l >= +0 makes the kernel's l + 0 and * 1.0 no-ops); with lse, the
kernel stores (ftz(m * ftz(scale_log2 * ln2)), ftz(l + 0)), FlashInfer's `ComputeLSEFromMD` takes fma.ftz(log2e, m', lg2(l')) and
vLLM's `log2_lse_to_ln` multiplies it by ln2.  Tiles past a row's keys change no state, and a key past T in its last tile adds
+0 to its sum and its P V steps.  The packed f32x2 operations do not flush.

Registered functions (all `Name_v1`):
  RaggedMhaSoftmaxTrtllm{NVIS,FIRST,BN,SCALE}           (s: NVIS f32, m, l) -> (m, l, pb: NVIS bf16, corr); a tile's softmax (FIRST
                                                        takes no state and returns no corr)
  RaggedMhaLseEndTrtllm{DV,SCALE}                       (m, l, o: DV f32) -> (DV bf16, lse f32): the end and the lse merge reads
  RaggedMhaHeadTrtllm{T,DN,DR,DV,BN,DOT,SCALE,LSE}      (q: DN+DR bf16, k: T x (DN+DR) bf16, v: T x DV bf16) -> DV bf16 (LSE:
                                                        and its lse)
  RaggedMhaTrtllm{T,NH,DN,DR,DV,BN,DOT,SCALE,LSE}       (q: NH x (DN+DR), k: T x NH x (DN+DR), v: T x NH x DV) -> NH x DV (LSE:
                                                        and NH lse): one query token's heads
  RaggedMhaPartsTrtllm{T,NH,DN,DR,DV,BN,DOT,SCALE,LSE}  (q_nope: NH x DN, q_rope: NH x DR, k_nope: T x NH x DN, k_rope: T x DR,
                                                        v) -> as RaggedMhaTrtllm: the query and keys in the parts vLLM joins
  RaggedMhaContextTrtllm{C,T,NH,DN,DR,DV,BN,DOT,SCALE}  (q, kc: C x NH x (DN+DR), vc: C x NH x DV, k, v) -> NH x DV: a
                                                        token with C keys of context (none at C = 0) in a step with context
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from op_circuits.evidence import entry
from op_circuits.registry import hopper
from op_circuits.registry import prims as P
from op_circuits.registry import sparse_mla as M
from op_circuits.registry import sparse_mla_trtllm as X
from op_circuits.registry.merge_attn_states import MergeAttnStates
from op_circuits.registry.prims import BF16, F32
from op_circuits.registry.sparse_mla_split import MufuLg2Ftz

_B300 = entry("glm53_b300_prefill_capture", (10, 3))
_CONF = ("exact-model-tested; B300 (cc 10.3; vLLM d9105ea80, FlashInfer 0.6.18's trtllm-gen context kernels): property "
         "glm53_b300_prefill_capture (record {record}, run {run_record}), 30 dense prefills of 1 to 2048 keys (varlen, causal and "
         "with context), every one of the 46,832,320 output, lse and merged words equal to the kernel's twin, and 191 sampled rows "
         "to the Definitions; FA4's twin refuted on 61 rows (tests/circuits/data keeps two heads)"
         ).format(record=_B300["record"], run_record=_B300["run_record"])

NEG_MAX, NEG_INF, LOG2E, LN2 = 0xFF7FFFFF, 0xFF800000, 0x3FB8AA3B, 0x3F317218
#: the tile's keys whose P the kernel computes with FFMA.FTZ (the rest FFMA2)
FTZ_KEYS = 2
#: the tile sum's packed accumulators
ACCS = 4

#: GLM-5.3 at TP8 on cc 10.x: 8 heads a rank, nope 192, rope 64, v 256, the kernel's tile, the UTCHMMA bf16 k16 step, 256^-0.5
RAGGED_MHA_TRTLLM_GLM53 = {"NH": 8, "DN": 192, "DR": 64, "DV": 256, "BN": 128, "DOT": hopper.HopperBF16WgmmaDot16,
                              "SCALE": 0.0625}

WORD = dict(X.WORD, add_ftz=P.F32AddFtzV2, lg2=MufuLg2Ftz)


def word_steps(B, word: dict = WORD) -> M.Steps:
    return M.Steps(B, word, lambda bits: B.call(const(32, bits)), lambda: B.call(const(16, 0)), 1)


def tile_sum(st: M.Steps, p, NVIS: int):
    """The tile's sum of its visible keys' P (`p`, NVIS of them): the four packed accumulators and their reduction."""
    zero = st.word(0)
    acc = [[None, None] for _ in range(ACCS)]
    for c in range(NVIS):
        a, h = acc[(c // 2) % ACCS], c % 2
        a[h] = p[c] if a[h] is None else st.add(a[h], p[c])
    half = [[zero if a[h] is None else a[h] for a in acc] for h in range(2)]
    red = [st.add(st.add(x[0], x[1]), st.add(x[2], x[3])) for x in half]
    return st.add_ftz(zero, st.add_ftz(red[0], red[1]))


def softmax(st: M.Steps, S, s, m_prev=None, l_prev=None):
    """`RaggedMhaSoftmaxTrtllm`'s body on the scores ``s`` of a tile's NVIS visible keys."""
    NVIS, FIRST, BN = S.NVIS, S.FIRST, S.BN
    if BN % (2 * ACCS) or not 1 <= NVIS <= BN:
        raise ValueError(f"RaggedMhaSoftmaxTrtllm: BN={BN} must be a multiple of {2 * ACCS} and 1 <= NVIS={NVIS} <= BN")
    m_new = s[0]
    for c in range(1, NVIS):
        m_new = st.max(m_new, s[c])
    if FIRST or NVIS < BN:
        m_new = st.max(m_new, st.word(NEG_MAX))
    if not FIRST:
        m_new = st.max(m_prev, m_new)
    scale = M.scale_log2_bits(S.SCALE)
    sc = st.word(scale)
    neg_ms = st.mul_ftz(m_new, st.word(scale ^ 0x80000000))
    p = [st.ex2((st.fma_ftz if c < FTZ_KEYS else st.fma)(s[c], sc, neg_ms)) for c in range(NVIS)]
    ts = tile_sum(st, p, NVIS)
    pb = array_of([st.cvt(x) for x in p])
    if FIRST:
        return tuple_of(m_new, ts, pb)
    corr = st.ex2(st.mul_ftz(st.sub_ftz(m_prev, m_new), sc))
    return tuple_of(m_new, st.fma_ftz(corr, l_prev, ts), pb, corr)


def _softmax_type(S, bf16=BF16, f32=F32):
    state = () if S.FIRST else (("m_prev", f32), ("l_prev", f32))
    return ((("s", Array(S.NVIS, f32)),) + state, Tuple(f32, f32, Array(S.NVIS, bf16), *(() if S.FIRST else (f32,))))


@composite("RaggedMhaSoftmaxTrtllm", 1, ["NVIS", "FIRST", "BN", "SCALE"], _softmax_type, conformance=_CONF)
def RaggedMhaSoftmaxTrtllm(B, S, s, m_prev=None, l_prev=None):
    """A tile's online softmax on its NVIS visible keys' scores (the rest masked), from the running max and sum before it or,
    FIRST, a row's first tile, from (-FLT_MAX, +0): the running max, the running sum, bf16(P) of each visible key and, past the
    first, the correction every column of O takes."""
    return softmax(word_steps(B), S, s, m_prev, l_prev)


def lse(st: M.Steps, S, m, l):
    """The lse merge reads, in natural-log units."""
    scale_ln = P.f32_mul_bits(P.ftz_bits(M.scale_log2_bits(S.SCALE)), LN2)
    lt = st.add_ftz(l, st.word(0))
    return st.mul(st.fma_ftz(st.word(LOG2E), st.mul_ftz(m, st.word(scale_ln)), st.lg2(lt)), st.word(LN2))


def _lse_end_type(S, f32=F32, bf16=BF16):
    return (("m", f32), ("l", f32), ("o", Array(S.DV, f32))), Tuple(Array(S.DV, bf16), f32)


@composite("RaggedMhaLseEndTrtllm", 1, ["DV", "SCALE"], _lse_end_type, conformance=_CONF)
def RaggedMhaLseEndTrtllm(B, S, m, l, o):
    """A row's end with its lse: `SparseMlaEndTrtllm_v1{NL = 1}`'s words and ln2 * fma.ftz(log2e, ftz(m * ftz(scale_log2 * ln2)),
    lg2(ftz(l + 0)))."""
    st = word_steps(B)
    out = B.call(bind(X.SparseMlaEndTrtllm, NL=1, DV=S.DV), array_of([l]), o)
    return tuple_of(out, lse(st, S, m, l))


def check_head_statics(S) -> None:
    if S.T < 1 or S.DN % 16 or S.DR % 16 or S.BN % 16:
        raise ValueError(f"RaggedMhaHeadTrtllm: T={S.T} >= 1 keys, DN={S.DN}, DR={S.DR} and BN={S.BN} multiples of 16")
    if X.cols(S.DV) != S.DV:
        raise ValueError(f"RaggedMhaHeadTrtllm: DV={S.DV} wider than one Values unit ({X.COLS} columns)")


def tiles(st: M.Steps, S, softmax, q, k, v, mask=None):
    """A head's tiles over its T keys in order, each its `SparseMlaDotsTrtllm_v1` units, ``softmax`` at the tile (on the tile's bits
    of `mask` where there is one) and `SparseMlaValuesTrtllm_v1{G = DV}`: the running (m, l, o) after the last."""
    check_head_statics(S)
    B, T, DN, DR, DV, BN = st.B, S.T, S.DN, S.DR, S.DV, S.BN
    q_nope, q_rope = q[0:DN], q[DN:DN + DR]
    m = l = o = None
    for t in range(-(-T // BN)):
        lo, hi = t * BN, min(T, (t + 1) * BN)
        first = t == 0
        s = []
        for c in range(lo, hi, X.DOT_KEYS):
            nk = min(hi, c + X.DOT_KEYS) - c
            s += list(B.call(bind(X.SparseMlaDotsTrtllm, DR=DR, DV=DN, NK=nk, DOT=S.DOT), q_nope, q_rope, k[c:c + nk]))
        sm = bind(softmax, NVIS=hi - lo, FIRST=first, BN=BN, SCALE=S.SCALE)
        bits = () if mask is None else (mask[lo:hi],)
        r = B.call(sm, array_of(s), *bits) if first else B.call(sm, array_of(s), *bits, m, l)
        m, l = r[0], r[1]
        vals = bind(X.SparseMlaValuesTrtllm, NVIS=hi - lo, FIRST=first, BN=BN, DOT=S.DOT, G=DV, C=0)
        o = B.call(vals, r[2], v[lo:hi]) if first else B.call(vals, r[2], v[lo:hi], r[3], o)
    return m, l, o


def head(st: M.Steps, S, q, k, v):
    """`RaggedMhaHeadTrtllm`'s body: `head_chain`'s units, called."""
    m, l, o = tiles(st, S, RaggedMhaSoftmaxTrtllm, q, k, v)
    if S.LSE:
        return st.B.call(bind(RaggedMhaLseEndTrtllm, DV=S.DV, SCALE=S.SCALE), m, l, o)
    return st.B.call(bind(X.SparseMlaEndTrtllm, NL=1, DV=S.DV), array_of([l]), o)


def head_type(S, mask=(), bf16=BF16, f32=F32):
    """A head's signature over T keys, `mask`'s parameters after v."""
    D = S.DN + S.DR
    out = Tuple(Array(S.DV, bf16), f32) if S.LSE else Array(S.DV, bf16)
    return (("q", Array(D, bf16)), ("k", Array(S.T, Array(D, bf16))), ("v", Array(S.T, Array(S.DV, bf16))), *mask), out


HEAD_STATICS = ["T", "DN", "DR", "DV", "BN", "DOT", "SCALE", "LSE"]


@composite("RaggedMhaHeadTrtllm", 1, HEAD_STATICS, head_type, conformance=_CONF)
def RaggedMhaHeadTrtllm(B, S, q, k, v):
    """One query head over the T keys its row sees: each tile's `SparseMlaDotsTrtllm_v1` units, `RaggedMhaSoftmaxTrtllm_v1`
    and `SparseMlaValuesTrtllm_v1{G = DV}`, then `SparseMlaEndTrtllm_v1{NL = 1}` or, LSE, `RaggedMhaLseEndTrtllm_v1`."""
    return head(word_steps(B), S, q, k, v)


def heads(B, S, head_defn, T: int, lse_: bool, q, k, v, *mask):
    """Each head's ``head_defn``{T, LSE} over its columns of k and v, all on the one `mask` where there is one: NH x DV bf16, and
    with lse the NH lse."""
    NH, D, DV = S.NH, S.DN + S.DR, S.DV
    hd = bind(head_defn, T=T, LSE=lse_, **{n: getattr(S, n) for n in HEAD_STATICS if n not in ("T", "LSE")})
    outs, lses = [], []
    for h in range(NH):
        kh = Coll(Array(T, Array(D, BF16)), strided_view(k, h * D, D, NH * D, 1, T * D))
        vh = Coll(Array(T, Array(DV, BF16)), strided_view(v, h * DV, DV, NH * DV, 1, T * DV))
        r = B.call(hd, q[h], kh, vh, *mask)
        outs.append(r[0] if lse_ else r)
        if lse_:
            lses.append(r[1])
    out = Coll(Array(NH, Array(DV, BF16)), concat([o.refs for o in outs]))
    return (out, array_of(lses)) if lse_ else out


def token_type(S, mask=(), bf16=BF16, f32=F32):
    """A query token's signature over its NH heads, `mask`'s parameters after v."""
    D = S.DN + S.DR
    out = Tuple(Array(S.NH, Array(S.DV, bf16)), Array(S.NH, f32)) if S.LSE else Array(S.NH, Array(S.DV, bf16))
    return ((("q", Array(S.NH, Array(D, bf16))), ("k", Array(S.T, Array(S.NH, Array(D, bf16)))),
             ("v", Array(S.T, Array(S.NH, Array(S.DV, bf16)))), *mask), out)


@composite("RaggedMhaTrtllm", 1, ["T", "NH"] + HEAD_STATICS[1:], token_type, conformance=_CONF)
def RaggedMhaTrtllm(B, S, q, k, v):
    """One query token's NH heads over its row's T keys (head h reads column h of k and v): `RaggedMhaHeadTrtllm_v1` each."""
    r = heads(B, S, RaggedMhaHeadTrtllm, S.T, S.LSE, q, k, v)
    return tuple_of(*r) if S.LSE else r


def parts_type(S, bf16=BF16, f32=F32):
    """A query token's signature with its query and keys in their no-rope and rope parts, the rope part of a key one row
    every head shares."""
    _, out = token_type(S, bf16=bf16, f32=f32)
    return ((("q_nope", Array(S.NH, Array(S.DN, bf16))), ("q_rope", Array(S.NH, Array(S.DR, bf16))),
             ("k_nope", Array(S.T, Array(S.NH, Array(S.DN, bf16)))), ("k_rope", Array(S.T, Array(S.DR, bf16))),
             ("v", Array(S.T, Array(S.NH, Array(S.DV, bf16))))), out)


@composite("RaggedMhaPartsTrtllm", 1, ["T", "NH"] + HEAD_STATICS[1:], parts_type, conformance=_CONF)
def RaggedMhaPartsTrtllm(B, S, q_nope, q_rope, k_nope, k_rope, v):
    """`RaggedMhaTrtllm_v1` of the query [q_nope | q_rope] and the keys [k_nope | k_rope], as vLLM's dense prefill joins them
    (`torch.cat` of the query's parts, `_concat_k_nope_k_pe` broadcasting a key's rope part to every head) before the kernel
    reads them: head h's `RaggedMhaHeadTrtllm_v1` over the joined rows, the join wiring alone."""
    NH, DN, DR, D, T = S.NH, S.DN, S.DR, S.DN + S.DR, S.T
    q = Coll(Array(NH, Array(D, BF16)), concat([part for h in range(NH) for part in (
        q_nope.refs.slice(h * DN, (h + 1) * DN), q_rope.refs.slice(h * DR, (h + 1) * DR))]))
    k = Coll(Array(T, Array(NH, Array(D, BF16))), concat([part for t in range(T) for h in range(NH) for part in (
        k_nope.refs.slice((t * NH + h) * DN, (t * NH + h + 1) * DN), k_rope.refs.slice(t * DR, (t + 1) * DR))]))
    r = heads(B, S, RaggedMhaHeadTrtllm, T, S.LSE, q, k, v)
    return tuple_of(*r) if S.LSE else r


def context_type(S, mask=(), bf16=BF16):
    """A token-with-context's signature, `mask`'s parameters after v."""
    D = S.DN + S.DR
    ctx = () if S.C == 0 else (("kc", Array(S.C, Array(S.NH, Array(D, bf16)))), ("vc", Array(S.C, Array(S.NH, Array(S.DV, bf16)))))
    return ((("q", Array(S.NH, Array(D, bf16))),) + ctx + (("k", Array(S.T, Array(S.NH, Array(D, bf16)))),
                                                           ("v", Array(S.T, Array(S.NH, Array(S.DV, bf16)))), *mask)), \
        Array(S.NH, Array(S.DV, bf16))


def context(B, S, head_defn, q, ops):
    """`MergeAttnStates_v1{NH, DV}` of a token's heads (``head_defn``{LSE}) over its C keys of context (the prefix; at C = 0 vLLM's
    (+0, -inf)) and over its T new rows (the suffix); a mask after v holds the context's bits, then the new rows'."""
    kc, vc, k, v, *mask = ops if S.C else (None, None, *ops)
    suf, suf_lse = heads(B, S, head_defn, S.T, True, q, k, v, *(m[S.C:S.C + S.T] for m in mask))
    if S.C:
        pre, pre_lse = heads(B, S, head_defn, S.C, True, q, kc, vc, *(m[0:S.C] for m in mask))
    else:
        st = word_steps(B)
        pre = Coll(Array(S.NH, Array(S.DV, BF16)), concat([st.zero16().refs] * (S.NH * S.DV)))
        pre_lse = array_of([st.word(NEG_INF)] * S.NH)
    return B.call(bind(MergeAttnStates, NH=S.NH, D=S.DV), pre, pre_lse, suf, suf_lse)


@composite("RaggedMhaContextTrtllm", 1, ["C", "T", "NH", "DN", "DR", "DV", "BN", "DOT", "SCALE"], context_type,
           conformance=_CONF)
def RaggedMhaContextTrtllm(B, S, q, *ops):
    """A token at position T - 1 of its new rows with C keys of context: `MergeAttnStates_v1{NH, DV}` of its heads over the context
    (the prefix, `RaggedMhaHeadTrtllm_v1{T = C, LSE}`; at C = 0 vLLM's (+0, -inf)) and over its new rows (the suffix)."""
    if S.C < 0:
        raise ValueError(f"RaggedMhaContextTrtllm: C={S.C} keys of context")
    return context(B, S, RaggedMhaHeadTrtllm, q, ops)


def head_units(T: int, S, softmax) -> list[tuple[object, int]]:
    """The units of one head over T keys but its end, ``softmax`` a tile's, each Definition bound and how many of it."""
    out: list[tuple[object, int]] = []
    BN, DN, DR, DV = (int(S[n]) for n in ("BN", "DN", "DR", "DV"))
    for t in range(-(-T // BN)):
        lo, hi = t * BN, min(T, (t + 1) * BN)
        out += [(bind(X.SparseMlaDotsTrtllm, DR=DR, DV=DN, NK=min(hi, c + X.DOT_KEYS) - c, DOT=S["DOT"]), 1)
                for c in range(lo, hi, X.DOT_KEYS)]
        out.append((bind(softmax, NVIS=hi - lo, FIRST=t == 0, BN=BN, SCALE=S["SCALE"]), 1))
        out.append((bind(X.SparseMlaValuesTrtllm, NVIS=hi - lo, FIRST=t == 0, BN=BN, DOT=S["DOT"], G=DV, C=0), 1))
    return out


def chain(row, family: tuple, softmax, end) -> list[tuple[object, int]]:
    """The units a binding ``row`` of `family` (its head, token and token-with-context Definitions) is cut into, each Definition bound
    and how many: ``softmax`` a tile's, ``end(S, with_lse)`` a head's end bound."""
    head_defn, token_defn, context_defn = family
    defn = getattr(row, "defn", None)
    if defn not in family:
        raise ValueError(f"head_chain cuts a {token_defn.name}*_v1 binding, not {row!r}")
    S = row.bindings
    NH = 1 if defn is head_defn else int(S["NH"])
    calls = [(int(S["T"]), defn is context_defn or bool(S["LSE"]))]
    if defn is context_defn and int(S["C"]):
        calls.append((int(S["C"]), True))
    out: list[tuple[object, int]] = []
    for T, with_lse in calls:
        out += [(b, n * NH) for b, n in head_units(T, S, softmax)]
        out.append((end(S, with_lse), NH))
    if defn is context_defn:
        out.append((bind(MergeAttnStates, NH=NH, D=int(S["DV"])), 1))
    return M.merged(out)


def head_chain(row) -> list[tuple[object, int]]:
    """The units a `RaggedMhaTrtllm*_v1` binding ``row`` is cut into (its body's Calls), each Definition bound and how many (LSE:
    the end with the lse); a `RaggedMhaPartsTrtllm_v1` binding's are its `RaggedMhaTrtllm_v1` twin's."""
    if getattr(row, "defn", None) is RaggedMhaPartsTrtllm:
        row = bind(RaggedMhaTrtllm, **row.bindings)
    return chain(row, (RaggedMhaHeadTrtllm, RaggedMhaTrtllm, RaggedMhaContextTrtllm), RaggedMhaSoftmaxTrtllm,
                 lambda S, with_lse: (bind(RaggedMhaLseEndTrtllm, DV=int(S["DV"]), SCALE=S["SCALE"]) if with_lse else
                                      bind(X.SparseMlaEndTrtllm, NL=1, DV=int(S["DV"]))))


RAGGED_MHA_TRTLLM_COMPOSITES = [RaggedMhaSoftmaxTrtllm, RaggedMhaLseEndTrtllm, RaggedMhaHeadTrtllm, RaggedMhaTrtllm,
                                   RaggedMhaPartsTrtllm, RaggedMhaContextTrtllm]
#: each family serving stages as its cut, never whole (circuit-check's ``block`` holds each unit to the Flock block)
CUTS = {"RaggedMhaHeadTrtllm_v1": head_chain, "RaggedMhaTrtllm_v1": head_chain, "RaggedMhaPartsTrtllm_v1": head_chain,
        "RaggedMhaContextTrtllm_v1": head_chain}
