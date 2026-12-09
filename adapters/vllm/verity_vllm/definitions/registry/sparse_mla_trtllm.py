"""[GLM-5.3] Sparse MLA decode attention over the indexer's selected keys, as a B300 runs it: vLLM d9105ea80's
`FLASHINFER_MLA_SPARSE` on cc 10.x, FlashInfer 0.6.18's TRT-LLM-gen `fmhaSm100f` generation kernels (flashinfer-cubin 0.6.18, or
the same checksummed artifacts FlashInfer downloads), on a bf16 KV cache and on the standard FP8 one the serve runs.

The backend (vllm/platforms/cuda.py): on capability 10 with a bf16 or standard fp8 cache and at most 16 heads a rank,
`FLASHINFER_MLA_SPARSE` is the first sparse candidate; its cc 10.x path takes no fp8_ds_mla cache.  Decode and MTP tokens (the reorder threshold, spec as
decode) are rows of one `trtllm_batch_decode_with_kv_cache_mla` call (flashinfer_mla_sparse.py `forward_mqa`): q = [ql_nope 512 |
q_pe 64], one query token a batch row, page size 1, the row's top-k indices its block table (a row's keys are its indices' rows
in the order the selector wrote them, and its tiles, CTAs and sums follow that order), `seq_lens` its valid count,
`max_seq_len` the top-k width and `bmm1_scale` the softmax scale; the launcher passes `scaleSoftmaxLog2 = float(bmm1_scale *
M_LOG2E)` (`sparse_mla.scale_log2_bits`).

The kernel (`selectSparseMlaGenerationKernel` and `computeCtaAndClusterConfig` in fmhaKernels.cuh, and the cubins' SASS): eight
heads a CTA (`SwapsMmaAbForGeneration`, tileSizeQ 8, tileSizeKv 128).  A row of n keys is split over at most NS CTAs
(`ctas_kv`): ceil(n / 128) tiles, min(tiles, NS) CTAs of ceil(tiles / CTAs) consecutive tiles each, ascending.  Per tile:
S = the bf16 k16 chain over [q_nope | q_rope] . [kv_c | k_pe] from +0 (UTCHMMA, `DOT`), masked keys -FLT_MAX; the running max
from -FLT_MAX; m_use = m == -FLT_MAX ? 0 : m; P = ex2(fma(s, scale_log2, m_use * -scale_log2)), FTZ for the eight keys of each
32 a warp's first quarter holds and not for the rest (FFMA.FTZ and FFMA2); corr = ex2((m_prev + ftz(-m)) * scale_log2); 32 lane
sums a head, lane 8 w + k mod 8 of key k = 32 w + 8 j + (k mod 8) summing `fma(corr, l, p_0) + p_1 + p_2 + p_3` (j = 0..3); and O
= O * corr + bf16(P) V over the tile's eight ascending k16 steps.  The packed f32x2 operations do not flush.  A CTA's lanes sum
((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)) a warp, then the four warps in order.  NS = 1 (the `Persistent` kernel) ends
with bf16(O * rcp(l)).  Otherwise (`MultiCtasKv`, GmemReduction) each CTA writes (m, l, bf16(O)) and the last one merges the
row's CTAs in order, padded to a multiple of four with the last one at weight +0: from (-FLT_MAX, +0, +0), m' = max(m_i, m),
a = ex2((m - m') * scale_log2), b = ex2((m_i - m') * scale_log2) (FTZ), l = fma(a, l, l_i b) (FTZ), acc = fma(o_i, b, acc a);
out = bf16(acc * rcp(l)).  How the head dimension of V is split over CTAs changes no word.

On the FP8 cache (kv_cache_dtype fp8: rows written e4m3 at k_scale by `concat_and_cache_mla`, q quantized e4m3 at q_scale by
`scaled_fp8_quant`) the QkvE4m3OBfloat16 kernels run, nothing dequantized: S and O are UTCQMMA kind::f8f6f4 e4m3 k32 chains
(`BlackwellE4m3QmmaDot32`), bmm1 = scale * q_scale * k_scale gives scale_log2 and outputScale = float(bmm2 = k_scale).  The
same steps but three: P = ex2(fma(s, scale_log2, fma(m_use, -scale_log2, log2 448))), its lanes summed in f32 and e4m3(P) into
the values; a CTA of several writes bf16(O * ftz(rcp(448) * outputScale)) and the merge ends bf16(acc * ftz(rcp(l) * 448)); the
persistent kernel ends bf16(O * ftz(rcp(l) * outputScale)).  An MLA layer's scales are vLLM's defaults (1.0): `Fp8Config` gives
a KV-cache method to `Attention` layers alone.

Registered functions (all `Name_v1`):
  SparseMlaBlackwellDots{DR,DV,NK,DOT}                    (q_nope: DV bf16, q_rope: DR bf16, kv: NK x (DV+DR) bf16) -> NK f32:
                                                          the scores of NK keys
  SparseMlaBlackwellSoftmax{NVIS,FIRST,BN,SCALE}          (s: NVIS f32, m, l[32]) -> (m, l[32], pb: NVIS bf16, corr); a tile's
                                                          softmax (FIRST takes no state and returns no corr)
  SparseMlaBlackwellValues{NVIS,FIRST,BN,DOT,G,C}         (pb: NVIS bf16, kv: NVIS x G bf16, corr, o[G]) -> o[G]; a tile's
                                                          P V steps on columns [C G, (C + 1) G) of O
  SparseMlaBlackwellSplitEnd{NL,DV}                       (l[NL], o[DV]) -> (l, DV bf16): a CTA's sum and partial O
  SparseMlaBlackwellMerge{NSPLIT,DV,SCALE}                (m: NSPLIT f32, l: NSPLIT f32, o: NSPLIT x DV bf16) -> DV bf16
  SparseMlaBlackwellEnd{NL,DV}                            (l[NL], o[DV]) -> DV bf16: the persistent kernel's epilogue
  SparseMlaBlackwellHead{T,NS,DR,DV,BN,DOT,SCALE}         (q_nope: DV bf16, q_rope: DR bf16, kv: T x (DV+DR) bf16) -> DV bf16
  SparseMlaBlackwell{T,NS,NH,DR,DV,BN,DOT,SCALE}          (q_nope: NH x DV, q_rope: NH x DR, kv: T x (DV+DR)) -> NH x DV bf16
  SparseMlaBlackwellE4m3 and SparseMlaBlackwellE4m3{Dots,Softmax,Values,SplitEnd,Merge,End,Head}: the same on e4m3 q, kv and
                                                          P; the ends, the head and the token take OSCALE (bmm2) beside

A head is written as the units serving stages it as (`head_chain`, ``CUTS``), each within a Flock block at the served statics:
per tile, its scores in Dots units of at most `DOT_KEYS` keys, its softmax, and its O in Values units of `cols` columns; then
each column block's ends.  A tile of 128 keys at DV = 512 is no unit: its gates and the key rows it reads take a block of 2^28.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from verity.circuits.defs import bind, composite
from verity.circuits.ops.gemm import DotBf16 as DotBf16V2
from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32, F32ToE4m3Sat, const
from verity.circuits.ops.scalar import I32Eq, SelectF32
from verity.circuits.refs import Coll, array_of, concat, tuple_of
from verity.circuits.types import Array, Tuple, Value

from verity_vllm.definitions.evidence import EVIDENCE
from verity_vllm.definitions.registry import hopper
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry.prims import BF16, F32

_B300 = EVIDENCE["glm53_b300_sparse_mla_capture"]
_CONF = ("exact-model-tested; B300 (cc 10.3, 148 SMs; vLLM d9105ea80, FlashInfer 0.6.18's trtllm-gen artifacts 2d6a5a02): the sparse "
         "decode of property glm53_dsa_capture (record {record}, run {run_record}), seven launches of 1 to 128 rows (8, 7, 4, 3, 2 and 1 "
         "CTAs a row), every one of the 1,212,416 words of 2,368 (row, head) outputs equal; FA3's SparseMlaHead_v1, the other CTA bound "
         "and FA3's score order each refuted (tests/program/data/sparse_mla_b300_decode.npz keeps two heads that refute all three)"
         ).format(record=_B300["record"], run_record=_B300["run_record"])

NEG_MAX = 0xFF7FFFFF
WARP_LANES = 8
E4M3 = Value(8)
#: 448, e4m3's largest finite, and log2(448) as f32: the e4m3 kernels' P scale and its exponent offset
P_MAX, LOG2_P_MAX = 0x43E00000, 0x410CEAED

#: GLM-5.3 at TP8 on cc 10.x: 8 heads a rank, rope 64, latent 512, the kernel's tileSizeKv, the UTCHMMA bf16 k16 step, scale 1/16
SPARSE_MLA_BLACKWELL_GLM53 = {"NH": 8, "DR": 64, "DV": 512, "BN": 128, "DOT": hopper.HopperBF16WgmmaDot16, "SCALE": 0.0625}
#: the same on the served FP8 cache: the UTCQMMA e4m3 k32 step, bmm1 = scale * q_scale * k_scale and bmm2 = k_scale with
#: vLLM's scales of an MLA layer, which no checkpoint sets (1.0)
SPARSE_MLA_BLACKWELL_E4M3_GLM53 = {"NH": 8, "DR": 64, "DV": 512, "BN": 128, "DOT": BlackwellE4m3QmmaDot32, "SCALE": 0.0625,
                                   "OSCALE": 1.0}

WORD = dict(max=P.F32Max, ex2=P.MufuEx2Ftz, rcp=P.MufuRcpFtz, eq=I32Eq, sel=SelectF32, cvt=P.F2fpBf16, widen=P.Bf16ToF32,
            add=P.F32AddV2, mul=P.F32MulV2, fma=P.F32FmaV2, sub_ftz=P.F32SubFtzV2, mul_ftz=P.F32MulFtzV2, fma_ftz=P.F32FmaFtzV2,
            e4m3=F32ToE4m3Sat)


def word_steps(B) -> M.Steps:
    return M.Steps(B, WORD, lambda bits: B.call(const(32, bits)), lambda: B.call(const(16, 0)), 1)


def e4m3_steps(B) -> M.Steps:
    """`word_steps` whose operand words (``bf16``, ``zero16``) are e4m3."""
    return M.Steps(B, WORD, lambda bits: B.call(const(32, bits)), lambda: B.call(const(8, 0)), 1, bf16=E4M3)


def ctas_kv(batch: int, sms: int = 148, heads: int = 8, max_seq_len: int = 2048, top_k: int = 2048, step_kv: int = 128,
            dim_v: int = 512) -> int:
    """The bound NS on a launch's CTAs a row (`computeCtaAndClusterConfig`'s numCtasPerSeqKv) for ``batch`` one-token rows of
    eight-head CTAs: on the HV512 kernel, then, when it splits V's columns over CTAs, on that kernel again."""
    if heads % 8 or batch < 1:
        raise ValueError(f"ctas_kv: {heads} heads (eight a CTA) and {batch} rows")
    most = (min(max_seq_len, top_k) + 2 * step_kv - 1) // (2 * step_kv)

    def per_seq(y: int) -> int:
        return min(most, max(1, sms // (y * (heads // 8) * batch)))

    ns = per_seq(1)
    if ns <= 1:
        return 1
    corr = 1 if batch == 1 else 2
    total = ns * (heads // 8) * batch
    if total * corr <= sms:
        ns = per_seq(dim_v // (128 if total * 2 * corr <= sms else 256))
    return ns


def cta_tiles(T: int, NS: int, BN: int) -> list[tuple[int, int]]:
    """The tile ranges [t0, t1) of a row's CTAs over its T keys, in CTA order; a CTA past the row's tiles is empty (t0 == t1)."""
    if T < 1 or NS < 1:
        raise ValueError(f"SparseMlaBlackwellHead: T={T} keys over NS={NS} CTAs")
    tiles = -(-T // BN)
    n = min(tiles, NS)
    per = -(-tiles // n)
    return [(min(c * per, tiles), min((c + 1) * per, tiles)) for c in range(n)]


#: keys a Dots unit scores at most, and the widest column block a Values unit takes
DOT_KEYS, COLS = 64, 256


def cols(DV: int) -> int:
    """The columns of each of a head's Values units."""
    return math.gcd(DV, COLS)


def lane_of(k: int) -> tuple[int, int]:
    """Key k's lane sum of a tile and its place in that lane's four."""
    return WARP_LANES * (k // 32) + k % 8, (k % 32) // 8


def _dots_type(S, bf16=BF16, f32=F32):
    return ((("q_nope", Array(S.DV, bf16)), ("q_rope", Array(S.DR, bf16)), ("kv", Array(S.NK, Array(S.DR + S.DV, bf16)))),
            Array(S.NK, f32))


@composite("SparseMlaBlackwellDots", 1, ["DR", "DV", "NK", "DOT"], _dots_type, conformance=_CONF)
def SparseMlaBlackwellDots(B, S, q_nope, q_rope, kv):
    """The scores of NK keys: each the bf16 k16 chain over [q_nope | q_rope] . [kv_c | k_pe] from +0 (`DotBf16_v2{K = DV + DR}`)."""
    if S.DR % 16 or S.DV % 16 or S.NK < 1:
        raise ValueError(f"SparseMlaBlackwellDots: DR={S.DR}, DV={S.DV} must be multiples of 16 and NK={S.NK} >= 1")
    q = Coll(Array(S.DR + S.DV, BF16), concat([q_nope.refs, q_rope.refs]))
    dot = bind(DotBf16V2, K=S.DR + S.DV, DOT=S.DOT)
    return array_of([B.call(dot, q, kv[c]) for c in range(S.NK)])


def softmax(st: M.Steps, S, s, m_prev=None, l_prev=None, e4m3: bool = False):
    """`SparseMlaBlackwellSoftmax`'s body on the scores ``s`` of a tile's NVIS visible keys; ``e4m3``, the e4m3 kernels': P
    times 448 (its offset fma(m_use, -scale_log2, log2 448), FFMA2) and e4m3(P)."""
    NVIS, FIRST, BN = S.NVIS, S.FIRST, S.BN
    if BN % 32 or not 1 <= NVIS <= BN:
        raise ValueError(f"SparseMlaBlackwellSoftmax: BN={BN} must be a multiple of 32 and 1 <= NVIS={NVIS} <= BN")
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
    scale = st.word(M.scale_log2_bits(S.SCALE))
    neg_scale = st.word(M.scale_log2_bits(S.SCALE) ^ 0x80000000)
    neg_ms = st.fma(m_use, neg_scale, st.word(LOG2_P_MAX)) if e4m3 else st.mul(m_use, neg_scale)
    p = [st.ex2((st.fma_ftz if lane_of(c)[1] == 0 else st.fma)(s[c], scale, neg_ms)) for c in range(NVIS)]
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


def _softmax_type(S, bf16=BF16, f32=F32):
    NL = WARP_LANES * S.BN // 32
    state = () if S.FIRST else (("m_prev", f32), ("l_prev", Array(NL, f32)))
    return ((("s", Array(S.NVIS, f32)),) + state, Tuple(f32, Array(NL, f32), Array(S.NVIS, bf16), *(() if S.FIRST else (f32,))))


@composite("SparseMlaBlackwellSoftmax", 1, ["NVIS", "FIRST", "BN", "SCALE"], _softmax_type, conformance=_CONF)
def SparseMlaBlackwellSoftmax(B, S, s, m_prev=None, l_prev=None):
    """A tile's online softmax on its NVIS visible keys' scores (the rest masked), from the running max and lanes before it or,
    FIRST, a CTA's first tile, from (-FLT_MAX, +0): the running max, the lanes, bf16(P) of each visible key and, past the first,
    the correction every column of O takes."""
    return softmax(word_steps(B), S, s, m_prev, l_prev)


def _values_type(S, bf16=BF16, f32=F32):
    state = () if S.FIRST else (("corr", f32), ("o_prev", Array(S.G, f32)))
    return ((("pb", Array(S.NVIS, bf16)), ("kv", Array(S.NVIS, Array(S.G, bf16)))) + state, Array(S.G, f32))


@composite("SparseMlaBlackwellValues", 1, ["NVIS", "FIRST", "BN", "DOT", "G", "C"], _values_type, conformance=_CONF)
def SparseMlaBlackwellValues(B, S, pb, kv, corr=None, o_prev=None):
    """G columns of a tile's O: those columns of the O before times the correction (zero in a CTA's first tile), then += bf16(P)
    kv_c over the tile's BN / 16 k-steps, each issued, the keys past NVIS zero rows.  Unit C reads columns [C G, (C + 1) G) of
    the keys' kv_c and of the O before."""
    if S.BN % 16 or not 1 <= S.NVIS <= S.BN or S.G < 1 or S.C < 0:
        raise ValueError(f"SparseMlaBlackwellValues: BN={S.BN} must be a multiple of 16, 1 <= NVIS={S.NVIS} <= BN, G={S.G} >= 1 "
                         f"and C={S.C} >= 0")
    st = word_steps(B)
    return array_of(M.values(st, S, S.DOT, pb, M._padded(st, kv, S.NVIS, S.BN, S.G), corr, o_prev, S.G, every_step=True))


def lane_sum(st: M.Steps, l) -> object:
    """A CTA's sum of its lanes: each warp's ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)), then the warps in order; one
    lane is the sum (the ragged prefill's running sum, `ragged_mha_trtllm`)."""
    if len(l) == 1:
        return l[0]
    tot = None
    for w in range(len(l) // WARP_LANES):
        v = [l[WARP_LANES * w + i] for i in range(WARP_LANES)]
        part = st.add(st.add(st.add(v[0], v[4]), st.add(v[2], v[6])), st.add(st.add(v[1], v[5]), st.add(v[3], v[7])))
        tot = part if tot is None else st.add(tot, part)
    return tot


def _end_type(S, f32=F32, bf16=BF16):
    return (("l", Array(S.NL, f32)), ("o", Array(S.DV, f32))), Array(S.DV, bf16)


@composite("SparseMlaBlackwellEnd", 1, ["NL", "DV"], _end_type, conformance=_CONF)
def SparseMlaBlackwellEnd(B, S, l, o):
    """The persistent kernel's epilogue on a row's one CTA: bf16(o * rcp(`lane_sum`)) (MUFU.RCP.FTZ, FMUL2)."""
    st = word_steps(B)
    inv = st.rcp(lane_sum(st, l))
    return B.batch(WORD["cvt"], B.batch(WORD["mul"], o, inv, axes=(0, None)), axes=(0,))


def _split_end_type(S, f32=F32, bf16=BF16):
    return (("l", Array(S.NL, f32)), ("o", Array(S.DV, f32))), Tuple(f32, Array(S.DV, bf16))


@composite("SparseMlaBlackwellSplitEnd", 1, ["NL", "DV"], _split_end_type, conformance=_CONF)
def SparseMlaBlackwellSplitEnd(B, S, l, o):
    """A CTA's end in the multi-CTA kernel: its `lane_sum` and bf16(o), what it writes for the merge (beside its running max)."""
    return tuple_of(lane_sum(word_steps(B), l), B.batch(WORD["cvt"], o, axes=(0,)))


def merge(st: M.Steps, S, m, l, o, gain: int | None = None):
    """`SparseMlaBlackwellMerge`'s body; with ``gain``, the inverse is ftz(rcp(l) * gain) (the e4m3 kernels' 448)."""
    B, N, DV = st.B, S.NSPLIT, S.DV
    if N < 1:
        raise ValueError(f"SparseMlaBlackwellMerge: NSPLIT={N}")
    scale, zero = st.word(M.scale_log2_bits(S.SCALE)), st.word(0)
    mr, lr, acc = st.word(NEG_MAX), zero, array_of([zero] * DV)
    for i in range(N):
        m_new = st.max(m[i], mr)
        a = st.ex2(st.mul_ftz(st.sub_ftz(mr, m_new), scale))
        b = st.ex2(st.mul_ftz(st.sub_ftz(m[i], m_new), scale))
        lr = st.fma_ftz(a, lr, st.mul_ftz(l[i], b))
        acc = B.batch(WORD["fma"], B.batch(WORD["widen"], o[i], axes=(0,)), b, B.batch(WORD["mul"], acc, a, axes=(0, None)),
                      axes=(0, None, 0))
        mr = m_new
    if N % 4:
        last = B.batch(WORD["widen"], o[N - 1], axes=(0,))
        for _ in range(4 - N % 4):
            acc = B.batch(WORD["fma"], last, zero, acc, axes=(0, None, 0))
    inv = st.rcp(lr)
    if gain is not None:
        inv = st.mul_ftz(inv, st.word(gain))
    return B.batch(WORD["cvt"], B.batch(WORD["mul"], acc, inv, axes=(0, None)), axes=(0,))


def _merge_type(S, f32=F32, bf16=BF16):
    return ((("m", Array(S.NSPLIT, f32)), ("l", Array(S.NSPLIT, f32)), ("o", Array(S.NSPLIT, Array(S.DV, bf16)))),
            Array(S.DV, bf16))


@composite("SparseMlaBlackwellMerge", 1, ["NSPLIT", "DV", "SCALE"], _merge_type, conformance=_CONF)
def SparseMlaBlackwellMerge(B, S, m, l, o):
    """The multi-CTA kernel's merge of a row's NSPLIT CTAs in CTA order (the module docstring's recurrence; a pad past a multiple
    of four adds the last CTA's O at weight +0), then bf16(acc * rcp(l)).  An empty CTA is (-FLT_MAX, +0, +0)."""
    return merge(word_steps(B), S, m, l, o)


class Family(NamedTuple):
    """One cache dtype's units: ``elem`` its q and KV words, ``end_keys`` the statics its two ends take beside NL and DV."""
    dots: object
    softmax: object
    values: object
    end: object
    split_end: object
    merge: object
    elem: Value
    end_keys: tuple[str, ...]


def head(st: M.Steps, S, q_nope, q_rope, kv, fam: Family):
    """`SparseMlaBlackwellHead`'s body (``fam`` its units): `head_chain`'s units, called."""
    B, T, NS, DR, DV, BN = st.B, S.T, S.NS, S.DR, S.DV, S.BN
    G, NL, ctas = cols(DV), WARP_LANES * BN // 32, cta_tiles(T, NS, BN)
    nb = DV // G
    ends = {k: getattr(S, k) for k in fam.end_keys}

    def run(t0: int, t1: int):
        m = l = None
        o: list = [None] * nb
        for t in range(t0, t1):
            lo, hi = t * BN, min(T, (t + 1) * BN)
            first = t == t0
            s = []
            for k in range(lo, hi, DOT_KEYS):
                nk = min(hi, k + DOT_KEYS) - k
                s += list(B.call(bind(fam.dots, DR=DR, DV=DV, NK=nk, DOT=S.DOT), q_nope, q_rope, kv[k:k + nk]))
            sm = bind(fam.softmax, NVIS=hi - lo, FIRST=first, BN=BN, SCALE=S.SCALE)
            r = B.call(sm, array_of(s)) if first else B.call(sm, array_of(s), m, l)
            m, l, pb = r[0], r[1], r[2]
            for c in range(nb):
                vals = bind(fam.values, NVIS=hi - lo, FIRST=first, BN=BN, DOT=S.DOT, G=G, C=c)
                rows = Coll(Array(hi - lo, Array(G, fam.elem)), concat([kv[k][c * G:(c + 1) * G].refs for k in range(lo, hi)]))
                o[c] = B.call(vals, pb, rows) if first else B.call(vals, pb, rows, r[3], o[c])
        return m, l, o

    if NS == 1:
        _, l, o = run(*ctas[0])
        end = bind(fam.end, NL=NL, DV=G, **ends)
        return concat_cols(st, [B.call(end, l, o[c]) for c in range(nb)], DV)
    ms, ls, os = [], [[] for _ in range(nb)], [[] for _ in range(nb)]
    for t0, t1 in ctas:
        if t0 == t1:
            ms.append(st.word(NEG_MAX))
            for c in range(nb):
                ls[c].append(st.word(0))
                os[c].append(array_of([st.zero16()] * G))
            continue
        m, l, o = run(t0, t1)
        ms.append(m)
        for c in range(nb):
            e = B.call(bind(fam.split_end, NL=NL, DV=G, **ends), l, o[c])
            ls[c].append(e[0])
            os[c].append(e[1])
    mg = bind(fam.merge, NSPLIT=len(ctas), DV=G, SCALE=S.SCALE)
    return concat_cols(st, [B.call(mg, array_of(ms), array_of(ls[c]), array_of(os[c])) for c in range(nb)], DV)


def concat_cols(st: M.Steps, parts: list, DV: int):
    return Coll(Array(DV, st.bf16), concat([p.refs for p in parts]))


def _head_type(S, elem=BF16):
    return ((("q_nope", Array(S.DV, elem)), ("q_rope", Array(S.DR, elem)), ("kv", Array(S.T, Array(S.DR + S.DV, elem)))),
            Array(S.DV, BF16))


@composite("SparseMlaBlackwellHead", 1, ["T", "NS", "DR", "DV", "BN", "DOT", "SCALE"], _head_type, conformance=_CONF)
def SparseMlaBlackwellHead(B, S, q_nope, q_rope, kv):
    """One query head over its row's T selected KV rows under a launch's CTA bound NS (`ctas_kv`): each CTA's tiles
    (`cta_tiles`), each its `SparseMlaBlackwellDots_v1`, `SparseMlaBlackwellSoftmax_v1` and `SparseMlaBlackwellValues_v1` on
    each column block; on each column block, at NS = 1 `SparseMlaBlackwellEnd_v1`, else each CTA's
    `SparseMlaBlackwellSplitEnd_v1` and `SparseMlaBlackwellMerge_v1` over them."""
    return head(word_steps(B), S, q_nope, q_rope, kv, BF16_UNITS)


def _mla_type(S, elem=BF16):
    return ((("q_nope", Array(S.NH, Array(S.DV, elem))), ("q_rope", Array(S.NH, Array(S.DR, elem))),
             ("kv", Array(S.T, Array(S.DR + S.DV, elem)))), Array(S.NH, Array(S.DV, BF16)))


@composite("SparseMlaBlackwell", 1, ["T", "NS", "NH", "DR", "DV", "BN", "DOT", "SCALE"], _mla_type, conformance=_CONF)
def SparseMlaBlackwell(B, S, q_nope, q_rope, kv):
    """One query token's NH heads over the same T selected rows: head h `SparseMlaBlackwellHead_v1` over q_nope[h], q_rope[h]."""
    hd = bind(SparseMlaBlackwellHead, T=S.T, NS=S.NS, DR=S.DR, DV=S.DV, BN=S.BN, DOT=S.DOT, SCALE=S.SCALE)
    return B.batch(hd, q_nope, q_rope, kv, axes=(0, 0, None))


# --- the FP8 cache ---------------------------------------------------------------------------------------------------------------

_B300_FP8 = EVIDENCE["glm53_b300_fp8_decode_capture"]
_CONF8 = ("exact-model-tested; B300 (cc 10.3, 148 SMs; vLLM d9105ea80, FlashInfer 0.6.18's trtllm-gen artifacts 2d6a5a02, the "
          "fmhaSm100f QkvE4m3OBfloat16 HQk576 HV512 sparse generation kernels): the sparse decode on the FP8 cache "
          "(glm53_b300_fp8_decode_dump_gpu, run {run_record}), twelve batch sizes of 1 to 128 rows (8 to 1 CTAs a row, and the decode "
          "graphs' 6, 12, 18 and 24), each at the served scales and at q_scale 0.625, k_scale 1.75, every one of the 3,129,344 words of "
          "6,112 (row, head) outputs equal; the other CTA bound, outputScale 1 and the bf16 kernel on the widened words each "
          "refuted (tests/program/data/sparse_mla_b300_fp8_decode.npz keeps three heads)").format(run_record=_B300_FP8["run_record"])


def _f32(x: float) -> int:
    return P.bits_of(np.float32(x))


@composite("SparseMlaBlackwellE4m3Dots", 1, ["DR", "DV", "NK", "DOT"], lambda S: _dots_type(S, bf16=E4M3), conformance=_CONF8)
def SparseMlaBlackwellE4m3Dots(B, S, q_nope, q_rope, kv):
    """The scores of NK keys on the FP8 cache: each the e4m3 k32 chain over [q_nope | q_rope] . [kv_c | k_pe] from +0 (`DOT`,
    UTCQMMA kind::f8f6f4)."""
    KW = S.DR + S.DV
    if KW % 32 or S.NK < 1:
        raise ValueError(f"SparseMlaBlackwellE4m3Dots: DR + DV = {KW} must be a multiple of 32 and NK={S.NK} >= 1")
    q = Coll(Array(KW, E4M3), concat([q_nope.refs, q_rope.refs]))
    zero, out = B.call(const(32, 0)), []
    for c in range(S.NK):
        acc = zero
        for s in range(KW // 32):
            acc = B.call(S.DOT, acc, q[32 * s:32 * s + 32], kv[c][32 * s:32 * s + 32])
        out.append(acc)
    return array_of(out)


@composite("SparseMlaBlackwellE4m3Softmax", 1, ["NVIS", "FIRST", "BN", "SCALE"], lambda S: _softmax_type(S, bf16=E4M3),
           conformance=_CONF8)
def SparseMlaBlackwellE4m3Softmax(B, S, s, m_prev=None, l_prev=None):
    """`SparseMlaBlackwellSoftmax_v1` with P = ex2(fma(s, scale_log2, fma(m_use, -scale_log2, log2 448))), 448 times its P (the
    lanes sum it in f32), and e4m3(P) (F2FP.SATFINITE.E4M3) for the values."""
    return softmax(word_steps(B), S, s, m_prev, l_prev, e4m3=True)


@composite("SparseMlaBlackwellE4m3Values", 1, ["NVIS", "FIRST", "BN", "DOT", "G", "C"], lambda S: _values_type(S, bf16=E4M3),
           conformance=_CONF8)
def SparseMlaBlackwellE4m3Values(B, S, pb, kv, corr=None, o_prev=None):
    """`SparseMlaBlackwellValues_v1` on e4m3(P) and the e4m3 kv_c: BN / 32 k32 steps (`DOT`), each issued."""
    if S.BN % 32 or not 1 <= S.NVIS <= S.BN or S.G < 1 or S.C < 0:
        raise ValueError(f"SparseMlaBlackwellE4m3Values: BN={S.BN} must be a multiple of 32, 1 <= NVIS={S.NVIS} <= BN, "
                         f"G={S.G} >= 1 and C={S.C} >= 0")
    st = e4m3_steps(B)
    return array_of(M.values(st, S, S.DOT, pb, M._padded(st, kv, S.NVIS, S.BN, S.G), corr, o_prev, S.G, every_step=True,
                             k=32))


def _scaled(B, o, f):
    return B.batch(WORD["cvt"], B.batch(WORD["mul"], o, f, axes=(0, None)), axes=(0,))


@composite("SparseMlaBlackwellE4m3End", 1, ["NL", "DV", "OSCALE"], _end_type, conformance=_CONF8)
def SparseMlaBlackwellE4m3End(B, S, l, o):
    """The persistent kernel's epilogue: bf16(o * ftz(rcp(`lane_sum`) * outputScale)), outputScale = OSCALE (bmm2) as f32."""
    st = word_steps(B)
    return _scaled(B, o, st.mul_ftz(st.rcp(lane_sum(st, l)), st.word(_f32(S.OSCALE))))


@composite("SparseMlaBlackwellE4m3SplitEnd", 1, ["NL", "DV", "OSCALE"], _split_end_type, conformance=_CONF8)
def SparseMlaBlackwellE4m3SplitEnd(B, S, l, o):
    """A CTA's end in the multi-CTA kernel: its `lane_sum` (448 times its P's) and bf16(o * ftz(rcp(448) * outputScale))."""
    st = word_steps(B)
    return tuple_of(lane_sum(st, l), _scaled(B, o, st.mul_ftz(st.rcp(st.word(P_MAX)), st.word(_f32(S.OSCALE)))))


@composite("SparseMlaBlackwellE4m3Merge", 1, ["NSPLIT", "DV", "SCALE"], _merge_type, conformance=_CONF8)
def SparseMlaBlackwellE4m3Merge(B, S, m, l, o):
    """`SparseMlaBlackwellMerge_v1` ending bf16(acc * ftz(rcp(l) * 448))."""
    return merge(word_steps(B), S, m, l, o, gain=P_MAX)


@composite("SparseMlaBlackwellE4m3Head", 1, ["T", "NS", "DR", "DV", "BN", "DOT", "SCALE", "OSCALE"],
           lambda S: _head_type(S, elem=E4M3), conformance=_CONF8)
def SparseMlaBlackwellE4m3Head(B, S, q_nope, q_rope, kv):
    """`SparseMlaBlackwellHead_v1` on the FP8 cache (e4m3 q and rows, bf16 out): its `SparseMlaBlackwellE4m3*_v1` units."""
    return head(word_steps(B), S, q_nope, q_rope, kv, E4M3_UNITS)


@composite("SparseMlaBlackwellE4m3", 1, ["T", "NS", "NH", "DR", "DV", "BN", "DOT", "SCALE", "OSCALE"],
           lambda S: _mla_type(S, elem=E4M3), conformance=_CONF8)
def SparseMlaBlackwellE4m3(B, S, q_nope, q_rope, kv):
    """One query token's NH heads on the FP8 cache: head h `SparseMlaBlackwellE4m3Head_v1` over q_nope[h], q_rope[h]."""
    hd = bind(SparseMlaBlackwellE4m3Head, T=S.T, NS=S.NS, DR=S.DR, DV=S.DV, BN=S.BN, DOT=S.DOT, SCALE=S.SCALE, OSCALE=S.OSCALE)
    return B.batch(hd, q_nope, q_rope, kv, axes=(0, 0, None))


BF16_UNITS = Family(SparseMlaBlackwellDots, SparseMlaBlackwellSoftmax, SparseMlaBlackwellValues, SparseMlaBlackwellEnd,
                    SparseMlaBlackwellSplitEnd, SparseMlaBlackwellMerge, BF16, ())
E4M3_UNITS = Family(SparseMlaBlackwellE4m3Dots, SparseMlaBlackwellE4m3Softmax, SparseMlaBlackwellE4m3Values,
                    SparseMlaBlackwellE4m3End, SparseMlaBlackwellE4m3SplitEnd, SparseMlaBlackwellE4m3Merge, E4M3, ("OSCALE",))
#: each head and token Definition's units, and whether it is a token's (NH heads)
_CUT = {SparseMlaBlackwell: (BF16_UNITS, True), SparseMlaBlackwellHead: (BF16_UNITS, False),
        SparseMlaBlackwellE4m3: (E4M3_UNITS, True), SparseMlaBlackwellE4m3Head: (E4M3_UNITS, False)}


def head_chain(row) -> list[tuple[object, int]]:
    """The units a `SparseMlaBlackwell_v1`, `SparseMlaBlackwellHead_v1` or e4m3 binding ``row`` is cut into (its body's Calls),
    each Definition bound and how many of it."""
    defn = getattr(row, "defn", None)
    if defn not in _CUT:
        raise ValueError(f"head_chain cuts a SparseMlaBlackwell[E4m3]_v1 or SparseMlaBlackwell[E4m3]Head_v1 binding, not {row!r}")
    fam, token = _CUT[defn]
    S = row.bindings
    T, NS, DR, DV, BN = (int(S[k]) for k in ("T", "NS", "DR", "DV", "BN"))
    NH = int(S["NH"]) if token else 1
    G, NL = cols(DV), WARP_LANES * BN // 32
    nb, ends = DV // G, {k: S[k] for k in fam.end_keys}
    out: list[tuple[object, int]] = []
    ctas = cta_tiles(T, NS, BN)
    for t0, t1 in ctas:
        for t in range(t0, t1):
            lo, hi = t * BN, min(T, (t + 1) * BN)
            out += [(bind(fam.dots, DR=DR, DV=DV, NK=min(hi, k + DOT_KEYS) - k, DOT=S["DOT"]), NH)
                    for k in range(lo, hi, DOT_KEYS)]
            out.append((bind(fam.softmax, NVIS=hi - lo, FIRST=t == t0, BN=BN, SCALE=S["SCALE"]), NH))
            out += [(bind(fam.values, NVIS=hi - lo, FIRST=t == t0, BN=BN, DOT=S["DOT"], G=G, C=c), NH) for c in range(nb)]
        if NS > 1 and t0 < t1:
            out.append((bind(fam.split_end, NL=NL, DV=G, **ends), NH * nb))
    end = (bind(fam.end, NL=NL, DV=G, **ends) if NS == 1 else bind(fam.merge, NSPLIT=len(ctas), DV=G, SCALE=S["SCALE"]))
    return M.merged(out + [(end, NH * nb)])


SPARSE_MLA_BLACKWELL_COMPOSITES = [SparseMlaBlackwellDots, SparseMlaBlackwellSoftmax, SparseMlaBlackwellValues,
                                   SparseMlaBlackwellEnd, SparseMlaBlackwellSplitEnd, SparseMlaBlackwellMerge, SparseMlaBlackwellHead,
                                   SparseMlaBlackwell, SparseMlaBlackwellE4m3Dots, SparseMlaBlackwellE4m3Softmax,
                                   SparseMlaBlackwellE4m3Values, SparseMlaBlackwellE4m3End, SparseMlaBlackwellE4m3SplitEnd,
                                   SparseMlaBlackwellE4m3Merge, SparseMlaBlackwellE4m3Head, SparseMlaBlackwellE4m3]
#: each family serving stages as its cut, never whole (circuit-check's ``block`` holds each unit to the Flock block)
CUTS = {name: head_chain for name in ("SparseMlaBlackwell_v1", "SparseMlaBlackwellHead_v1", "SparseMlaBlackwellE4m3_v1",
                                      "SparseMlaBlackwellE4m3Head_v1")}
