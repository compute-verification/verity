"""[GLM-5.3] Sparse MLA decode attention over the indexer's selected keys, as a B300 runs it: vLLM d9105ea80's
`FLASHINFER_MLA_SPARSE` on cc 10.x, FlashInfer 0.6.18's TRT-LLM-gen `fmhaSm100f` generation kernels (flashinfer-cubin 0.6.18), bf16
KV cache.

The backend (vllm/platforms/cuda.py): on capability 10 with a bf16 cache and at most 16 heads a rank, `FLASHINFER_MLA_SPARSE` is
the first sparse candidate; its cc 10.x path takes no fp8_ds_mla cache.  Decode and MTP tokens (the reorder threshold, spec as
decode) are rows of one `trtllm_batch_decode_with_kv_cache_mla` call (flashinfer_mla_sparse.py `forward_mqa`): q = [ql_nope 512 |
q_pe 64], one query token a batch row, page size 1, the row's top-k indices its block table, `seq_lens` its valid count,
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

Registered functions (all `Name_v1`):
  SparseMlaBlackwellTile{DR,DV,NVIS,FIRST,BN,DOT,SCALE}   (q: DV+DR bf16, kv: BN x (DV+DR) bf16, m, l[32], o[DV]) -> (m, l[32],
                                                          o[DV]); a CTA's first tile (FIRST) takes q and kv only
  SparseMlaBlackwellSplitEnd{NL,DV}                       (l[NL], o[DV]) -> (l, DV bf16): a CTA's sum and partial O
  SparseMlaBlackwellMerge{NSPLIT,DV,SCALE}                (m: NSPLIT f32, l: NSPLIT f32, o: NSPLIT x DV bf16) -> DV bf16
  SparseMlaBlackwellEnd{NL,DV}                            (l[NL], o[DV]) -> DV bf16: the persistent kernel's epilogue
  SparseMlaBlackwellHead{T,NS,DR,DV,BN,DOT,SCALE}         (q_nope: DV bf16, q_rope: DR bf16, kv: T x (DV+DR) bf16) -> DV bf16
  SparseMlaBlackwell{T,NS,NH,DR,DV,BN,DOT,SCALE}          (q_nope: NH x DV, q_rope: NH x DR, kv: T x (DV+DR)) -> NH x DV bf16
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.ops.gemm import DotBf16 as DotBf16V2
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import I32Eq, SelectF32
from verity.circuits.refs import Coll, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.registry import hopper
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry.prims import BF16, F32

_CONF = ("model-untested: read from the SASS of flashinfer-cubin 0.6.18's fmhaSm100f HQk576 HV512 sparse generation kernels and "
         "FlashInfer 0.6.18's fmhaKernels.cuh; tests/properties/glm53_dsa_capture_gpu.py is its hardware check on a B300 (cc 10.3)")

NEG_MAX = 0xFF7FFFFF
WARP_LANES = 8

#: GLM-5.3 at TP8 on cc 10.x: 8 heads a rank, rope 64, latent 512, the kernel's tileSizeKv, the UTCHMMA bf16 k16 step, scale 1/16
SPARSE_MLA_BLACKWELL_GLM53 = {"NH": 8, "DR": 64, "DV": 512, "BN": 128, "DOT": hopper.HopperBF16WgmmaDot16, "SCALE": 0.0625}

WORD = dict(max=P.F32Max, ex2=P.MufuEx2Ftz, rcp=P.MufuRcpFtz, eq=I32Eq, sel=SelectF32, cvt=P.F2fpBf16, widen=P.Bf16ToF32,
            add=P.F32AddV2, mul=P.F32MulV2, fma=P.F32FmaV2, sub_ftz=P.F32SubFtzV2, mul_ftz=P.F32MulFtzV2, fma_ftz=P.F32FmaFtzV2)


def word_steps(B) -> M.Steps:
    return M.Steps(B, WORD, lambda bits: B.call(const(32, bits)), lambda: B.call(const(16, 0)), 1)


def ctas_kv(batch: int, sms: int = 148, heads: int = 8, max_seq_len: int = 2048, top_k: int = 2048, step_kv: int = 128,
            dim_v: int = 512) -> int:
    """The bound NS on a launch's CTAs a row (`computeCtaAndClusterConfig`'s numCtasPerSeqKv) for ``batch`` one-token rows of
    eight-head CTAs: on the HV512 kernel, then, when it splits V's columns over CTAs, on that kernel again."""
    if heads % 8 or batch < 1:
        raise ValueError(f"ctas_kv: {heads} heads (eight a CTA) and {batch} rows")
    cap = (min(max_seq_len, top_k) + 2 * step_kv - 1) // (2 * step_kv)

    def per_seq(y: int) -> int:
        return min(cap, max(1, sms // (y * (heads // 8) * batch)))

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


def check_tile_statics(DR: int, DV: int, NVIS: int, BN: int) -> None:
    if DR % 16 or DV % 16 or BN % 32 or not 1 <= NVIS <= BN:
        raise ValueError(f"SparseMlaBlackwellTile: DR={DR}, DV={DV} must be multiples of 16, BN={BN} of 32, 1 <= NVIS={NVIS} <= BN")


def lane_of(k: int) -> tuple[int, int]:
    """Key k's lane sum of a tile and its place in that lane's four."""
    return WARP_LANES * (k // 32) + k % 8, (k % 32) // 8


def tile(st: M.Steps, S, dot, DOT, q, kv, m_prev=None, l_prev=None, o_prev=None):
    """`SparseMlaBlackwellTile`'s body: ``dot`` the S chain (`DotBf16{K = DV + DR}`), ``DOT`` the P V step."""
    B, DR, DV, NVIS, FIRST, BN = st.B, S.DR, S.DV, S.NVIS, S.FIRST, S.BN
    check_tile_statics(DR, DV, NVIS, BN)
    KW = DR + DV
    s = [B.call(dot, q, kv[c]) for c in range(NVIS)]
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
    neg_ms = st.mul(m_use, st.word(M.scale_log2_bits(S.SCALE) ^ 0x80000000))
    p = [(st.fma_ftz if lane_of(c)[1] == 0 else st.fma)(s[c], scale, neg_ms) for c in range(NVIS)]
    p = [st.ex2(x) for x in p]
    corr = None if FIRST else st.ex2(st.mul(st.add(m_prev, st.sub_ftz(st.word(0x80000000), m_new)), scale))
    lanes = []
    for ln in range(WARP_LANES * BN // 32):
        keys = [32 * (ln // WARP_LANES) + 8 * j + ln % WARP_LANES for j in range(4)]
        acc = (p[keys[0]] if keys[0] < NVIS else zero) if FIRST else st.fma(corr, l_prev[ln], p[keys[0]] if keys[0] < NVIS else zero)
        for k in keys[1:]:
            if k < NVIS:
                acc = st.add(acc, p[k])
        lanes.append(acc)
    pb = [st.cvt(x) for x in p]
    o = [zero] * DV if FIRST else [st.mul(o_prev[d], corr) for d in range(DV)]
    for ks in range(BN // 16):
        k0 = 16 * ks
        prow = Coll(Array(16, st.bf16), concat([(pb[k0 + j] if k0 + j < NVIS else st.zero16()).refs for j in range(16)]))
        vt = Coll(Array(DV, Array(16, st.bf16)), concat([strided_view(kv, k0 * KW + d, 1, KW, 1, 16) for d in range(DV)]))
        o = list(B.batch(DOT, array_of(o), prow, vt, axes=(0, None, 0)))
    return tuple_of(m_new, array_of(lanes), array_of(o))


def _tile_type(S, bf16=BF16, f32=F32):
    KW, NL = S.DR + S.DV, WARP_LANES * S.BN // 32
    state = () if S.FIRST else (("m_prev", f32), ("l_prev", Array(NL, f32)), ("o_prev", Array(S.DV, f32)))
    return ((("q", Array(KW, bf16)), ("kv", Array(S.BN, Array(KW, bf16)))) + state, Tuple(f32, Array(NL, f32), Array(S.DV, f32)))


@composite("SparseMlaBlackwellTile", 1, ["DR", "DV", "NVIS", "FIRST", "BN", "DOT", "SCALE"], _tile_type, conformance=_CONF)
def SparseMlaBlackwellTile(B, S, q, kv, m_prev=None, l_prev=None, o_prev=None):
    """One BN-key tile of the TRT-LLM-gen sparse MLA kernel's online softmax for one head (the module docstring's steps), its NVIS
    visible keys first and the rest zero rows; FIRST: a CTA's first tile, from (-FLT_MAX, +0, +0)."""
    return tile(word_steps(B), S, bind(DotBf16V2, K=S.DR + S.DV, DOT=S.DOT), S.DOT, q, kv, m_prev, l_prev, o_prev)


def lane_sum(st: M.Steps, l) -> object:
    """A CTA's sum of its lanes: each warp's ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)), then the warps in order."""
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


def merge(st: M.Steps, S, m, l, o):
    """`SparseMlaBlackwellMerge`'s body."""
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
    return B.batch(WORD["cvt"], B.batch(WORD["mul"], acc, inv, axes=(0, None)), axes=(0,))


def _merge_type(S, f32=F32, bf16=BF16):
    return ((("m", Array(S.NSPLIT, f32)), ("l", Array(S.NSPLIT, f32)), ("o", Array(S.NSPLIT, Array(S.DV, bf16)))),
            Array(S.DV, bf16))


@composite("SparseMlaBlackwellMerge", 1, ["NSPLIT", "DV", "SCALE"], _merge_type, conformance=_CONF)
def SparseMlaBlackwellMerge(B, S, m, l, o):
    """The multi-CTA kernel's merge of a row's NSPLIT CTAs in CTA order (the module docstring's recurrence; a pad past a multiple
    of four adds the last CTA's O at weight +0), then bf16(acc * rcp(l)).  An empty CTA is (-FLT_MAX, +0, +0)."""
    return merge(word_steps(B), S, m, l, o)


def head(st: M.Steps, S, q_nope, q_rope, kv):
    """`SparseMlaBlackwellHead`'s body."""
    B, T, NS, DR, DV, BN = st.B, S.T, S.NS, S.DR, S.DV, S.BN
    KW, NL = DR + DV, WARP_LANES * BN // 32
    q = Coll(Array(KW, st.bf16), concat([q_nope.refs, q_rope.refs]))

    def run(t0: int, t1: int):
        m = l = o = None
        for t in range(t0, t1):
            lo, hi = t * BN, min(T, (t + 1) * BN)
            kvb = M._padded(st, kv[lo:hi], hi - lo, BN, KW)
            fn = bind(SparseMlaBlackwellTile, DR=DR, DV=DV, NVIS=hi - lo, FIRST=t == t0, BN=BN, DOT=S.DOT, SCALE=S.SCALE)
            r = B.call(fn, q, kvb) if t == t0 else B.call(fn, q, kvb, m, l, o)
            m, l, o = r[0], r[1], r[2]
        return m, l, o

    ctas = cta_tiles(T, NS, BN)
    if NS == 1:
        _, l, o = run(*ctas[0])
        return B.call(bind(SparseMlaBlackwellEnd, NL=NL, DV=DV), l, o)
    ms, ls, os = [], [], []
    for t0, t1 in ctas:
        if t0 == t1:
            ms.append(st.word(NEG_MAX))
            ls.append(st.word(0))
            os.append(array_of([st.zero16()] * DV))
            continue
        m, l, o = run(t0, t1)
        e = B.call(bind(SparseMlaBlackwellSplitEnd, NL=NL, DV=DV), l, o)
        ms.append(m)
        ls.append(e[0])
        os.append(e[1])
    return B.call(bind(SparseMlaBlackwellMerge, NSPLIT=len(ctas), DV=DV, SCALE=S.SCALE), array_of(ms), array_of(ls), array_of(os))


def _head_type(S, bf16=BF16):
    return ((("q_nope", Array(S.DV, bf16)), ("q_rope", Array(S.DR, bf16)), ("kv", Array(S.T, Array(S.DR + S.DV, bf16)))),
            Array(S.DV, bf16))


@composite("SparseMlaBlackwellHead", 1, ["T", "NS", "DR", "DV", "BN", "DOT", "SCALE"], _head_type, conformance=_CONF)
def SparseMlaBlackwellHead(B, S, q_nope, q_rope, kv):
    """One query head over its row's T selected KV rows under a launch's CTA bound NS (`ctas_kv`): each CTA's tiles
    (`cta_tiles`) as `SparseMlaBlackwellTile_v1`s, the last partial one zero-padded; at NS = 1 `SparseMlaBlackwellEnd_v1`,
    else each CTA's `SparseMlaBlackwellSplitEnd_v1` and `SparseMlaBlackwellMerge_v1` over them."""
    return head(word_steps(B), S, q_nope, q_rope, kv)


def _mla_type(S, bf16=BF16):
    return ((("q_nope", Array(S.NH, Array(S.DV, bf16))), ("q_rope", Array(S.NH, Array(S.DR, bf16))),
             ("kv", Array(S.T, Array(S.DR + S.DV, bf16)))), Array(S.NH, Array(S.DV, bf16)))


@composite("SparseMlaBlackwell", 1, ["T", "NS", "NH", "DR", "DV", "BN", "DOT", "SCALE"], _mla_type, conformance=_CONF)
def SparseMlaBlackwell(B, S, q_nope, q_rope, kv):
    """One query token's NH heads over the same T selected rows: head h `SparseMlaBlackwellHead_v1` over q_nope[h], q_rope[h]."""
    hd = bind(SparseMlaBlackwellHead, T=S.T, NS=S.NS, DR=S.DR, DV=S.DV, BN=S.BN, DOT=S.DOT, SCALE=S.SCALE)
    return B.batch(hd, q_nope, q_rope, kv, axes=(0, 0, None))


SPARSE_MLA_BLACKWELL_COMPOSITES = [SparseMlaBlackwellTile, SparseMlaBlackwellEnd, SparseMlaBlackwellSplitEnd,
                                   SparseMlaBlackwellMerge, SparseMlaBlackwellHead, SparseMlaBlackwell]
