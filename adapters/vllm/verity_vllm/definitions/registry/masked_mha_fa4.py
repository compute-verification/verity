"""[GLM-5.3] Masked MHA prefill past `TOPK` keys as a B300 runs it: vLLM d9105ea80's `SparseMLACommonImpl._run_masked_mha` (cc 10.x,
`FLASHINFER_MLA_SPARSE`), the CuTe DSL kernel `sm100_hd256_2cta_fmha_forward` (vLLM's vendored flash_attn cute, `mask_mod` the
row's top-k set as bits), bf16, qk 256 = 192 nope + 64 rope, v 256, scale 256^-0.5.

The route (vllm/model_executor/layers/attention/mla_attention.py, `_use_sparse_mha`): a step with a prefill past `index_topk` keys
runs its prefills here when `_use_masked_mha` admits the step's max query length q and max sequence length L
(`_MASKED_MHA_THRESHOLDS[(256, 256)]["FLASHINFER_MLA_SPARSE"][8]`: without context L <= 64K; with context the first (L_max, q_min)
of (20K, 4K), (24K, 8K), (32K, 16K), (48K, 32K), (56K, 40K), (64K, 48K), (72K, 56K) with L <= L_max, q >= q_min) and the mask
workspace fits (`_masked_mha_workspace_fits`: batch x q padded to its tile x ceil(max(q, chunk keys) / 32) words, rounded to 4, at
most 32M); else they are rows of the sparse decode (`sparse_mla_trtllm`).  At 8192-token chunks that leaves a prefill with context
here only at L <= 20K with q >= 4096 or L <= 24K with q >= 8192.  Without context a row runs causal over its new rows; with context the new rows run causal
over themselves and each context chunk non-causal, both with lse, and `merge_attn_states` (`MergeAttnStates_v1`) merges them, a
prefill without context taking the prefix (+0, -inf).  A row's keys are its top-k set: the mask is a set of bits, so no order of
the selector's reaches the kernel.

A row (query token x head) over the T keys of its range (causal: its position + 1) and their mask bits, read from the source and
its PTX: 128-key blocks in ascending order, every block of the range visited; S the bf16 k16 chain over [q_nope | q_rope] .
[k_nope | k_pe] from +0 (`SparseMlaDotsTrtllm_v1`), a masked key -inf; m = max over the block from the running max (-inf at
first; the kernel's `max.NaN.f32` tree, here `fmaxf` in key order: a NaN score makes the row's every output word NaN and its lse
-inf under either, and no other operand tells them apart), m_safe = m == -inf ? 0 : m; P = ex2(fma(s, scale_log2, (0 - m_safe) * scale_log2)), MUFU.EX2 on keys
whose place c in the block has c >= 96 or c mod 32 mod 14 < 8, the rest `Ex2Poly3_v1`; corr = ex2(scale_log2 * (m_prev -
m_safe)); the block's sum over four packed accumulators, one a 32-key fragment, the first seeded (l corr / 2, l corr / 2), key
pairs in ascending order, then ((a0 + a1) + (a2 + a3)) per half and lo + hi; O = O * corr + bf16(P) V over the block's eight k16
steps (`SparseMlaValuesTrtllm_v1`; O from +0 at the first block).  The end is bf16(O * (1 / l)), 0 for l zero or NaN, and
the lse fma(scale, m, lg2(l) * ln2), -inf there.  Nothing flushes but MUFU.  Keys past T in the last block are -inf, which
adds +0 to its sums and its P V steps.

Registered functions (all `Name_v1`):
  Ex2Poly3                                           (x: f32) -> f32: FA4's ex2 by its degree-3 polynomial
  MaskedMhaSoftmaxFa4{NVIS,FIRST,BN,SCALE}           (s: NVIS f32, mask: NVIS bits, m, l) -> (m, l, pb: NVIS bf16, corr): a
                                                     block's softmax (FIRST takes no state and returns no corr)
  MaskedMhaEndFa4{DV,SCALE,LSE}                      (m, l, o: DV f32) -> DV bf16 (LSE: and the lse)
  MaskedMhaHeadFa4{T,DN,DR,DV,BN,DOT,SCALE,LSE}      (q, k: T x (DN+DR), v: T x DV, mask: T bits) -> DV bf16 (LSE: and lse)
  MaskedMhaFa4{T,NH,DN,DR,DV,BN,DOT,SCALE,LSE}       (q: NH x (DN+DR), k: T x NH x (DN+DR), v: T x NH x DV, mask: T bits)
                                                     -> NH x DV (LSE: and NH lse): one query token's heads, one mask
  MaskedMhaContextFa4{C,T,NH,DN,DR,DV,BN,DOT,SCALE}  (q, kc, vc, k, v, mask: C + T bits) -> NH x DV: a token with C
                                                     keys of context (none at C = 0), mask[0:C] the context's and mask[C:] the
                                                     new rows'
"""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind, composite
from verity.circuits.ops.scalar import BitNot, BitOr, F32BitsShl23, F32Eq, F32Fmaxf, I32Add, I32Eq
from verity.circuits.refs import array_of, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.evidence import entry
from verity_vllm.definitions.registry import hopper
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry import ragged_mha_trtllm as R
from verity_vllm.definitions.registry import sparse_mla as M
from verity_vllm.definitions.registry import sparse_mla_trtllm as X
from verity_vllm.definitions.registry.moe import F32FmaRmV2
from verity_vllm.definitions.registry.prims import BF16, BIT, F32
from verity_vllm.definitions.registry.sparse_mla_split import MufuLg2Ftz

_B300 = entry("glm53_b300_prefill_capture", (10, 3))
_CONF = ("exact-model-tested; B300 (cc 10.3; vLLM d9105ea80's vendored FA4 hd256 2-CTA forward kernel): property "
         "glm53_b300_prefill_capture (record {record}, run {run_record}), 17 masked prefills of 2049 to 32768 keys (varlen, and "
         "contexts of 2048 to 16384 with 4096 or 8192 new), every one of the 360,288,256 output, lse and merged words equal to the "
         "kernel's twin, and 131 sampled rows to the Definitions; TRT-LLM's twin refuted on 77 rows (tests/program/data keeps two "
         "heads); the Build refuses the masked route by name (`vllm_dsa_dense.MASKED_REFUSED`), so no Program binds these "
         "Definitions").format(record=_B300["record"], run_record=_B300["run_record"])

NEG_INF, ONE, HALF, LN2 = 0xFF800000, 0x3F800000, 0x3F000000, 0x3F317218
#: ex2_emulation_2's clamp, its rounding constant 2^23 + 2^22 and its polynomial's coefficients from degree 1 to 3 (utils.POLY_EX2)
CLAMP, ROUND = 0xC2FE0000, 0x4B400000
POLY = (0x3F31F519, 0x3E6906A4, 0x3D9DF09D)
#: the kernel's ex2_emu_freq, ex2_emu_res and ex2 fragment (the hd256 2-CTA tuning, `_TUNING_CONFIG`)
EMU_FREQ, EMU_RES, FRAG = 14, 6, 32
ACCS = 4

#: GLM-5.3 at TP8 on cc 10.x: as `ragged_mha_trtllm.RAGGED_MHA_TRTLLM_GLM53`, FA4's 128-key blocks
MASKED_MHA_FA4_GLM53 = {"NH": 8, "DN": 192, "DR": 64, "DV": 256, "BN": 128, "DOT": hopper.HopperBF16WgmmaDot16,
                              "SCALE": 0.0625}

WORD = dict(X.WORD, sub=P.F32SubV2, div=P.F32DivV2, fmax=F32Fmaxf, fma_rm=F32FmaRmV2, shl23=F32BitsShl23, iadd=I32Add,
            feq=F32Eq, ieq=I32Eq, bor=BitOr, bnot=BitNot, lg2=MufuLg2Ftz)


def word_steps(B) -> M.Steps:
    return R.word_steps(B, WORD)


def emulated(c: int, BN: int) -> bool:
    """Whether the kernel computes the ex2 of place c of a block of BN by `Ex2Poly3_v1` (else MUFU.EX2)."""
    j, k = c // FRAG, (c % FRAG) & ~1
    return j < BN // FRAG - 1 and k % EMU_FREQ >= EMU_FREQ - EMU_RES


@composite("Ex2Poly3", 1, [], lambda S: ((("x", F32),), F32), conformance=_CONF)
def Ex2Poly3(B, S, x):
    """`ex2_emulation_2`: x clamped at -127 (`max.f32`), r = x + (2^23 + 2^22) rounded down (`add.rm`, here `fma.rm` by 1),
    f = x - (r - (2^23 + 2^22)), the polynomial 1 + f (c1 + f (c2 + f c3)) by `fma.rn`, and its bits plus r's shifted by 23."""
    st = word_steps(B)
    xc = st.fmax(x, st.word(CLAMP))
    r = st.fma_rm(xc, st.word(ONE), st.word(ROUND))
    f = st.sub(xc, st.sub(r, st.word(ROUND)))
    o = st.word(POLY[2])
    for c in (POLY[1], POLY[0], ONE):
        o = st.fma(o, f, st.word(c))
    return st.iadd(st.shl23(r), o)


def block_sum(st: M.Steps, p, NVIS: int, seed):
    """The block's sum of its NVIS keys' P (`p`): fragment f's accumulator over its key pairs, the first seeded by ``seed`` (None:
    from +0) in both halves, then their reduction."""
    acc = [[seed, seed]] + [[None, None] for _ in range(ACCS - 1)]
    for c in range(NVIS):
        a, h = acc[c // FRAG], c % 2
        a[h] = p[c] if a[h] is None else st.add(a[h], p[c])
    zero = st.word(0)
    half = [[zero if a[h] is None else a[h] for a in acc] for h in range(2)]
    red = [st.add(st.add(x[0], x[1]), st.add(x[2], x[3])) for x in half]
    return st.add(red[0], red[1])


def softmax(st: M.Steps, S, s, mask, m_prev=None, l_prev=None):
    """`MaskedMhaSoftmaxFa4`'s body on a block's NVIS keys' scores ``s`` and mask bits."""
    NVIS, FIRST, BN = S.NVIS, S.FIRST, S.BN
    if BN != ACCS * FRAG or not 1 <= NVIS <= BN:
        raise ValueError(f"MaskedMhaSoftmaxFa4: BN={BN} must be {ACCS * FRAG} and 1 <= NVIS={NVIS} <= BN")
    B = st.B
    ninf = st.word(NEG_INF)
    sm = [st.sel(mask[c], s[c], ninf) for c in range(NVIS)]
    m = ninf if FIRST else m_prev
    for c in range(NVIS):
        m = st.fmax(m, sm[c])
    safe = st.sel(st.ieq(m, ninf), st.word(0), m)
    sc = st.word(M.scale_log2_bits(S.SCALE))
    minus = st.mul(st.sub(st.word(0), safe), sc)
    x = [st.fma(sm[c], sc, minus) for c in range(NVIS)]
    p = [B.call(Ex2Poly3, x[c]) if emulated(c, BN) else st.ex2(x[c]) for c in range(NVIS)]
    pb = array_of([st.cvt(v) for v in p])
    if FIRST:
        return tuple_of(m, block_sum(st, p, NVIS, None), pb)
    corr = st.ex2(st.mul(sc, st.sub(m_prev, safe)))
    seed = st.mul(l_prev, st.mul(corr, st.word(HALF)))
    return tuple_of(m, block_sum(st, p, NVIS, seed), pb, corr)


def _softmax_type(S, bf16=BF16, f32=F32):
    state = () if S.FIRST else (("m_prev", f32), ("l_prev", f32))
    return ((("s", Array(S.NVIS, f32)), ("mask", Array(S.NVIS, BIT))) + state,
            Tuple(f32, f32, Array(S.NVIS, bf16), *(() if S.FIRST else (f32,))))


@composite("MaskedMhaSoftmaxFa4", 1, ["NVIS", "FIRST", "BN", "SCALE"], _softmax_type, conformance=_CONF)
def MaskedMhaSoftmaxFa4(B, S, s, mask, m_prev=None, l_prev=None):
    """A block's online softmax on the scores of its NVIS keys in the row's range, a key whose mask bit is 0 at -inf, from the
    running max and sum before it or, FIRST, the row's first block, from (-inf, +0): the running max, the running sum, bf16(P)
    of each key and, past the first, the correction every column of O takes."""
    return softmax(word_steps(B), S, s, mask, m_prev, l_prev)


def _end_type(S, f32=F32, bf16=BF16):
    out = Tuple(Array(S.DV, bf16), f32) if S.LSE else Array(S.DV, bf16)
    return (("m", f32), ("l", f32), ("o", Array(S.DV, f32))), out


@composite("MaskedMhaEndFa4", 1, ["DV", "SCALE", "LSE"], _end_type, conformance=_CONF)
def MaskedMhaEndFa4(B, S, m, l, o):
    """A row's end: bf16(o * (1 / l)) (`div.rn`, `mul.f32x2`), 0 in place of 1 / l when l is zero or NaN; LSE also
    fma(scale, m, lg2(l) * ln2), -inf there."""
    st = word_steps(B)
    zero = st.word(0)
    bad = st.bor(st.feq(l, zero), st.bnot(st.feq(l, l)))
    inv = st.sel(bad, zero, st.div(st.word(ONE), l))
    out = B.batch(WORD["cvt"], B.batch(WORD["mul"], o, inv, axes=(0, None)), axes=(0,))
    if not S.LSE:
        return out
    scale = P.bits_of(np.float32(S.SCALE))
    lse = st.sel(bad, st.word(NEG_INF), st.fma(st.word(scale), m, st.mul(st.lg2(l), st.word(LN2))))
    return tuple_of(out, lse)


def head(st: M.Steps, S, q, k, v, mask):
    """`MaskedMhaHeadFa4`'s body: `head_chain`'s units, called."""
    m, l, o = R.tiles(st, S, MaskedMhaSoftmaxFa4, q, k, v, mask)
    return st.B.call(bind(MaskedMhaEndFa4, DV=S.DV, SCALE=S.SCALE, LSE=S.LSE), m, l, o)


@composite("MaskedMhaHeadFa4", 1, R.HEAD_STATICS, lambda S: R.head_type(S, (("mask", Array(S.T, BIT)),)), conformance=_CONF)
def MaskedMhaHeadFa4(B, S, q, k, v, mask):
    """One query head over the T keys of its row's range and their mask bits: each block's `SparseMlaDotsTrtllm_v1` units,
    `MaskedMhaSoftmaxFa4_v1` and `SparseMlaValuesTrtllm_v1{G = DV}`, then `MaskedMhaEndFa4_v1`."""
    return head(word_steps(B), S, q, k, v, mask)


@composite("MaskedMhaFa4", 1, ["T", "NH"] + R.HEAD_STATICS[1:], lambda S: R.token_type(S, (("mask", Array(S.T, BIT)),)),
           conformance=_CONF)
def MaskedMhaFa4(B, S, q, k, v, mask):
    """One query token's NH heads over its row's T keys and one mask (head h reads column h of k and v): `MaskedMhaHeadFa4_v1`
    each."""
    r = R.heads(B, S, MaskedMhaHeadFa4, S.T, S.LSE, q, k, v, mask)
    return tuple_of(*r) if S.LSE else r


@composite("MaskedMhaContextFa4", 1, ["C", "T", "NH", "DN", "DR", "DV", "BN", "DOT", "SCALE"],
           lambda S: R.context_type(S, (("mask", Array(S.C + S.T, BIT)),)), conformance=_CONF)
def MaskedMhaContextFa4(B, S, q, *ops):
    """A token at position T - 1 of its new rows with C keys of context: `MergeAttnStates_v1{NH, DV}` of its heads over the context
    (the prefix, `MaskedMhaHeadFa4_v1{T = C, LSE}` on mask[0:C]; at C = 0 vLLM's (+0, -inf)) and over its new rows (the
    suffix, on mask[C:C + T])."""
    if S.C < 0:
        raise ValueError(f"MaskedMhaContextFa4: C={S.C} keys of context")
    return R.context(B, S, MaskedMhaHeadFa4, q, ops)


def head_chain(row) -> list[tuple[object, int]]:
    """The units a `MaskedMhaFa4*_v1` binding ``row`` is cut into (its body's Calls), each Definition bound and how many."""
    return R.chain(row, (MaskedMhaHeadFa4, MaskedMhaFa4, MaskedMhaContextFa4), MaskedMhaSoftmaxFa4,
                   lambda S, with_lse: bind(MaskedMhaEndFa4, DV=int(S["DV"]), SCALE=S["SCALE"], LSE=with_lse))


MASKED_MHA_FA4_COMPOSITES = [Ex2Poly3, MaskedMhaSoftmaxFa4, MaskedMhaEndFa4, MaskedMhaHeadFa4,
                                   MaskedMhaFa4, MaskedMhaContextFa4]
#: each family serving stages as its cut, never whole (circuit-check's ``block`` holds each unit to the Flock block)
CUTS = {"MaskedMhaHeadFa4_v1": head_chain, "MaskedMhaFa4_v1": head_chain, "MaskedMhaContextFa4_v1": head_chain}
