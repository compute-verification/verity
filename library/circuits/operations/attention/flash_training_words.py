"""torch's FlashAttention-2 forward as a training step runs it on cc 12.0, on words: `aten._scaled_dot_product_flash_attention` (causal,
no dropout, the default scale) of bf16 values, torch's `pytorch_flash` kernels, one Definition per head.

    FlashTrainingFirst_v1{D,BN,NVIS}         a row's first visited key block, its diagonal one: NVIS keys visible, the rest masked
    FlashTrainingBlock_v1{D,BN}              a full key block after the first, from the running max, lane sums and accumulator
    FlashTrainingRow_v1{D,BN,NB,NVIS}        a query row of `flash_fwd_kernel` over NB blocks, the diagonal one first, then NB - 2
                                        down to 0: O (bf16) and the LSE
    FlashTrainingHead_v1{T,D,BN}             a head of T rows of `flash_fwd_kernel` (BM = BN)
    FlashTrainingPart_v1{D,BN,NVIS}          one split of `flash_fwd_splitkv_kernel`, one block: its O (f32, normalized) and LSE
    FlashTrainingCombine_v1{D}               `flash_fwd_splitkv_combine_kernel` over the four splits
    FlashTrainingSplitRow_v1{D,BN,NS,NVIS}   a query row over its NS non-empty splits (the last one its diagonal block) and the combine
    FlashTrainingSplitHead_v1{T,D,BN}        a head of T = 4 BN rows in four splits

torch builds these kernels without fast math, so every f32 operation is the GPU's without flush-to-zero: FADD, FMUL, FFMA, FMNMX,
`ex2.approx.f32` (`Exp2F32_v1{ex2_approx}`) and the combine's `expf` (`ExpF32_v1{cuda_expf}`).  The serving kernels flush and contract the
exponent (`flash_words`); these don't.  A block's scores are `DotBf16_v2{D, HopperBF16WgmmaDot16}`, a masked key's -inf; its
max is FMNMX over the visible scores (and -inf once if a key is masked); past the first block the max folds in the running one
and the rescale `ex2((m_prev - m) * L)` reads it unguarded (FA2's `Check_inf` is off past the masking step); each probability is
`ex2(s * L - guard(m) * L)`, an FMUL then an FADD, a masked one +0; lane j of four sums the probabilities of columns c with
(c mod 8) div 2 = j in ascending c, the first add past the first block contracted with the rescale; P V is `D` k16 chains over
the block's every key, a masked key's V row read (+0 times an inf is a NaN).  The row's end: total (l0 + l2) + (l1 + l3); a
total of 0 or NaN reads 1 as its inverse and +inf as its LSE (-inf as a split's), else O = o * RN(1 / total) and LSE =
fma(m, D^-0.5, lg2(total) * ln 2) (the total is at least 1 then, so MUFU.LG2's flush is never reached).  The combine: lmax =
FMNMX of the splits' LSEs, guarded; e_s = expf(lse_s - lmax); lsum = (e0 + e2) + (e1 + e3); LSE = +inf at a lsum of 0 or NaN,
else logf(lsum) + lmax (lsum is at least 1, so `logf`'s flush is never reached); O = bf16 of the ascending fma chain of
expf(lse_s - LSE) times the split's O.  An empty split is O 0 and LSE -inf.
"""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind, composite
from verity.circuits.ops import fp32 as F
from verity.circuits.ops import scalar as SC
from verity.circuits.ops.gemm import DotBf16 as DotBf16V2
from verity.circuits.ops.prims import ZERO32, F2fpBf16, HopperBF16WgmmaDot16, const
from verity.circuits.refs import Affine, Coll, Explicit, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.attention.flash_words import ZERO16, scale_log2_bits
from operations.math import libdevice as MD
from operations.math.primitives import NvLogfV2 as LOGF
from operations.math.words import BF16, F32, word

__all__ = ["CAPTURED", "SPLITS", "FlashTrainingBlock", "FlashTrainingCombine", "FlashTrainingFirst", "FlashTrainingHead",
           "FlashTrainingPart", "FlashTrainingRow", "FlashTrainingSplitHead", "FlashTrainingSplitRow", "launch", "on_bits"]

EX2, EXPF = word(MD.Exp2F32, routine="ex2_approx"), word(MD.ExpF32, routine="cuda_expf")
LG2 = word(MD.SpecialFunctionLog2F32)
NEG_INF = 0xFF800000
CONFORMANCE = "exact-model-tested"

#: the split-KV kernel's split count at every shape it serves here
SPLITS = 4
POS_INF, ONE, LN2 = 0x7F800000, 0x3F800000, 0x3F317218

#: torch's flash attention forward at each (B, H, T, D) the capture covers, on 188 SMs: four splits of one block of 256 keys
#: each where B * H * T / 128 < 0.8 * 188 (`flash_fwd_splitkv_kernel` and its combine), else `flash_fwd_kernel` at BM = BN = 128
CAPTURED = {(2, 8, 1024, 64): ("split", 256), (2, 12, 1024, 64): ("unsplit", 128), (2, 16, 1024, 64): ("unsplit", 128),
              (2, 24, 1024, 64): ("unsplit", 128)}

def _refuse(b: dict) -> str | None:
    D, BN, NVIS, NB, NS = (b.get(n) for n in ("D", "BN", "NVIS", "NB", "NS"))
    if D is not None and (D < 16 or D % 16):
        return f"D = {D}: the scores are whole k16 steps (D a positive multiple of 16)"
    if BN is not None and (BN < 16 or BN % 16):
        return f"BN = {BN}: P V is whole k16 steps over the block's keys (BN a positive multiple of 16)"
    if NVIS is not None and BN is not None and not 1 <= NVIS <= BN:
        return f"NVIS = {NVIS}: a row's diagonal block shows 1 to BN = {BN} keys"
    if NB is not None and NB < 1:
        return f"NB = {NB}: a row visits at least its diagonal block"
    if NS is not None and not 1 <= NS <= SPLITS:
        return f"NS = {NS}: a row has 1 to {SPLITS} non-empty splits"
    return None


def _refuse_head(b: dict) -> str | None:
    T, BN = b.get("T"), b.get("BN")
    if T is not None and BN is not None and (T < BN or T % BN):
        return f"T = {T}: the head is whole blocks of BN = {BN} rows"
    return _refuse(b)


def _refuse_split_head(b: dict) -> str | None:
    T, BN = b.get("T"), b.get("BN")
    if T is not None and BN is not None and T != SPLITS * BN:
        return f"T = {T}: the split head is {SPLITS} splits of one block of BN = {BN} keys"
    return _refuse(b)


def _c(B, bits: int):
    return B.call(const(32, bits))


def _sub(B, a, b):
    """a - b: FADD of a and b negated."""
    return B.call(F.F32AddV2, a, B.call(SC.F32Neg, b))


def _bad(B, x):
    """x is 0 or NaN."""
    return B.call(SC.BitOr, B.call(SC.F32Eq, x, B.call(ZERO32)), B.call(SC.BitNot, B.call(SC.F32Eq, x, x)))


def _zeros(B, n: int, zero=None):
    z = zero if zero is not None else B.call(ZERO32)
    return Coll(Array(n, F32), concat([z.refs] * n))


def _block(B, D: int, BN: int, NVIS: int, first: bool, q, k, v, m_prev=None, l_prev=None, o_prev=None):
    L = _c(B, scale_log2_bits(D))
    dot = bind(DotBf16V2, K=D, DOT=HopperBF16WgmmaDot16)
    s = [B.call(dot, q, k[c]) for c in range(NVIS)]
    tmax = s[0]
    for c in range(1, NVIS):
        tmax = B.call(SC.F32Fmaxf, tmax, s[c])
    if NVIS < BN:
        tmax = B.call(SC.F32Fmaxf, tmax, _c(B, NEG_INF))
    m = tmax if first else B.call(SC.F32Fmaxf, m_prev, tmax)
    if not first:
        f = B.call(EX2, B.call(F.F32MulV2, _sub(B, m_prev, m), L))
    ms = B.call(F.F32MulV2, B.call(F.GuardNegInfZero, m), L)
    p = [B.call(EX2, _sub(B, B.call(F.F32MulV2, s[c], L), ms)) for c in range(NVIS)]
    zero = None
    lanes = []
    for ln in range(4):
        cols = [c for c in range(NVIS) if (c % 8) // 2 == ln]
        if not first:
            acc = B.call(F.F32FmaV2, l_prev[ln], f, p[cols[0]])
        elif cols:
            acc = p[cols[0]]
        else:
            zero = zero if zero is not None else B.call(ZERO32)
            acc = zero
        for c in cols[1:]:
            acc = B.call(F.F32AddV2, acc, p[c])
        lanes.append(acc)
    pb = [B.call(F2fpBf16, x) for x in p]
    if NVIS < BN:
        pb += [B.call(ZERO16)] * (BN - NVIS)
    o = _zeros(B, D, zero) if first else B.batch(F.F32MulV2, o_prev, f, axes=(0, None))
    for ks in range(BN // 16):
        k0 = 16 * ks
        prow = Coll(Array(16, BF16), concat([pb[k0 + j].refs for j in range(16)]))
        vblk = v[k0:k0 + 16]
        vt = strided_view(vblk, 0, 16, 1, D, 16 * D) if isinstance(vblk.refs, Affine) else \
            Explicit(tuple(vblk.refs[j * D + d] for d in range(D) for j in range(16)))
        o = B.batch(HopperBF16WgmmaDot16, o, prow, Coll(Array(D, Array(16, BF16)), vt), axes=(0, None, 0))
    return tuple_of(m, array_of(lanes), o)


def _end(B, D: int, st, bad_word: int):
    """A row's (or a split's) state -> (o / total, LSE), `bad_word` the LSE at a total of 0 or NaN."""
    m, l, o = st[0], st[1], st[2]
    tot = B.call(F.F32AddV2, B.call(F.F32AddV2, l[0], l[2]), B.call(F.F32AddV2, l[1], l[3]))
    bad = _bad(B, tot)
    one = _c(B, ONE)
    inv = B.call(SC.SelectF32, bad, one, B.call(F.F32DivV2, one, tot))
    lg = B.call(F.F32MulV2, B.call(LG2, tot), _c(B, LN2))
    lse = B.call(F.F32FmaV2, m, _c(B, F.bits_of(np.float32(D ** -0.5))), lg)
    return B.batch(F.F32MulV2, o, inv, axes=(0, None)), B.call(SC.SelectF32, bad, _c(B, bad_word), lse)


def _block_type(S, state: bool):
    kv = Array(S.BN, Array(S.D, BF16))
    params = (("q", Array(S.D, BF16)), ("k", kv), ("v", kv))
    if state:
        params += (("m_prev", F32), ("l_prev", Array(4, F32)), ("o_prev", Array(S.D, F32)))
    return params, Tuple(F32, Array(4, F32), Array(S.D, F32))


def _row_type(S, n: int):
    kv = Array(n, Array(S.D, BF16))
    return (("q", Array(S.D, BF16)), ("k", kv), ("v", kv)), Tuple(Array(S.D, BF16), F32)


def _head_type(S):
    rows = Array(S.T, Array(S.D, BF16))
    return (("q", rows), ("k", rows), ("v", rows)), Tuple(rows, Array(S.T, F32))


@composite("FlashTrainingFirst", 1, ["D", "BN", "NVIS"], lambda S: _block_type(S, False), conformance=CONFORMANCE, refuse=_refuse)
def FlashTrainingFirst(B, S, q, k, v):
    """A row's first visited block, its diagonal one: keys 0..NVIS-1 of the block visible, the rest masked.  Returns the max,
    the four lane sums and the unnormalized accumulator."""
    return _block(B, S.D, S.BN, S.NVIS, True, q, k, v)


@composite("FlashTrainingBlock", 1, ["D", "BN"], lambda S: _block_type(S, True), conformance=CONFORMANCE, refuse=_refuse)
def FlashTrainingBlock(B, S, q, k, v, m_prev, l_prev, o_prev):
    """A full key block after a row's first: the running max, lane sums and accumulator in, the same out."""
    return _block(B, S.D, S.BN, S.BN, False, q, k, v, m_prev, l_prev, o_prev)


@composite("FlashTrainingRow", 1, ["D", "BN", "NB", "NVIS"], lambda S: _row_type(S, S.NB * S.BN),
           conformance=CONFORMANCE, refuse=_refuse)
def FlashTrainingRow(B, S, q, k, v):
    """A query row over keys 0..NB*BN-1: `FlashTrainingFirst_v1{NVIS}` on block NB - 1, `FlashTrainingBlock_v1` on NB - 2 down to 0, then
    O = bf16(o / total) and the LSE (+inf at a total of 0 or NaN)."""
    D, BN, NB = S.D, S.BN, S.NB
    lo = (NB - 1) * BN
    st = B.call(bind(FlashTrainingFirst, D=D, BN=BN, NVIS=S.NVIS), q, k[lo:lo + BN], v[lo:lo + BN])
    block = bind(FlashTrainingBlock, D=D, BN=BN)
    for b in range(NB - 2, -1, -1):
        st = B.call(block, q, k[b * BN:(b + 1) * BN], v[b * BN:(b + 1) * BN], st[0], st[1], st[2])
    o, lse = _end(B, D, st, POS_INF)
    return tuple_of(B.batch(F2fpBf16, o, axes=(0,)), lse)


@composite("FlashTrainingHead", 1, ["T", "D", "BN"], _head_type, conformance=CONFORMANCE, refuse=_refuse_head)
def FlashTrainingHead(B, S, q, k, v):
    """Causal attention of a head's T rows: row r is `FlashTrainingRow_v1{NB = r div BN + 1, NVIS = r mod BN + 1}` over keys
    0..NB*BN-1.  Returns O (T rows) and the LSE (T words)."""
    outs, lses = [], []
    for r in range(S.T):
        nb = r // S.BN + 1
        y = B.call(bind(FlashTrainingRow, D=S.D, BN=S.BN, NB=nb, NVIS=r % S.BN + 1), q[r], k[0:nb * S.BN], v[0:nb * S.BN])
        outs.append(y[0])
        lses.append(y[1])
    return tuple_of(array_of(outs), array_of(lses))


@composite("FlashTrainingPart", 1, ["D", "BN", "NVIS"],
           lambda S: (_block_type(S, False)[0], Tuple(Array(S.D, F32), F32)), conformance=CONFORMANCE, refuse=_refuse)
def FlashTrainingPart(B, S, q, k, v):
    """One split of one block (`FlashTrainingFirst_v1{NVIS}`): its O normalized, in f32, and its LSE (-inf at a total of 0 or
    NaN)."""
    st = B.call(bind(FlashTrainingFirst, D=S.D, BN=S.BN, NVIS=S.NVIS), q, k, v)
    o, lse = _end(B, S.D, st, 0xFF800000)
    return tuple_of(o, lse)


@composite("FlashTrainingCombine", 1, ["D"],
           lambda S: ((("o", Array(SPLITS, Array(S.D, F32))), ("lse", Array(SPLITS, F32))), Tuple(Array(S.D, BF16), F32)),
           conformance=CONFORMANCE, refuse=_refuse)
def FlashTrainingCombine(B, S, o, lse):
    """The four splits' O and LSE -> the row's O (bf16) and LSE."""
    lmax = lse[0]
    for s in range(1, SPLITS):
        lmax = B.call(SC.F32Fmaxf, lmax, lse[s])
    lmax = B.call(F.GuardNegInfZero, lmax)
    e = [B.call(EXPF, _sub(B, lse[s], lmax)) for s in range(SPLITS)]
    lsum = B.call(F.F32AddV2, B.call(F.F32AddV2, e[0], e[2]), B.call(F.F32AddV2, e[1], e[3]))
    logsum = B.call(SC.SelectF32, _bad(B, lsum), _c(B, POS_INF), B.call(F.F32AddV2, B.call(LOGF, lsum), lmax))
    acc = _zeros(B, S.D)
    for s in range(SPLITS):
        acc = B.batch(F.F32FmaV2, B.call(EXPF, _sub(B, lse[s], logsum)), o[s], acc, axes=(None, 0, 0))
    return tuple_of(B.batch(F2fpBf16, acc, axes=(0,)), logsum)


@composite("FlashTrainingSplitRow", 1, ["D", "BN", "NS", "NVIS"], lambda S: _row_type(S, S.NS * S.BN),
           conformance=CONFORMANCE, refuse=_refuse)
def FlashTrainingSplitRow(B, S, q, k, v):
    """A query row over keys 0..NS*BN-1: split s < NS is `FlashTrainingPart_v1` on block s (NVIS keys visible in the last, all in the
    others), splits NS..3 empty, then `FlashTrainingCombine_v1`."""
    D, BN, NS = S.D, S.BN, S.NS
    parts = [B.call(bind(FlashTrainingPart, D=D, BN=BN, NVIS=S.NVIS if s == NS - 1 else BN), q, k[s * BN:(s + 1) * BN],
                    v[s * BN:(s + 1) * BN]) for s in range(NS)]
    os, ls = [p[0].refs for p in parts], [p[1].refs for p in parts]
    if NS < SPLITS:
        os += [_zeros(B, D).refs] * (SPLITS - NS)
        ls += [_c(B, NEG_INF).refs] * (SPLITS - NS)
    return B.call(bind(FlashTrainingCombine, D=D), Coll(Array(SPLITS, Array(D, F32)), concat(os)),
                  Coll(Array(SPLITS, F32), concat(ls)))


@composite("FlashTrainingSplitHead", 1, ["T", "D", "BN"], _head_type, conformance=CONFORMANCE, refuse=_refuse_split_head)
def FlashTrainingSplitHead(B, S, q, k, v):
    """Causal attention of a head's T = 4 BN rows in four splits: row r is `FlashTrainingSplitRow_v1{NS = r div BN + 1, NVIS =
    r mod BN + 1}` over keys 0..NS*BN-1."""
    outs, lses = [], []
    for r in range(S.T):
        ns = r // S.BN + 1
        y = B.call(bind(FlashTrainingSplitRow, D=S.D, BN=S.BN, NS=ns, NVIS=r % S.BN + 1), q[r], k[0:ns * S.BN],
                   v[0:ns * S.BN])
        outs.append(y[0])
        lses.append(y[1])
    return tuple_of(array_of(outs), array_of(lses))


def launch(B: int, H: int, T: int, D: int):
    """The head Definition of torch's flash attention forward at (B, H, T, D) on cc 12.0, bound (`CAPTURED`); ValueError at a
    shape the capture doesn't cover."""
    route = CAPTURED.get((B, H, T, D))
    if route is None:
        raise ValueError(f"(B, H, T, D) = {(B, H, T, D)} is not captured: torch's flash attention forward is fitted at "
                         f"{sorted(CAPTURED)}")
    kind, BN = route
    return bind(FlashTrainingSplitHead if kind == "split" else FlashTrainingHead, T=T, D=D, BN=BN)


def on_bits(name: str, b: dict):
    """The Boolean version of the word Definition ``name`` at the bindings ``b``: `flash`'s head Definition of the same gates."""
    from operations.attention import flash as X

    D, BN = b["D"], b.get("BN")
    split = (X.HEAD_SPLITS, 1)
    return {
        "FlashTrainingFirst": lambda: bind(X.FlashAttentionHeadTile, width=D, tile=BN, visible=b["NVIS"], first=True),
        "FlashTrainingBlock": lambda: bind(X.FlashAttentionHeadTile, width=D, tile=BN, visible=BN, first=False),
        "FlashTrainingRow": lambda: bind(X.FlashAttentionHeadRow, width=D, tile=BN, tiles=b["NB"], visible=b["NVIS"], split=None),
        "FlashTrainingHead": lambda: bind(X.FlashAttentionHead, keys=b["T"], width=D, tile=BN, split=None),
        "FlashTrainingPart": lambda: bind(X.FlashAttentionHeadSplit, width=D, tile=BN, visible=b["NVIS"]),
        "FlashTrainingCombine": lambda: bind(X.FlashAttentionHeadCombine, width=D),
        "FlashTrainingSplitRow": lambda: bind(X.FlashAttentionHeadRow, width=D, tile=BN, tiles=b["NS"], visible=b["NVIS"], split=split),
        "FlashTrainingSplitHead": lambda: bind(X.FlashAttentionHead, keys=b["T"], width=D, tile=BN, split=split),
    }[name]()
