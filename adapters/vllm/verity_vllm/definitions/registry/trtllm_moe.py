"""[GLM-5.3] The routed experts as vLLM d9105ea80 serves them on cc 10.x at its defaults: `TrtLlmFp8ExpertsMonolithic` ->
FlashInfer 0.6.18's `trtllm_fp8_block_scale_moe` (DeepSeekFp8, block [128, 128]), its own kernels JIT-built for sm_103a with
`-use_fast_math` (`gen_trtllm_gen_fused_moe_sm100_module`).  The call is routing -> GEMM1 (trtllm-gen cubin, e4m3 out with f32
per-128 scales) -> activation -> GEMM2 (cubin, bf16 out) -> finalize; this module holds the routing, activation and finalize
kernels as their SASS computes them.

Routing, `routingCustom` with `SigmoidBiasPreprocess` and `ScaledSumNormalizePostprocess` (DeepSeekV3 at one group): every launch
(`routingIndices{Block,DynBlock,BlockScores,HistogramScores,Cluster}Kernel<float, bf16, 256, 8>`, chosen by the token count) computes

    sig_i = FFMA.FTZ(MUFU.TANH(FMUL.FTZ(x_i, 0.5)), 0.5, 0.5)       `sigmoid_accurate` under fast math
    key_i = FADD.FTZ(sig_i, bias_i)                                  no -0 or non-finite normalisation
    top-k by the 64-bit key (TwiddleIn(key_i) << 32) | (65535 - i)   value descending, then lower expert first; a NaN key is the largest
    sum   = the warp butterfly over the TOPK slots' sig (FADD.FTZ, lane masks 16, 8, 4, 2, 1)
    w_k   = F2FP.BF16(FMUL.FTZ(FMUL.FTZ(sig_k, SCALE), MUFU.RCP(FADD.FTZ(sum, 1e-20))))

Activation, `activationDeepSeekKernel` (trtllm_fused_moe_dev_kernel.cu:236-374): one 128-column block of one permuted row of GEMM1's
output [a || b] (a the linear half, b the gated half), each half's words with that block's f32 scale:

    x1 = FMUL.FTZ(sa, f32(a)), x2 = FMUL.FTZ(sb, f32(b))
    out = FMUL.FTZ(x1, FMUL.FTZ(x2, MUFU.RCP(FADD.FTZ(MUFU.EX2(FMUL.FTZ(x2, -log2 e)), 1))))
    s = fmaxf(FMUL.FTZ(fmaxf-fold of |out|, 1/448), FLT_MIN);  q = e4m3 satfinite(FMUL.FTZ(MUFU.RCP(s), out))

Finalize, `finalizeKernel` and `finalizeKernelVecLoad` (dev_kernel.cu:678-1038; the second from 1184 blocks): per output word,
`acc = FFMA.FTZ(f32(w_k), f32(y_k), acc)` from +0 over the token's slots in order, then F2FP.BF16: the routing weight multiplies
GEMM2's bf16 output here, not inside a GEMM.

Registered functions (all `Name_v1`):
  TrtllmSigmoid                  (x: f32) -> f32
  TwiddleGt                      (a, b: f32) -> bit: TwiddleIn(a) > TwiddleIn(b), unsigned
  TrtllmArgmaxStep               (carry: (found, best, best_i, i), ok: bit, x: f32) -> (carry, best_i)
  TrtllmRouterFirst{E}           (s: E f32) -> i32
  TrtllmRouterNext{E}            (s: E f32, w: f32, e: i32) -> i32
  TrtllmRouterNorm{TOPK,SCALE}   (sig: TOPK f32) -> TOPK bf16
  TrtllmRouter{E,TOPK,SCALE}     (logits: E f32, bias: E f32) -> (w: TOPK bf16, ids: TOPK i32)
  TrtllmSwigluElem               (a: e4m3, sa: f32, b: e4m3, sb: f32) -> f32
  TrtllmSwigluFp8Group           (a: 128 e4m3, sa: f32, b: 128 e4m3, sb: f32) -> (q: 128 e4m3, s: f32)
  TrtllmSwigluFp8Block{I}        (q: 2I e4m3, s: 2I/128 f32) -> (q: I e4m3, s: I/128 f32)
  TrtllmFinalize{K}              (w: K bf16, y: K bf16) -> bf16
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.ops.prims import E4m3ToF32, F2fpBf16, F32ToE4m3Sat
from verity.circuits.ops.scalar import BitAnd, BitNot, BitOr, F32Fabs, F32Fmaxf
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry.fp8 import E4M3
from verity_vllm.definitions.registry.moe import WARP_BUTTERFLY, MoeRouterPickPair
from verity_vllm.definitions.registry.prims import BF16, BIT, F32, I32

GROUP = 128
C_HALF = b1.f32c(0.5)
C_ONE = b1.f32c(1.0)
C_NEG_LOG2E = b1.const(32, 0xBFB8AA3B)
C_INV_448 = b1.const(32, 0x3B124925)
C_FLT_MIN = b1.const(32, 0x00800000)
C_1EM20 = b1.f32c(1e-20)
C_M1 = b1.const(32, 0xFFFFFFFF)

_CONF = ("model-untested: read from the SASS of FlashInfer 0.6.18's fused-MoE module as vLLM d9105ea80 JIT-builds it for sm_103a "
         "(-use_fast_math) and from trtllm_fused_moe_dev_kernel.cu / RoutingCustomPolicy.cuh")


# ------------------------------------------------------------------------------------------------------------------ routing
@composite("TrtllmSigmoid", 1, [], lambda S: ((("x", F32),), F32), conformance=_CONF)
def TrtllmSigmoid(B, S, x):
    """`sigmoid_accurate(x) = 0.5f * tanhf(0.5f * x) + 0.5f` under fast math: FMUL.FTZ, MUFU.TANH, FFMA.FTZ."""
    half = B.call(C_HALF)
    return B.call(P.F32FmaFtzV2, B.call(P.MufuTanh, B.call(P.F32MulFtzV2, x, half)), half, half)


@composite("TwiddleGt", 1, [], lambda S: ((("a", F32), ("b", F32)), BIT), conformance="protocol-defined")
def TwiddleGt(B, S, a, b):
    """`TwiddleIn(a) > TwiddleIn(b)` as unsigned words, TwiddleIn(x) = sign(x) ? ~x : x | 2^31 (RoutingKernelTopK.cuh): the f32
    order with -0 below +0, a NaN with its sign clear above +inf and one with it set below -inf."""
    m1 = B.call(C_M1)
    sa, sb = B.call(P.I32Le, a, m1), B.call(P.I32Le, b, m1)
    a_lt_b, b_lt_a = B.call(BitNot, B.call(P.I32Le, b, a)), B.call(BitNot, B.call(P.I32Le, a, b))
    nsa, nsb = B.call(BitNot, sa), B.call(BitNot, sb)
    return B.call(BitOr, B.call(BitAnd, nsa, sb),
                  B.call(BitOr, B.call(BitAnd, B.call(BitAnd, sa, sb), a_lt_b), B.call(BitAnd, B.call(BitAnd, nsa, nsb), b_lt_a)))


@composite("TrtllmArgmaxStep", 1, [],
           lambda S: ((("carry", Tuple(BIT, F32, I32, I32)), ("ok", BIT), ("x", F32)), Tuple(Tuple(BIT, F32, I32, I32), I32)),
           conformance="protocol-defined")
def TrtllmArgmaxStep(B, S, carry, ok, x):
    """Over (found, best, best_i, i): take (x, i) iff ok and (nothing found yet or `TwiddleGt_v1(x, best)`; strict, so the lower
    index wins equal keys), then i += 1."""
    found, best, best_i, i = carry[0], carry[1], carry[2], carry[3]
    take = B.call(BitAnd, ok, B.call(BitOr, B.call(BitNot, found), B.call(TwiddleGt, x, best)))
    ni = B.call(P.SelectI32, take, i, best_i)
    return tuple_of(tuple_of(B.call(BitOr, found, ok), B.call(P.SelectF32, take, x, best), ni, B.call(P.I32Add, i, B.call(b1.const(32, 1)))), ni)


def _argmax(B, ok: list, s) -> Coll:
    E = len(ok)
    carry = tuple_of(B.call(b1.const(1, 0)), B.call(b1.ZERO32), B.call(b1.const(32, 0)), B.call(b1.const(32, 0)))
    return B.scan(TrtllmArgmaxStep, carry, xs=(Coll(Array(E, BIT), concat([o.refs for o in ok])), s))[0][2]


@composite("TrtllmRouterFirst", 1, ["E"], lambda S: ((("s", Array(S.E, F32)),), I32), conformance="protocol-defined")
def TrtllmRouterFirst(B, S, s):
    """Slot 0: the expert with the largest key, `TrtllmArgmaxStep_v1` over every expert."""
    one = B.call(b1.const(1, 1))
    return _argmax(B, [one] * S.E, s)


@composite("TrtllmRouterNext", 1, ["E"], lambda S: ((("s", Array(S.E, F32)), ("w", F32), ("e", I32)), I32),
           conformance="protocol-defined")
def TrtllmRouterNext(B, S, s, w, e):
    """Slot k from slot k-1's (w = s[e], e): the largest key among the experts after it in the 64-bit key order, `TwiddleGt_v1(w,
    s_i)`, or s_i the word w and i > e."""
    ok = []
    for i in range(S.E):
        ci = B.call(b1.const(32, i))
        same_after = B.call(BitAnd, B.call(P.I32Eq, s[i], w), B.call(BitNot, B.call(P.I32Le, ci, e)))
        ok.append(B.call(BitOr, B.call(TwiddleGt, w, s[i]), same_after))
    return _argmax(B, ok, s)


def _butterfly_lane0(B, z: list, add) -> Coll:
    """Lane 0 of `cg::reduce(warp, z, plus)` with lanes [0, len(z)) holding z and the rest +0, an add of a +0 lane dropped."""
    memo: dict = {}

    def lane(j: int, t: int):
        if j == 0:
            return z[t] if t < len(z) else None
        if (j, t) not in memo:
            a, b = lane(j - 1, t), lane(j - 1, t ^ WARP_BUTTERFLY[j - 1])
            memo[j, t] = a if b is None else b if a is None else B.call(add, a, b)
        return memo[j, t]

    return lane(len(WARP_BUTTERFLY), 0)


@composite("TrtllmRouterNorm", 1, ["TOPK", "SCALE"], lambda S: ((("sig", Array(S.TOPK, F32)),), Array(S.TOPK, BF16)),
           conformance=_CONF)
def TrtllmRouterNorm(B, S, sig):
    """`ScaledSumNormalizePostprocess` from the TOPK slots' sigmoids: sum by the warp butterfly (FADD.FTZ; a dropped +0 lane is
    exact, as no sigmoid is -0 or subnormal and a NaN one is already 0x7FFFFFFF), then `bf16((sig_k * SCALE) * rcp(sum + 1e-20))`."""
    if not 1 <= S.TOPK <= 32:
        raise ValueError("TOPK must be in [1, 32] (one warp lane per slot)")
    z = [sig[k] for k in range(S.TOPK)]
    r = B.call(P.MufuRcpFtz, B.call(P.F32AddFtzV2, _butterfly_lane0(B, z, P.F32AddFtzV2), B.call(C_1EM20)))
    scale = B.call(b1.f32c(S.SCALE))
    out = [B.call(F2fpBf16, B.call(P.F32MulFtzV2, B.call(P.F32MulFtzV2, z[k], scale), r)) for k in range(S.TOPK)]
    return Coll(Array(S.TOPK, BF16), concat([o.refs for o in out]))


@composite("TrtllmRouter", 1, ["E", "TOPK", "SCALE"],
           lambda S: ((("logits", Array(S.E, F32)), ("bias", Array(S.E, F32))), Tuple(Array(S.TOPK, BF16), Array(S.TOPK, I32))),
           conformance=_CONF)
def TrtllmRouter(B, S, logits, bias):
    """One token's routing from GateLinear's f32 logits and the f32 `e_score_correction_bias`: per expert `TrtllmSigmoid_v1` and the
    key FADD.FTZ(sig, bias); slot 0 `TrtllmRouterFirst_v1`, then `TrtllmRouterNext_v1`, each slot's key and sigmoid read by
    `MoeRouterPickPair_v1`; then `TrtllmRouterNorm_v1`.  Returns (expert weights, expert ids) in slot order."""
    if not 1 <= S.TOPK <= min(S.E, 32):
        raise ValueError("TOPK must be in [1, min(E, 32)]")
    sig = B.batch(TrtllmSigmoid, logits, axes=(0,))
    s = B.batch(P.F32AddFtzV2, sig, bias, axes=(0, 0))
    pick = bind(MoeRouterPickPair, E=S.E)
    ids = [B.call(bind(TrtllmRouterFirst, E=S.E), s)]
    pairs = [B.call(pick, s, sig, ids[0])]
    for _ in range(1, S.TOPK):
        ids.append(B.call(bind(TrtllmRouterNext, E=S.E), s, pairs[-1][0], ids[-1]))
        pairs.append(B.call(pick, s, sig, ids[-1]))
    w = B.call(bind(TrtllmRouterNorm, TOPK=S.TOPK, SCALE=S.SCALE), Coll(Array(S.TOPK, F32), concat([p[1].refs for p in pairs])))
    return tuple_of(w, Coll(Array(S.TOPK, I32), concat([i.refs for i in ids])))


# --------------------------------------------------------------------------------------------------------------- activation
@composite("TrtllmSwigluElem", 1, [], lambda S: ((("a", E4M3), ("sa", F32), ("b", E4M3), ("sb", F32)), F32), conformance=_CONF)
def TrtllmSwigluElem(B, S, a, sa, b, sb):
    """`silu(x2) * x1` under fast math with x1 = sa * f32(a), x2 = sb * f32(b): `x2 / (1 + expf(-x2))` is FMUL.FTZ(x2, MUFU.RCP(FADD.FTZ(
    MUFU.EX2(FMUL.FTZ(x2, -log2 e)), 1)))."""
    x1 = B.call(P.F32MulFtzV2, sa, B.call(E4m3ToF32, a))
    x2 = B.call(P.F32MulFtzV2, sb, B.call(E4m3ToF32, b))
    d = B.call(P.F32AddFtzV2, B.call(P.MufuEx2Ftz, B.call(P.F32MulFtzV2, x2, B.call(C_NEG_LOG2E))), B.call(C_ONE))
    return B.call(P.F32MulFtzV2, x1, B.call(P.F32MulFtzV2, x2, B.call(P.MufuRcpFtz, d)))


@composite("TrtllmSwigluFp8Group", 1, [],
           lambda S: ((("a", Array(GROUP, E4M3)), ("sa", F32), ("b", Array(GROUP, E4M3)), ("sb", F32)), Tuple(Array(GROUP, E4M3), F32)),
           conformance=_CONF)
def TrtllmSwigluFp8Group(B, S, a, sa, b, sb):
    """One CTA's 128 columns: out = `TrtllmSwigluElem_v1`, amax = the fmaxf fold of |out| (FMNMX: the order changes no word),
    s = fmaxf(amax * (1/448), FLT_MIN) (fast math's division by the constant), q = e4m3 satfinite(MUFU.RCP(s) * out)."""
    out = [B.call(TrtllmSwigluElem, a[c], sa, b[c], sb) for c in range(GROUP)]
    amax = B.call(F32Fabs, out[0])
    for c in range(1, GROUP):
        amax = B.call(F32Fmaxf, amax, B.call(F32Fabs, out[c]))
    s = B.call(F32Fmaxf, B.call(P.F32MulFtzV2, amax, B.call(C_INV_448)), B.call(C_FLT_MIN))
    r = B.call(P.MufuRcpFtz, s)
    q = [B.call(F32ToE4m3Sat, B.call(P.F32MulFtzV2, r, o)) for o in out]
    return tuple_of(Coll(Array(GROUP, E4M3), concat([w.refs for w in q])), s)


@composite("TrtllmSwigluFp8Block", 1, ["I"],
           lambda S: ((("q", Array(2 * S.I, E4M3)), ("s", Array(2 * S.I // GROUP, F32))), Tuple(Array(S.I, E4M3), Array(S.I // GROUP, F32))),
           conformance=_CONF)
def TrtllmSwigluFp8Block(B, S, q, s):
    """One permuted row of GEMM1's output, [a || b] with I columns each and a scale per 128 columns: group g is
    `TrtllmSwigluFp8Group_v1`(a[g], s[g], b[g], s[I/128 + g])."""
    if not (S.I > 0 and S.I % GROUP == 0):
        raise ValueError(f"the activation needs I a multiple of {GROUP} (I={S.I})")
    nb = S.I // GROUP
    parts = [B.call(TrtllmSwigluFp8Group, q[g * GROUP:(g + 1) * GROUP], s[g], q[S.I + g * GROUP:S.I + (g + 1) * GROUP], s[nb + g])
             for g in range(nb)]
    return tuple_of(Coll(Array(S.I, E4M3), concat([p[0].refs for p in parts])), Coll(Array(nb, F32), concat([p[1].refs for p in parts])))


# ----------------------------------------------------------------------------------------------------------------- finalize
@composite("TrtllmFinalize", 1, ["K"], lambda S: ((("w", Array(S.K, BF16)), ("y", Array(S.K, BF16))), BF16), conformance=_CONF)
def TrtllmFinalize(B, S, w, y):
    """One output word of a token: `acc = FFMA.FTZ(f32(w_k), f32(y_k), acc)` from +0 over its K slots in order, then F2FP.BF16."""
    acc = B.call(b1.ZERO32)
    for k in range(S.K):
        acc = B.call(P.F32FmaFtzV2, B.call(P.Bf16ToF32, w[k]), B.call(P.Bf16ToF32, y[k]), acc)
    return B.call(F2fpBf16, acc)


TRTLLM_MOE_COMPOSITES = [TrtllmSigmoid, TwiddleGt, TrtllmArgmaxStep, TrtllmRouterFirst, TrtllmRouterNext, TrtllmRouterNorm, TrtllmRouter,
                         TrtllmSwigluElem, TrtllmSwigluFp8Group, TrtllmSwigluFp8Block, TrtllmFinalize]
