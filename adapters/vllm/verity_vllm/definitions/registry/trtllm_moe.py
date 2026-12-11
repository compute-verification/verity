"""[GLM-5.3] The routed experts as vLLM d9105ea80 serves them on cc 10.x at its defaults: `TrtLlmFp8ExpertsMonolithic` ->
FlashInfer 0.6.18's `trtllm_fp8_block_scale_moe` (DeepSeekFp8, block [128, 128]), its own kernels JIT-built for sm_103a with
`-use_fast_math` (`gen_trtllm_gen_fused_moe_sm100_module`).  The call is routing -> GEMM1 (trtllm-gen cubin, e4m3 out with f32
per-128 scales) -> activation -> GEMM2 (cubin, bf16 out) -> finalize; this module holds each kernel as its SASS computes it.
The input the call takes is vLLM's prepare step's, `deepgemm.Fp8GroupQuantUe8m0_v1{6144,128}` of the bf16 hidden state.

Routing, `routingCustom` with `SigmoidBiasPreprocess` and `ScaledSumNormalizePostprocess` (DeepSeekV3 at one group): every launch
(`routingIndices{Block,DynBlock,BlockScores,HistogramScores,Cluster}Kernel<float, bf16, 256, 8>`, chosen by the token count) computes

    sig_i = FFMA.FTZ(MUFU.TANH(FMUL.FTZ(x_i, 0.5)), 0.5, 0.5)       `sigmoid_accurate` under fast math
    key_i = FADD.FTZ(sig_i, bias_i)                                  no -0 or non-finite normalisation
    top-k by the 64-bit key (TwiddleIn(key_i) << 32) | (65535 - i)   value descending, then lower expert first; a NaN key is the largest
    sum   = the warp butterfly over the TOPK slots' sig (FADD.FTZ, lane masks 16, 8, 4, 2, 1)
    w_k   = F2FP.BF16(FMUL.FTZ(FMUL.FTZ(sig_k, SCALE), MUFU.RCP(FADD.FTZ(sum, 1e-20))))

GEMM1 and GEMM2, trtllm-gen `Bmm_{E4m3,Bfloat16}_E4m3E4m3_Fp32_t128xNx128*_BN_transOut_dsFp8_*` (weights as A, the M tile one 128-row
weight block; tokens as B): per 128-wide K block four `UTCQMMA` (kind::f8f6f4, k32) chained from +0 in tensor memory, then in
registers, from +0 and K ascending,

    acc = FFMA2(FMUL.FTZ(sw_kb, sx_kb), partial_kb, acc)            RN, no FTZ

GEMM1's epilogue quantises each token's 128 columns: amax = FMNMX.FTZ of |acc| from 0x03E00001, m = FMUL.FTZ(MUFU.RCP(amax), 448),
q = e4m3 satfinite(FMUL2(acc, m)), stored scale MUFU.RCP(m).  GEMM2's is `F2FP.SATFINITE.BF16.F32`.

Activation, `activationDeepSeekKernel` (trtllm_fused_moe_dev_kernel.cu:236-374): one 128-column block of one permuted row of GEMM1's
output [a || b] (a the linear half, b the gated half), each half's words with that block's f32 scale:

    x1 = FMUL.FTZ(sa, f32(a)), x2 = FMUL.FTZ(sb, f32(b))
    out = FMUL.FTZ(x1, FMUL.FTZ(x2, MUFU.RCP(FADD.FTZ(MUFU.EX2(FMUL.FTZ(x2, -log2 e)), 1))))
    s = fmaxf(FMUL.FTZ(fmaxf-fold of |out|, 1/448), FLT_MIN);  q = e4m3 satfinite(FMUL.FTZ(MUFU.RCP(s), out))

Finalize, `finalizeKernel` and `finalizeKernelVecLoad` (dev_kernel.cu:678-1038; the second from 1184 blocks): per output word,
`acc = FFMA.FTZ(f32(w_k), f32(y_k), acc)` from +0 over the token's slots in order, then F2FP.BF16: the routing weight multiplies
GEMM2's bf16 output here, not inside a GEMM.

Registered functions (all `Name_v1`):
  SigmoidMufuTanh                           (x: f32) -> f32
  TwiddleGt                                 (a, b: f32) -> bit: TwiddleIn(a) > TwiddleIn(b), unsigned
  RouterArgmaxOkStepTwiddle                 (carry: (found, best, best_i, i), ok: bit, x: f32) -> (carry, best_i)
  MoeRouterFirstTrtllm{E}                   (s: E f32) -> i32
  MoeRouterBiasNextTrtllm{E}                (s: E f32, w: f32, e: i32) -> i32
  MoeRouterSigmoidNormTrtllm{TOPK,SCALE}    (sig: TOPK f32) -> TOPK bf16
  MoeRouterSigmoidBiasTrtllm{E,TOPK,SCALE}  (logits: E f32, bias: E f32) -> (w: TOPK bf16, ids: TOPK i32)
  MoeExpertFp8BlockPromotionTrtllm          (acc: f32, a: 128 e4m3, sa: f32, b: 128 e4m3, sb: f32) -> f32
  MoeExpertFp8BlockAccumulatorTrtllm{K}     (w: K e4m3, sw: K/128 f32, x: K e4m3, sx: K/128 f32) -> f32
  MoeExpertFp8BlockGemmQuantGroupTrtllm     (acc: 128 f32) -> (q: 128 e4m3, s: f32)
  F2fpBf16Satfinite                         (x: f32) -> bf16
  MoeExpertFp8BlockGemmQuantTrtllm{K,N}     (x: K e4m3, sx: K/128 f32, w: N x K e4m3, sw: N/128 x K/128 f32) -> (q: N e4m3, s: N/128 f32)
  MoeExpertFp8BlockCoordinateTrtllm{K}      (w: K e4m3, sw: K/128 f32, x: K e4m3, sx: K/128 f32) -> bf16
  MoeExpertFp8BlockGemmTrtllm{K,N}          (x, sx, w, sw as MoeExpertFp8BlockGemmQuantTrtllm) -> N bf16
  SiluMulFp8BlockQuantResultTrtllm          (a: e4m3, sa: f32, b: e4m3, sb: f32) -> f32
  SiluMulFp8BlockQuantGroupTrtllm           (a: 128 e4m3, sa: f32, b: 128 e4m3, sb: f32) -> (q: 128 e4m3, s: f32)
  SiluMulFp8BlockQuantTrtllm{I}             (q: 2I e4m3, s: 2I/128 f32) -> (q: I e4m3, s: I/128 f32)
  MoeSumCoordinateWTrtllm{K}                (w: K bf16, y: K bf16) -> bf16
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.ops.prims import E4m3Mxf8Dot32, E4m3ToF32, F2fpBf16, F32ToE4m3Sat
from verity.circuits.ops.scalar import BitAnd, BitNot, BitOr, F32Fabs, F32Fmaxf
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.evidence import runs
from verity_vllm.program.frontend.gemm_targets import REGISTERED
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
C_UE8M0_ONE = b1.const(8, 127)
C_GEMM1_AMAX0 = b1.const(32, 0x03E00001)
C_448 = b1.f32c(448.0)
C_BF16_SAT_LO = b1.const(32, 0x7F7F8000)
C_F32_INF = b1.const(32, 0x7F800000)
C_BF16_MAX = b1.const(16, 0x7F7F)
C_BF16_NMAX = b1.const(16, 0xFF7F)

_RUN = {"run_record" + ("" if run == "default" else f"_{run}"): v["run_record"]
        for run, v in runs("glm53_trtllm_moe_capture", REGISTERED["blackwell_ultra"]).items()}
_B300 = ("B300 (cc 10.3, 148 SMs; vLLM d9105ea80, FlashInfer 0.6.18), property glm53_trtllm_moe_capture ({run_record}, words "
         "rerun equal in {run_record_rerun}) at 1, 5, 64, 256 and 1024 tokens, each kernel on the words the one before it wrote, "
         "every valid tactic giving the same words").format(**_RUN)
_CONF = ("exact-model-tested; " + _B300 + ": the routing's 10,800 expert weights and 10,752 packed top-k pairs, the activation's "
         "2,764,800 e4m3 words and 21,600 scales and the finalize's 8,294,400 bf16 words all equal, and MUFU ex2 / rcp on every "
         "32-bit word and tanh's table ({run_record_mufu}); read from the SASS of FlashInfer's fused-MoE module as vLLM JIT-builds it "
         "for cc 10.3 (-use_fast_math) and from trtllm_fused_moe_dev_kernel.cu / RoutingCustomPolicy.cuh").format(**_RUN)
_GEMM_CONF = ("exact-model-tested; " + _B300 + ": GEMM1's 5,529,600 e4m3 words and 43,200 scales and GEMM2's 16,023,552 bf16 words "
              "(at 1024 tokens its 50,331,648 unfinalized rows) all equal; read from the SASS (cuobjdump 12.9, {run_record_sass}) "
              "of every trtllm-gen batched-GEMM cubin FlashInfer loads for the dsFp8 block-scaled "
              "MoE (batched_gemm-fa419f4-31ee4e5, *_BN_transOut_dsFp8_*); FFMA2 / FMUL2 carry no .FTZ").format(**_RUN)


# ------------------------------------------------------------------------------------------------------------------ routing
@composite("SigmoidMufuTanh", 1, [], lambda S: ((("x", F32),), F32), conformance=_CONF)
def SigmoidMufuTanh(B, S, x):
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


@composite("RouterArgmaxOkStepTwiddle", 1, [],
           lambda S: ((("carry", Tuple(BIT, F32, I32, I32)), ("ok", BIT), ("x", F32)), Tuple(Tuple(BIT, F32, I32, I32), I32)),
           conformance="protocol-defined")
def RouterArgmaxOkStepTwiddle(B, S, carry, ok, x):
    """Over (found, best, best_i, i): take (x, i) iff ok and (nothing found yet or `TwiddleGt_v1(x, best)`; strict, so the lower
    index wins equal keys), then i += 1."""
    found, best, best_i, i = carry[0], carry[1], carry[2], carry[3]
    take = B.call(BitAnd, ok, B.call(BitOr, B.call(BitNot, found), B.call(TwiddleGt, x, best)))
    ni = B.call(P.SelectI32, take, i, best_i)
    return tuple_of(tuple_of(B.call(BitOr, found, ok), B.call(P.SelectF32, take, x, best), ni, B.call(P.I32Add, i, B.call(b1.const(32, 1)))), ni)


def _argmax(B, ok: list, s) -> Coll:
    E = len(ok)
    carry = tuple_of(B.call(b1.const(1, 0)), B.call(b1.ZERO32), B.call(b1.const(32, 0)), B.call(b1.const(32, 0)))
    return B.scan(RouterArgmaxOkStepTwiddle, carry, xs=(Coll(Array(E, BIT), concat([o.refs for o in ok])), s))[0][2]


@composite("MoeRouterFirstTrtllm", 1, ["E"], lambda S: ((("s", Array(S.E, F32)),), I32), conformance="protocol-defined")
def MoeRouterFirstTrtllm(B, S, s):
    """Slot 0: the expert with the largest key, `RouterArgmaxOkStepTwiddle_v1` over every expert."""
    one = B.call(b1.const(1, 1))
    return _argmax(B, [one] * S.E, s)


@composite("MoeRouterBiasNextTrtllm", 1, ["E"], lambda S: ((("s", Array(S.E, F32)), ("w", F32), ("e", I32)), I32),
           conformance="protocol-defined")
def MoeRouterBiasNextTrtllm(B, S, s, w, e):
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


@composite("MoeRouterSigmoidNormTrtllm", 1, ["TOPK", "SCALE"], lambda S: ((("sig", Array(S.TOPK, F32)),), Array(S.TOPK, BF16)),
           conformance=_CONF)
def MoeRouterSigmoidNormTrtllm(B, S, sig):
    """`ScaledSumNormalizePostprocess` from the TOPK slots' sigmoids: sum by the warp butterfly (FADD.FTZ; a dropped +0 lane is
    exact, as no sigmoid is -0 or subnormal and a NaN one is already 0x7FFFFFFF), then `bf16((sig_k * SCALE) * rcp(sum + 1e-20))`."""
    if not 1 <= S.TOPK <= 32:
        raise ValueError("TOPK must be in [1, 32] (one warp lane per slot)")
    z = [sig[k] for k in range(S.TOPK)]
    r = B.call(P.MufuRcpFtz, B.call(P.F32AddFtzV2, _butterfly_lane0(B, z, P.F32AddFtzV2), B.call(C_1EM20)))
    scale = B.call(b1.f32c(S.SCALE))
    out = [B.call(F2fpBf16, B.call(P.F32MulFtzV2, B.call(P.F32MulFtzV2, z[k], scale), r)) for k in range(S.TOPK)]
    return Coll(Array(S.TOPK, BF16), concat([o.refs for o in out]))


@composite("MoeRouterSigmoidBiasTrtllm", 1, ["E", "TOPK", "SCALE"],
           lambda S: ((("logits", Array(S.E, F32)), ("bias", Array(S.E, F32))), Tuple(Array(S.TOPK, BF16), Array(S.TOPK, I32))),
           conformance=_CONF)
def MoeRouterSigmoidBiasTrtllm(B, S, logits, bias):
    """One token's routing from GateLinear's f32 logits and the f32 `e_score_correction_bias`: per expert `SigmoidMufuTanh_v1` and the
    key FADD.FTZ(sig, bias); slot 0 `MoeRouterFirstTrtllm_v1`, then `MoeRouterBiasNextTrtllm_v1`, each slot's key and sigmoid read by
    `MoeRouterPickPair_v1`; then `MoeRouterSigmoidNormTrtllm_v1`.  Returns (expert weights, expert ids) in slot order."""
    if not 1 <= S.TOPK <= min(S.E, 32):
        raise ValueError("TOPK must be in [1, min(E, 32)]")
    sig = B.batch(SigmoidMufuTanh, logits, axes=(0,))
    s = B.batch(P.F32AddFtzV2, sig, bias, axes=(0, 0))
    pick = bind(MoeRouterPickPair, E=S.E)
    ids = [B.call(bind(MoeRouterFirstTrtllm, E=S.E), s)]
    pairs = [B.call(pick, s, sig, ids[0])]
    for _ in range(1, S.TOPK):
        ids.append(B.call(bind(MoeRouterBiasNextTrtllm, E=S.E), s, pairs[-1][0], ids[-1]))
        pairs.append(B.call(pick, s, sig, ids[-1]))
    w = B.call(bind(MoeRouterSigmoidNormTrtllm, TOPK=S.TOPK, SCALE=S.SCALE), Coll(Array(S.TOPK, F32), concat([p[1].refs for p in pairs])))
    return tuple_of(w, Coll(Array(S.TOPK, I32), concat([i.refs for i in ids])))


# --------------------------------------------------------------------------------------------------------------------- gemms
@composite("MoeExpertFp8BlockPromotionTrtllm", 1, [],
           lambda S: ((("acc", F32), ("a", Array(GROUP, E4M3)), ("sa", F32), ("b", Array(GROUP, E4M3)), ("sb", F32)), F32),
           conformance=_GEMM_CONF)
def MoeExpertFp8BlockPromotionTrtllm(B, S, acc, a, sa, b, sb):
    """One 128-wide K block of one coordinate: the block's partial sum, four chained `UTCQMMA` k32 steps from +0 in tensor memory
    (kind::f8f6f4, `E4m3Mxf8Dot32_v1` at unit scales), promoted as FFMA2(FMUL.FTZ(sa, sb), partial, acc): RN, no FTZ."""
    one = B.call(C_UE8M0_ONE)
    p = B.call(b1.ZERO32)
    for st in range(GROUP // 32):
        p = B.call(E4m3Mxf8Dot32, p, a[32 * st:32 * st + 32], b[32 * st:32 * st + 32], one, one)
    return B.call(P.F32FmaV2, B.call(P.F32MulFtzV2, sa, sb), p, acc)


@composite("MoeExpertFp8BlockAccumulatorTrtllm", 1, ["K"],
           lambda S: ((("w", Array(S.K, E4M3)), ("sw", Array(S.K // GROUP, F32)), ("x", Array(S.K, E4M3)), ("sx", Array(S.K // GROUP, F32))),
                      F32),
           conformance=_GEMM_CONF)
def MoeExpertFp8BlockAccumulatorTrtllm(B, S, w, sw, x, sx):
    """One f32 accumulator of a DeepSeek-FP8 trtllm-gen batched GEMM: `MoeExpertFp8BlockPromotionTrtllm_v1` over the K/128 blocks in order from +0,
    w a weight row with its block scales, x a token row with its group scales."""
    if not (S.K > 0 and S.K % GROUP == 0):
        raise ValueError(f"the dsFp8 block-scaled GEMM needs K a multiple of {GROUP} (K={S.K})")
    acc = B.call(b1.ZERO32)
    for kb in range(S.K // GROUP):
        sl = slice(kb * GROUP, (kb + 1) * GROUP)
        acc = B.call(MoeExpertFp8BlockPromotionTrtllm, acc, w[sl], sw[kb], x[sl], sx[kb])
    return acc


@composite("MoeExpertFp8BlockGemmQuantGroupTrtllm", 1, [], lambda S: ((("acc", Array(GROUP, F32)),), Tuple(Array(GROUP, E4M3), F32)), conformance=_GEMM_CONF)
def MoeExpertFp8BlockGemmQuantGroupTrtllm(B, S, acc):
    """GEMM1's epilogue on one token's 128 output columns (one M tile): amax = FMNMX.FTZ of |acc| from 0x03E00001 (across lanes by
    shuffles and a shared atomic max: no order changes a word), m = FMUL.FTZ(MUFU.RCP(amax), 448), q = e4m3 satfinite(FMUL2(acc, m)),
    RN without FTZ; the stored scale is MUFU.RCP(m)."""
    amax = B.call(C_GEMM1_AMAX0)
    for c in range(GROUP):
        amax = B.call(F32Fmaxf, amax, B.call(F32Fabs, acc[c]))
    m = B.call(P.F32MulFtzV2, B.call(P.MufuRcpFtz, amax), B.call(C_448))
    q = [B.call(F32ToE4m3Sat, B.call(P.F32MulV2, acc[c], m)) for c in range(GROUP)]
    return tuple_of(Coll(Array(GROUP, E4M3), concat([v.refs for v in q])), B.call(P.MufuRcpFtz, m))


@composite("F2fpBf16Satfinite", 1, [], lambda S: ((("x", F32),), BF16), conformance=_GEMM_CONF)
def F2fpBf16Satfinite(B, S, x):
    """`F2FP.SATFINITE.BF16.F32`: `F2fpBf16_v1`, except that a word whose RN result is ±inf (|x| from 0x7F7F8000 to +inf) is
    ±0x7F7F, the largest finite bf16."""
    ax = B.call(F32Fabs, x)
    sat = B.call(BitAnd, B.call(P.I32Le, B.call(C_BF16_SAT_LO), ax), B.call(P.I32Le, ax, B.call(C_F32_INF)))
    big = B.call(P.SelectBf16, B.call(P.I32Le, x, B.call(C_M1)), B.call(C_BF16_NMAX), B.call(C_BF16_MAX))
    return B.call(P.SelectBf16, sat, big, B.call(F2fpBf16, x))


def _coords(B, coord, N: int, w, sw, x, sx) -> list:
    """The N coordinates of one token row, weight block nb over the rows `w[nb*128:(nb+1)*128]` and the scale row `sw[nb]`."""
    return [B.batch(coord, w[nb * GROUP:(nb + 1) * GROUP], sw[nb], x, sx, axes=(0, None, None, None)) for nb in range(N // GROUP)]


def _gemm_sig(out):
    return lambda S: ((("x", Array(S.K, E4M3)), ("sx", Array(S.K // GROUP, F32)), ("w", Array(S.N, Array(S.K, E4M3))),
                       ("sw", Array(S.N // GROUP, Array(S.K // GROUP, F32)))), out(S))


@composite("MoeExpertFp8BlockGemmQuantTrtllm", 1, ["K", "N"],
           _gemm_sig(lambda S: Tuple(Array(S.N, E4M3), Array(S.N // GROUP, F32))), conformance=_GEMM_CONF)
def MoeExpertFp8BlockGemmQuantTrtllm(B, S, x, sx, w, sw):
    """GEMM1 (`Bmm_E4m3_E4m3E4m3_Fp32_*_dsFp8_*`) on one permuted row: the token's e4m3 row x with its K/128 scales against its expert's
    N = 2I weight rows (w31: the linear half, then the gated half) -> `MoeExpertFp8BlockGemmQuantGroupTrtllm_v1` of each 128 columns' accumulators."""
    if S.N % GROUP:
        raise ValueError(f"GEMM1 needs N a multiple of {GROUP} (N={S.N})")
    parts = [B.call(MoeExpertFp8BlockGemmQuantGroupTrtllm, a) for a in _coords(B, bind(MoeExpertFp8BlockAccumulatorTrtllm, K=S.K), S.N, w, sw, x, sx)]
    return tuple_of(Coll(Array(S.N, E4M3), concat([p[0].refs for p in parts])), Coll(Array(S.N // GROUP, F32), concat([p[1].refs for p in parts])))


@composite("MoeExpertFp8BlockCoordinateTrtllm", 1, ["K"],
           lambda S: ((("w", Array(S.K, E4M3)), ("sw", Array(S.K // GROUP, F32)), ("x", Array(S.K, E4M3)), ("sx", Array(S.K // GROUP, F32))),
                      BF16),
           conformance=_GEMM_CONF)
def MoeExpertFp8BlockCoordinateTrtllm(B, S, w, sw, x, sx):
    """One output word of GEMM2 (`Bmm_Bfloat16_E4m3E4m3_Fp32_*_dsFp8_*`): `F2fpBf16Satfinite_v1` of `MoeExpertFp8BlockAccumulatorTrtllm_v1`."""
    return B.call(F2fpBf16Satfinite, B.call(bind(MoeExpertFp8BlockAccumulatorTrtllm, K=S.K), w, sw, x, sx))


@composite("MoeExpertFp8BlockGemmTrtllm", 1, ["K", "N"], _gemm_sig(lambda S: Array(S.N, BF16)), conformance=_GEMM_CONF)
def MoeExpertFp8BlockGemmTrtllm(B, S, x, sx, w, sw):
    """GEMM2 on one permuted row: the activation's e4m3 row (K = I) with its scales against its expert's N = hidden weight rows -> N
    bf16 words, unweighted (the routing weight multiplies in finalize)."""
    if S.N % GROUP:
        raise ValueError(f"GEMM2 needs N a multiple of {GROUP} (N={S.N})")
    parts = _coords(B, bind(MoeExpertFp8BlockCoordinateTrtllm, K=S.K), S.N, w, sw, x, sx)
    return Coll(Array(S.N, BF16), concat([p.refs for p in parts]))


# --------------------------------------------------------------------------------------------------------------- activation
@composite("SiluMulFp8BlockQuantResultTrtllm", 1, [], lambda S: ((("a", E4M3), ("sa", F32), ("b", E4M3), ("sb", F32)), F32), conformance=_CONF)
def SiluMulFp8BlockQuantResultTrtllm(B, S, a, sa, b, sb):
    """`silu(x2) * x1` under fast math with x1 = sa * f32(a), x2 = sb * f32(b): `x2 / (1 + expf(-x2))` is FMUL.FTZ(x2, MUFU.RCP(FADD.FTZ(
    MUFU.EX2(FMUL.FTZ(x2, -log2 e)), 1)))."""
    x1 = B.call(P.F32MulFtzV2, sa, B.call(E4m3ToF32, a))
    x2 = B.call(P.F32MulFtzV2, sb, B.call(E4m3ToF32, b))
    d = B.call(P.F32AddFtzV2, B.call(P.MufuEx2Ftz, B.call(P.F32MulFtzV2, x2, B.call(C_NEG_LOG2E))), B.call(C_ONE))
    return B.call(P.F32MulFtzV2, x1, B.call(P.F32MulFtzV2, x2, B.call(P.MufuRcpFtz, d)))


@composite("SiluMulFp8BlockQuantGroupTrtllm", 1, [],
           lambda S: ((("a", Array(GROUP, E4M3)), ("sa", F32), ("b", Array(GROUP, E4M3)), ("sb", F32)), Tuple(Array(GROUP, E4M3), F32)),
           conformance=_CONF)
def SiluMulFp8BlockQuantGroupTrtllm(B, S, a, sa, b, sb):
    """One CTA's 128 columns: out = `SiluMulFp8BlockQuantResultTrtllm_v1`, amax = the fmaxf fold of |out| (FMNMX: the order changes no word),
    s = fmaxf(amax * (1/448), FLT_MIN) (fast math's division by the constant), q = e4m3 satfinite(MUFU.RCP(s) * out)."""
    out = [B.call(SiluMulFp8BlockQuantResultTrtllm, a[c], sa, b[c], sb) for c in range(GROUP)]
    amax = B.call(F32Fabs, out[0])
    for c in range(1, GROUP):
        amax = B.call(F32Fmaxf, amax, B.call(F32Fabs, out[c]))
    s = B.call(F32Fmaxf, B.call(P.F32MulFtzV2, amax, B.call(C_INV_448)), B.call(C_FLT_MIN))
    r = B.call(P.MufuRcpFtz, s)
    q = [B.call(F32ToE4m3Sat, B.call(P.F32MulFtzV2, r, o)) for o in out]
    return tuple_of(Coll(Array(GROUP, E4M3), concat([w.refs for w in q])), s)


@composite("SiluMulFp8BlockQuantTrtllm", 1, ["I"],
           lambda S: ((("q", Array(2 * S.I, E4M3)), ("s", Array(2 * S.I // GROUP, F32))), Tuple(Array(S.I, E4M3), Array(S.I // GROUP, F32))),
           conformance=_CONF)
def SiluMulFp8BlockQuantTrtllm(B, S, q, s):
    """One permuted row of GEMM1's output, [a || b] with I columns each and a scale per 128 columns: group g is
    `SiluMulFp8BlockQuantGroupTrtllm_v1`(a[g], s[g], b[g], s[I/128 + g])."""
    if not (S.I > 0 and S.I % GROUP == 0):
        raise ValueError(f"the activation needs I a multiple of {GROUP} (I={S.I})")
    nb = S.I // GROUP
    parts = [B.call(SiluMulFp8BlockQuantGroupTrtllm, q[g * GROUP:(g + 1) * GROUP], s[g], q[S.I + g * GROUP:S.I + (g + 1) * GROUP], s[nb + g])
             for g in range(nb)]
    return tuple_of(Coll(Array(S.I, E4M3), concat([p[0].refs for p in parts])), Coll(Array(nb, F32), concat([p[1].refs for p in parts])))


# ----------------------------------------------------------------------------------------------------------------- finalize
@composite("MoeSumCoordinateWTrtllm", 1, ["K"], lambda S: ((("w", Array(S.K, BF16)), ("y", Array(S.K, BF16))), BF16), conformance=_CONF)
def MoeSumCoordinateWTrtllm(B, S, w, y):
    """One output word of a token: `acc = FFMA.FTZ(f32(w_k), f32(y_k), acc)` from +0 over its K slots in order, then F2FP.BF16."""
    acc = B.call(b1.ZERO32)
    for k in range(S.K):
        acc = B.call(P.F32FmaFtzV2, B.call(P.Bf16ToF32, w[k]), B.call(P.Bf16ToF32, y[k]), acc)
    return B.call(F2fpBf16, acc)


TRTLLM_MOE_COMPOSITES = [SigmoidMufuTanh, TwiddleGt, RouterArgmaxOkStepTwiddle, MoeRouterFirstTrtllm, MoeRouterBiasNextTrtllm, MoeRouterSigmoidNormTrtllm, MoeRouterSigmoidBiasTrtllm,
                         MoeExpertFp8BlockPromotionTrtllm, MoeExpertFp8BlockAccumulatorTrtllm, MoeExpertFp8BlockGemmQuantGroupTrtllm, F2fpBf16Satfinite, MoeExpertFp8BlockGemmQuantTrtllm,
                         MoeExpertFp8BlockCoordinateTrtllm, MoeExpertFp8BlockGemmTrtllm, SiluMulFp8BlockQuantResultTrtllm, SiluMulFp8BlockQuantGroupTrtllm, SiluMulFp8BlockQuantTrtllm,
                         MoeSumCoordinateWTrtllm]
