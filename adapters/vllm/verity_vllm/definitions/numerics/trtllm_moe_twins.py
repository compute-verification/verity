"""numpy twins of `registry.trtllm_moe` (FlashInfer TRT-LLM fused MoE's routing, GEMM, activation and finalize kernels) on whole
arrays of words, for the tests that hold the Definitions to them and the capture's comparison of a served call's device buffers."""
from __future__ import annotations

import numpy as np

from verity_vllm.definitions.numerics import derived_rows as DR
from verity_vllm.definitions.numerics import fp8_twins as F8T
from verity_vllm.definitions.numerics.softcap_rows import mufu_tanh

GROUP = 128
HALF, ONE, NEG_LOG2E, INV_448, FLT_MIN = 0x3F000000, 0x3F800000, 0xBFB8AA3B, 0x3B124925, 0x00800000
EPS = int(np.float32(1e-20).view(np.uint32))
GEMM1_AMAX0, F448, BF16_SAT_LO = 0x03E00001, 0x43E00000, 0x7F7F8000
NAN = 0x7FFFFFFF
WARP = 32


def _nan(u: np.ndarray) -> np.ndarray:
    """Every NaN word the GPU's FP32 pipe writes, 0x7FFFFFFF (the `_v2` primitives')."""
    u = np.asarray(u, dtype=np.uint32)
    return np.where(((u & 0x7F800000) == 0x7F800000) & ((u & 0x7FFFFF) != 0), np.uint32(NAN), u)


def mul(a, b):
    return _nan(DR.mul_ftz(a, b))


def add(a, b):
    return _nan(DR.add_ftz(a, b))


def fma(a, b, c):
    return _nan(DR.fma_ftz(a, b, c))


def _c(w: int, like: np.ndarray) -> np.ndarray:
    return np.full(np.shape(like), w, dtype=np.uint32)


def fmaxf(a, b):
    """`max.f32`: a NaN operand yields the other, two NaNs 0x7FFFFFFF, +0 above -0."""
    a, b = np.asarray(a, dtype=np.uint32), np.asarray(b, dtype=np.uint32)
    fa, fb = DR.as_f32(a), DR.as_f32(b)
    na, nb = np.isnan(fa), np.isnan(fb)
    big = np.where(fa > fb, a, np.where(fb > fa, b, np.where((a >> 31) == 0, a, b)))
    return np.where(na & nb, np.uint32(NAN), np.where(na, b, np.where(nb, a, big))).astype(np.uint32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """`SigmoidMufuTanh_v1` on f32 words."""
    h = mul(x, _c(HALF, x))
    return fma(mufu_tanh(h), _c(HALF, x), _c(HALF, x))


def twiddle(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.uint32)
    return np.where(u >> 31, ~u, u | np.uint32(0x80000000)).astype(np.uint32)


def warp_sum(z: np.ndarray) -> np.ndarray:
    """Lane 0 after `cg::reduce(warp, z, plus)` on [.., n <= 32] f32 words, the other lanes +0: every lane's butterfly add, FADD.FTZ."""
    lanes = np.zeros(z.shape[:-1] + (WARP,), dtype=np.uint32)
    lanes[..., :z.shape[-1]] = z
    idx = np.arange(WARP)
    for m in (16, 8, 4, 2, 1):
        lanes = add(lanes, lanes[..., idx ^ m])
    return lanes[..., 0]


def router_rows(logits: np.ndarray, bias: np.ndarray, topk: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """`MoeRouterSigmoidBiasTrtllm_v1{E,TOPK,SCALE}` on [T, E] f32 logit words and [E] f32 bias words: ([T, TOPK] bf16 weights, [T, TOPK] i32 ids),
    the top-k by the kernels' 64-bit keys sorted."""
    x = np.asarray(logits, dtype=np.uint32)
    E = x.shape[-1]
    sig = sigmoid(x)
    key = add(sig, np.broadcast_to(np.asarray(bias, dtype=np.uint32), x.shape))
    k64 = (twiddle(key).astype(np.uint64) << np.uint64(32)) | (np.uint64(65535) - np.arange(E, dtype=np.uint64))
    ids = np.argsort(k64, axis=-1)[..., ::-1][..., :topk]
    s = np.take_along_axis(sig, ids, axis=-1)
    r = DR.mufu_rcp_ftz(add(warp_sum(s), _c(EPS, s[..., 0])))
    w = DR.f2fp_bf16(mul(mul(s, _c(int(np.float32(scale).view(np.uint32)), s)), r[..., None]))
    return w, ids.astype(np.int32)


def _e4m3_words(q: np.ndarray) -> np.ndarray:
    return DR.as_u32(F8T.np_e4m3_to_f32(q))


def swiglu_rows(q: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`SiluMulFp8BlockQuantTrtllm_v1{I}` on [R, 2I] e4m3 bytes and [R, 2I/128] f32 scale words: ([R, I] e4m3, [R, I/128] f32 words)."""
    q, s = np.asarray(q, dtype=np.uint8), np.asarray(s, dtype=np.uint32)
    R, I2 = q.shape
    I, nb = I2 // 2, I2 // 2 // GROUP
    sa, sb = np.repeat(s[:, :nb], GROUP, axis=1), np.repeat(s[:, nb:], GROUP, axis=1)
    x1, x2 = mul(sa, _e4m3_words(q[:, :I])), mul(sb, _e4m3_words(q[:, I:]))
    d = add(DR.mufu_ex2_ftz(mul(x2, _c(NEG_LOG2E, x2))), _c(ONE, x2))
    out = mul(x1, mul(x2, DR.mufu_rcp_ftz(d)))
    g = (out & np.uint32(0x7FFFFFFF)).reshape(R, nb, GROUP)
    amax = g[..., 0]
    for c in range(1, GROUP):
        amax = fmaxf(amax, g[..., c])
    sc = fmaxf(mul(amax, _c(INV_448, amax)), _c(FLT_MIN, amax))
    y = mul(np.repeat(DR.mufu_rcp_ftz(sc), GROUP, axis=1), out)
    return F8T.np_f32_to_e4m3_sat(DR.as_f32(y)), sc


def fma_rn(a, b, c):
    return _nan(DR.fma_rn(a, b, c))


def mul_rn(a, b):
    return _nan(DR.mul_rn(a, b))


def dsfp8_accs(xq: np.ndarray, sx: np.ndarray, w: np.ndarray, sw: np.ndarray) -> np.ndarray:
    """`MoeExpertFp8BlockAccumulatorTrtllm_v1{K}` over every (row, column): xq [R, K] e4m3, sx [R, K/128] f32 words, w [N, K] e4m3, sw [N/128,
    K/128] f32 words -> [R, N] f32 accumulator words."""
    from verity.circuits.kernels.tc import group_sum_total_batch
    from verity.circuits.silicon.models import BLACKWELL_SM100_E4M3

    xq, w = np.asarray(xq, dtype=np.uint8), np.asarray(w, dtype=np.uint8)
    sx, sw = np.asarray(sx, dtype=np.uint32), np.asarray(sw, dtype=np.uint32)
    (R, K), N = xq.shape, w.shape[0]
    swn = sw[np.arange(N) // GROUP]
    acc = np.zeros(R * N, dtype=np.uint32)
    for kb in range(K // GROUP):
        p = np.zeros(R * N, dtype=np.uint32)
        for st in range(GROUP // 32):
            sl = slice(kb * GROUP + 32 * st, kb * GROUP + 32 * st + 32)
            p = np.asarray(group_sum_total_batch(BLACKWELL_SM100_E4M3, p, np.repeat(xq[:, sl], N, axis=0), np.tile(w[:, sl], (R, 1)))[0],
                           dtype=np.uint32)
        s = mul(np.tile(swn[:, kb], R), np.repeat(sx[:, kb], N))
        acc = fma_rn(s, p, acc)
    return acc.reshape(R, N)


def gemm1_quant_rows(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`MoeExpertFp8BlockGemmQuantGroupTrtllm_v1` on each 128 columns of [R, N] f32 accumulator words: ([R, N] e4m3, [R, N/128] f32 scale words)."""
    acc = np.asarray(acc, dtype=np.uint32)
    R, N = acc.shape
    g = (acc & np.uint32(0x7FFFFFFF)).reshape(R, N // GROUP, GROUP)
    amax = np.full(g.shape[:2], GEMM1_AMAX0, dtype=np.uint32)
    for c in range(GROUP):
        amax = fmaxf(amax, g[..., c])
    m = mul(DR.mufu_rcp_ftz(amax), _c(F448, amax))
    q = F8T.np_f32_to_e4m3_sat(DR.as_f32(mul_rn(acc, np.repeat(m, GROUP, axis=1))))
    return q, DR.mufu_rcp_ftz(m)


def bf16_satfinite(x: np.ndarray) -> np.ndarray:
    """`F2fpBf16Satfinite_v1` on f32 words."""
    x = np.asarray(x, dtype=np.uint32)
    y = DR.f2fp_bf16(x)
    ax = x & np.uint32(0x7FFFFFFF)
    sat = (ax >= np.uint32(BF16_SAT_LO)) & (ax <= np.uint32(0x7F800000))
    return np.where(sat, np.where(x >> 31, np.uint16(0xFF7F), np.uint16(0x7F7F)), y).astype(np.uint16)


def finalize_rows(w: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`MoeSumCoordinateWTrtllm_v1{K}` on every word: [T, K] bf16 weights and [T, K, H] bf16 expert rows -> [T, H] bf16."""
    wf = DR.bf16_to_f32_words(w)
    yf = DR.bf16_to_f32_words(y)
    acc = np.zeros(yf.shape[:1] + yf.shape[2:], dtype=np.uint32)
    for k in range(yf.shape[1]):
        acc = fma(np.broadcast_to(wf[:, k, None], acc.shape), yf[:, k], acc)
    return DR.f2fp_bf16(acc)
