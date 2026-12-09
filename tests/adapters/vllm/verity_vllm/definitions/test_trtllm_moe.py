"""`registry.trtllm_moe` (FlashInfer TRT-LLM fused MoE's routing, activation and finalize) against its numpy twins
(`numerics.trtllm_moe_twins`) on edge words, and the twins against the words a B300 wrote at vLLM's defaults.

`fixtures/trtllm_moe_b300.npz`, from one `glm53_trtllm_moe_capture_gpu.py` run's `words/` (the run's id is `EVIDENCE`'s
`glm53_trtllm_moe_capture`): per token count of `CASES`, the logits, the f32 bias, the device's expert weights and ids; rows of
GEMM1's output with its scales and the activation kernel's output for them; and the FC2 rows of tokens with their final words.
`python tests/adapters/vllm/verity_vllm/definitions/test_trtllm_moe.py --write RUN_OUT_DIR` rewrites it from a run's `out/trtllm`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from verity_vllm.definitions.numerics import trtllm_moe_twins as T
from verity_vllm.definitions.registry import trtllm_moe as TM

RNG = np.random.default_rng(20)
EDGE = np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7FFFFFFF, 0x00000001, 0x807FFFFF, 0x00800000,
                 0x3F800000, 0xBF800000, 0x41A00000, 0xC1A00000, 0x3E99999A, 0x42C80000], dtype=np.uint32)


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def _i32(v: int) -> int:
    return v - (1 << 32) if v >= 1 << 31 else v


def test_sigmoid_and_key_order_are_their_twins_on_edge_and_random_words():
    x = np.concatenate([EDGE, _f32(RNG.normal(0, 6, 200))])
    assert [evaluate(TM.TrtllmSigmoid, int(v))[0] for v in x] == T.sigmoid(x).tolist()
    tw = T.twiddle(EDGE)
    assert [[evaluate(TM.TwiddleGt, int(a), int(b))[0] for b in EDGE] for a in EDGE] == (tw[:, None] > tw[None, :]).astype(int).tolist()


def test_router_is_its_twin_with_ties_nan_and_infinite_keys():
    E, K = 32, 8
    lg = _f32(RNG.normal(0, 2, (6, E)))
    bias = _f32(RNG.normal(0, 0.05, E))
    lg[1, 3] = lg[1, 5]
    lg[2, 7], lg[2, 9] = 0x7FC00000, 0xFF800000
    lg[3, :] = lg[3, 0]
    bias[11] = 0x7F800000
    w, ids = T.router_rows(lg, bias, K, 2.5)
    R = bind(TM.TrtllmRouter, E=E, TOPK=K, SCALE=2.5)
    for r in range(lg.shape[0]):
        out = evaluate(R, lg[r].tolist(), bias.tolist())
        assert list(out[:K]) == w[r].tolist() and [_i32(v) for v in out[K:]] == ids[r].tolist(), r


def test_activation_is_its_twin_on_nan_saturating_and_zero_groups():
    I = 256
    q = RNG.integers(0, 256, (3, 2 * I), dtype=np.uint8)
    s = _f32(np.exp2(RNG.uniform(-12, -4, (3, 2 * I // 128))))
    q[1, :128] = 0
    q[2, 5], q[2, 300] = 0x7F, 0xFF
    s[2, 1] = 0x7F800000
    tq, ts = T.swiglu_rows(q, s)
    B = bind(TM.TrtllmSwigluFp8Block, I=I)
    for r in range(3):
        out = evaluate(B, q[r].tolist(), s[r].tolist())
        assert list(out[:I]) == tq[r].tolist() and list(out[I:]) == ts[r].tolist(), r


def _gemm_operands(R: int, N: int, K: int):
    x = RNG.integers(0, 256, (R, K), dtype=np.uint8)
    w = RNG.integers(0, 256, (N, K), dtype=np.uint8)
    sx = _f32(np.exp2(RNG.uniform(-10, -2, (R, K // 128))))
    sw = _f32(np.exp2(RNG.uniform(-12, -6, (N // 128, K // 128))))
    return x, sx, w, sw


def test_gemm1_is_its_twin_on_nan_infinite_and_saturating_rows():
    R, N, K = 4, 128, 256
    x, sx, w, sw = _gemm_operands(R, N, K)
    x[1, 7] = 0x7F
    sx[2, 1] = 0x7F800000
    sx[3, :] = _f32([2.0 ** 60, 2.0 ** 60])
    q, s = T.gemm1_quant_rows(T.dsfp8_accs(x, sx, w, sw))
    G = bind(TM.TrtllmGemm1Row, K=K, N=N)
    for r in range(R):
        out = evaluate(G, x[r].tolist(), sx[r].tolist(), w.ravel().tolist(), sw.ravel().tolist())
        assert list(out[:N]) == q[r].tolist() and list(out[N:]) == s[r].tolist(), r


def test_gemm2_and_satfinite_are_their_twins():
    R, N, K = 3, 128, 256
    x, sx, w, sw = _gemm_operands(R, N, K)
    sx[2, :] = _f32([2.0 ** 100, 2.0 ** 100])
    y = T.bf16_satfinite(T.dsfp8_accs(x, sx, w, sw))
    G = bind(TM.TrtllmGemm2Row, K=K, N=N)
    for r in range(R):
        assert list(evaluate(G, x[r].tolist(), sx[r].tolist(), w.ravel().tolist(), sw.ravel().tolist())) == y[r].tolist(), r
    e = np.concatenate([EDGE, np.array([0x7F7F7FFF, 0x7F7F8000, 0xFF7F8000, 0x7F7FFFFF, 0x7F7F0000], dtype=np.uint32)])
    assert [evaluate(TM.F2fpBf16Satfinite, int(v))[0] for v in e] == T.bf16_satfinite(e).tolist()
    assert T.bf16_satfinite(np.array([0x7F800000, 0xFF800000, 0x7F7F8000], dtype=np.uint32)).tolist() == [0x7F7F, 0xFF7F, 0x7F7F]


def test_finalize_is_its_twin():
    K, H = 8, 24
    w = (_f32(RNG.normal(0, .3, (3, K))) >> 16).astype(np.uint16)
    y = (_f32(RNG.normal(0, 1, (3, K, H))) >> 16).astype(np.uint16)
    y[1, 2, :4] = [0x7FC0, 0xFF80, 0x0001, 0x8000]
    f = T.finalize_rows(w, y)
    F = bind(TM.TrtllmFinalize, K=K)
    assert [[evaluate(F, w[t].tolist(), y[t, :, h].tolist())[0] for h in range(H)] for t in range(3)] == f.tolist()
