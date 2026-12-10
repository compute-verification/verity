"""`registry.trtllm_moe` (FlashInfer TRT-LLM fused MoE's routing, GEMMs, activation and finalize) against its numpy twins
(`numerics.trtllm_moe_twins`) on edge words, and the twins and Definitions against the words a B300 wrote at vLLM's defaults.

`fixtures/trtllm_moe_b300.npz` is one `glm53_trtllm_moe_capture_gpu.py` run's `fixture.npz` (the run is `EVIDENCE`'s
`glm53_trtllm_moe_capture`): per token count M of `CASES`, the logits, device expert weights and ids of its first tokens; two
slots' GEMM1 input, GEMM1 output, activation output and GEMM2 output; one token's FC2 rows and final words; the seed and each
expert's weight digest, from which `_expert` regenerates a slot's expert.
`python tests/adapters/vllm/verity_vllm/definitions/test_trtllm_moe.py --write RUN_OUT_DIR` copies it from a run's `out/trtllm`.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from verity_vllm.definitions.numerics import trtllm_moe_twins as T
from verity_vllm.definitions.registry import trtllm_moe as TM

FIXTURE = Path(__file__).parent / "fixtures" / "trtllm_moe_b300.npz"
CASES = (1, 5, 64, 256, 1024)
E, TOPK, SCALE, HIDDEN, INTER = 256, 8, 2.5, 6144, 256

RNG = np.random.default_rng(20)
EDGE = np.array([0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7FFFFFFF, 0x00000001, 0x807FFFFF, 0x00800000,
                 0x3F800000, 0xBF800000, 0x41A00000, 0xC1A00000, 0x3E99999A, 0x42C80000], dtype=np.uint32)


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def _i32(v: int) -> int:
    return v - (1 << 32) if v >= 1 << 31 else v


def test_sigmoid_and_key_order_are_their_twins_on_edge_and_random_words():
    x = np.concatenate([EDGE, _f32(RNG.normal(0, 6, 200))])
    assert [evaluate(TM.SigmoidMufuTanh, int(v))[0] for v in x] == T.sigmoid(x).tolist()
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
    R = bind(TM.MoeRouterSigmoidBiasTrtllm, E=E, TOPK=K, SCALE=2.5)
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
    B = bind(TM.SiluMulFp8BlockQuantTrtllm, I=I)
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
    G = bind(TM.MoeExpertFp8BlockGemmQuantTrtllm, K=K, N=N)
    for r in range(R):
        out = evaluate(G, x[r].tolist(), sx[r].tolist(), w.ravel().tolist(), sw.ravel().tolist())
        assert list(out[:N]) == q[r].tolist() and list(out[N:]) == s[r].tolist(), r


def test_gemm2_and_satfinite_are_their_twins():
    R, N, K = 3, 128, 256
    x, sx, w, sw = _gemm_operands(R, N, K)
    sx[2, :] = _f32([2.0 ** 100, 2.0 ** 100])
    y = T.bf16_satfinite(T.dsfp8_accs(x, sx, w, sw))
    G = bind(TM.MoeExpertFp8BlockGemmTrtllm, K=K, N=N)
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
    F = bind(TM.MoeSumCoordinateWTrtllm, K=K)
    assert [[evaluate(F, w[t].tolist(), y[t, :, h].tolist())[0] for h in range(H)] for t in range(3)] == f.tolist()


# ------------------------------------------------------------------------------------------------------ the B300's words
def _expert(fx, e: int) -> dict[str, np.ndarray]:
    """The capture's `expert_weights` for expert e, held to the run's digest of it."""
    rng = np.random.default_rng([int(fx["seed"]), e])

    def e4m3(shape):
        b = rng.integers(0, 256, shape, dtype=np.uint8)
        return np.where((b & 0x7F) == 0x7F, b ^ 1, b).astype(np.uint8)

    w = {"w13": e4m3((2 * INTER, HIDDEN)), "w2": e4m3((HIDDEN, INTER)),
         "s13": np.exp2(rng.uniform(-12, -6, (2 * INTER // 128, HIDDEN // 128))).astype(np.float32),
         "s2": np.exp2(rng.uniform(-12, -6, (HIDDEN // 128, INTER // 128))).astype(np.float32)}
    assert hashlib.sha256(b"".join(w[k].tobytes() for k in ("w13", "w2", "s13", "s2"))).hexdigest() == str(fx["expert_sha256"][e])
    return {k: v.view(np.uint32) if v.dtype == np.float32 else v for k, v in w.items()}


def _w31(w: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    nb = INTER // 128
    return np.concatenate([w["w13"][INTER:], w["w13"][:INTER]]), np.concatenate([w["s13"][nb:], w["s13"][:nb]])


def test_router_twin_and_definition_are_the_b300s_words():
    fx = np.load(FIXTURE)
    R = bind(TM.MoeRouterSigmoidBiasTrtllm, E=E, TOPK=TOPK, SCALE=SCALE)
    for M in CASES:
        lg = fx[f"r{M}_logits"]
        w, ids = T.router_rows(lg, fx["bias"], TOPK, SCALE)
        assert (w == fx[f"r{M}_ew"]).all() and (ids == fx[f"r{M}_ids"]).all(), M
        out = evaluate(R, lg[0].tolist(), fx["bias"].tolist())
        assert list(out[:TOPK]) == fx[f"r{M}_ew"][0].tolist() and [_i32(v) for v in out[TOPK:]] == fx[f"r{M}_ids"][0].tolist(), M


def test_gemms_and_activation_twins_are_the_b300s_words():
    fx = np.load(FIXTURE)
    for M in CASES:
        for j, e in enumerate(fx[f"g{M}_e"].tolist()):
            w = _expert(fx, e)
            q1, s1 = T.gemm1_quant_rows(T.dsfp8_accs(fx[f"g{M}_x"][j:j + 1], fx[f"g{M}_sx"][j:j + 1], *_w31(w)))
            assert (q1[0] == fx[f"g{M}_q1"][j]).all() and (s1[0] == fx[f"g{M}_s1"][j]).all(), (M, j)
            q2, s2 = T.swiglu_rows(fx[f"g{M}_q1"][j:j + 1], fx[f"g{M}_s1"][j:j + 1])
            assert (q2[0] == fx[f"g{M}_q2"][j]).all() and (s2[0] == fx[f"g{M}_s2"][j]).all(), (M, j)
            n = fx[f"g{M}_y2"].shape[1]
            y2 = T.bf16_satfinite(T.dsfp8_accs(fx[f"g{M}_q2"][j:j + 1], fx[f"g{M}_s2"][j:j + 1], w["w2"][:n], w["s2"][:n // 128]))
            assert (y2[0] == fx[f"g{M}_y2"][j]).all(), (M, j)


def test_gemm_activation_and_finalize_definitions_are_the_b300s_words():
    fx = np.load(FIXTURE)
    M, j = CASES[0], 0
    w = _expert(fx, int(fx[f"g{M}_e"][j]))
    w31, s31 = _w31(w)
    c = bind(TM.MoeExpertFp8BlockAccumulatorTrtllm, K=HIDDEN)
    accs = [evaluate(c, w31[n].tolist(), s31[n // 128].tolist(), fx[f"g{M}_x"][j].tolist(), fx[f"g{M}_sx"][j].tolist())[0]
            for n in range(128)]
    qs = evaluate(TM.MoeExpertFp8BlockGemmQuantGroupTrtllm, accs)
    assert list(qs[:128]) == fx[f"g{M}_q1"][j, :128].tolist() and qs[128] == fx[f"g{M}_s1"][j, 0]
    out = evaluate(bind(TM.SiluMulFp8BlockQuantTrtllm, I=INTER), fx[f"g{M}_q1"][j].tolist(), fx[f"g{M}_s1"][j].tolist())
    assert list(out[:INTER]) == fx[f"g{M}_q2"][j].tolist() and list(out[INTER:]) == fx[f"g{M}_s2"][j].tolist()
    g2 = bind(TM.MoeExpertFp8BlockCoordinateTrtllm, K=INTER)
    assert [evaluate(g2, w["w2"][n].tolist(), w["s2"][n // 128].tolist(), fx[f"g{M}_q2"][j].tolist(), fx[f"g{M}_s2"][j].tolist())[0]
            for n in range(64)] == fx[f"g{M}_y2"][j, :64].tolist()
    for M in CASES:
        f = bind(TM.MoeSumCoordinateWTrtllm, K=TOPK)
        assert [evaluate(f, fx[f"f{M}_w"].tolist(), fx[f"f{M}_y"][:, h].tolist())[0] for h in range(16)] == fx[f"f{M}_out"][:16].tolist()
        assert (T.finalize_rows(fx[f"f{M}_w"][None], fx[f"f{M}_y"][None])[0] == fx[f"f{M}_out"]).all(), M


if __name__ == "__main__" and "--write" in sys.argv:
    src = Path(sys.argv[sys.argv.index("--write") + 1]) / "fixture.npz"
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, FIXTURE)
    print(f"wrote {FIXTURE} ({FIXTURE.stat().st_size} bytes) from {src}")
