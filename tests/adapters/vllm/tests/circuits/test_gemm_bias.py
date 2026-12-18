"""`GemmBias_v1{K,N}`: vLLM's batch-invariant linear with a bias (`matmul_kernel_persistent`, then `output + bias` in bf16) as ONE
Definition, one `GemmBiasCoordinate_v1` per output word, so the pre-bias GEMM word is interior to its coordinate's unit instead of a
Call boundary serving never commits (bf16 addition is not invertible, so no host source recovers it): it is bit-equal to
`BiasAdd_v1(Gemm_v1(x, W), b)` on edge and random vectors, and `Q_word_v1` cuts it into one unit per output word with no committed
interior word.  `GemmBias_v2{K,N,DOT}` is the same pair with `Gemm_v2`'s k16 step."""
from __future__ import annotations


import numpy as np
import pytest
from verity.circuits import word as W
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from op_circuits.numerics import rows as RK
from op_circuits.registry import b1, gemm_bias, hopper
from verity_torch.frontend.rules import triton_iface as _ti  # noqa: F401  (defines verity_cba::triton_launch)

M, K, N = 3, 32, 8
#: bf16 edge words: +-0, +-smallest subnormal, largest subnormal, smallest normal, +-max finite, +-inf, quiet NaNs, a signalling NaN, +-1
EDGES = (0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0x3F80, 0xBF80)


def _vectors(n_random: int, seed: int):
    """(x[K], W[N*K], b[N]) word lists: every leaf the same edge word, then every leaf an edge word, then near-1.0 words."""
    rng = np.random.default_rng(seed)
    out = [([e] * K, [e] * (N * K), [e] * N) for e in EDGES]
    for _ in range(n_random):
        out.append(tuple(rng.choice(EDGES, n).tolist() for n in (K, N * K, N)))
        out.append(tuple(((rng.integers(0x3E00, 0x4040, n)) | (rng.integers(0, 2, n) << 15)).tolist() for n in (K, N * K, N)))
    return out


def test_gemm_bias_is_bit_equal_to_gemm_then_bias_add_on_edge_and_random_vectors():
    gb, g, ba = bind(gemm_bias.GemmBias, K=K, N=N), bind(b1.Gemm, K=K, N=N), bind(b1.BiasAdd, N=N)
    vecs = _vectors(24, 7)
    for x, w, b in vecs:
        assert list(evaluate(gb, x, w, b)) == list(evaluate(ba, list(evaluate(g, x, w)), b)), (x[:2], w[:2], b[:2])
    # the replay's row kernel is the same function wherever it evaluates (it declines non-finite words, like every bf16 row kernel)
    for x, w, b in vecs[len(EDGES):]:
        got = RK.gemm_bias({"K": K, "N": N}, (np.array(x, np.uint16), np.array(w, np.uint16), np.array(b, np.uint16)))["0"]
        want = np.array(evaluate(gb, x, w, b), dtype=np.uint16)
        fin = [(v & 0x7F80) != 0x7F80 for v in list(x) + list(w) + list(b) + want.tolist()]
        if all(fin):
            assert got.tolist() == want.tolist()


def test_q_word_cuts_gemm_bias_into_one_unit_per_output_word_with_no_committed_interior():
    rule = W.unit_rule(bind(gemm_bias.GemmBias, K=K, N=N))
    assert rule["units_per_call"] == N and rule["committed_interior_words"] == 0 and rule["max_out_bits"] == 16, rule


DOTS = [b1.P.AmpereBF16TcDot16, hopper.HopperBF16WgmmaDot16]


@pytest.mark.parametrize("dot", DOTS, ids=lambda d: d.id)
def test_gemm_bias_v2_is_bit_equal_to_gemm_v2_then_bias_add_on_edge_and_random_vectors(dot):
    gb, g, ba = bind(gemm_bias.GemmBiasV2, K=K, N=N, DOT=dot), bind(b1.GemmV2, K=K, N=N, DOT=dot), bind(b1.BiasAdd, N=N)
    vecs = _vectors(24, 7)
    for x, w, b in vecs:
        assert list(evaluate(gb, x, w, b)) == list(evaluate(ba, list(evaluate(g, x, w)), b)), (x[:2], w[:2], b[:2])
    # Gemm_v2's row declines a non-finite word by raising, so only finite vectors reach it
    compared = 0
    for x, w, b in vecs[len(EDGES):]:
        want = np.array(evaluate(gb, x, w, b), dtype=np.uint16)
        if all((v & 0x7F80) != 0x7F80 for v in list(x) + list(w) + list(b) + want.tolist()):
            got = RK.gemm_bias_dot({"K": K, "N": N, "DOT": dot}, (np.array(x, np.uint16), np.array(w, np.uint16), np.array(b, np.uint16)))["0"]
            assert got.tolist() == want.tolist()
            compared += 1
    assert compared >= 24


def test_q_word_cuts_gemm_bias_v2_into_one_unit_per_output_word_with_no_committed_interior():
    rule = W.unit_rule(bind(gemm_bias.GemmBiasV2, K=K, N=N, DOT=hopper.HopperBF16WgmmaDot16))
    assert rule["units_per_call"] == N and rule["committed_interior_words"] == 0 and rule["max_out_bits"] == 16, rule






# ---------------------------------------------------------------------------------------------------------
# a Gemm_v2 target: cc 12.0 and cc 9.0 bind the pair as GemmBias_v2
# ---------------------------------------------------------------------------------------------------------







# ---------------------------------------------------------------------------------------------------------
# the manifest: a one-Call biased linear has no call boundary
# ---------------------------------------------------------------------------------------------------------


