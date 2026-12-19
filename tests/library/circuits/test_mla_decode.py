"""`operations.attention.mla_decode`: each routine's gates against its reference."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.attention import mla_decode as M
from operations.attention import mla_decode_reference as R

RNG = np.random.default_rng(11)


def _f32(x: float) -> int:
    return int(np.float32(x).view(np.uint32))


def _bf16(*shape) -> np.ndarray:
    return (RNG.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _index(low: int, high: int, n: int) -> np.ndarray:
    return (RNG.integers(low, high, n).astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)


@pytest.mark.parametrize("splits", [(0, 1), pytest.param((0, 1, 2), marks=pytest.mark.slow)])
def test_flashmla_v32_gates_are_the_reference(splits):
    H, DN, DR, G, tile = 1, 16, 16, 8, 16
    N = splits[-1] * tile
    q, rope = _bf16(H, DN + DR), _bf16(N, DR)
    nope = RNG.integers(0, 0x78, (N, DN)).astype(np.uint8)
    scales = RNG.uniform(0.5, 2, (N, DN // G)).astype(np.float32).view(np.uint32)
    index = _index(-1, 5, N)
    t = bind(M.MlaDecode, **M.launch("flashmla_v32", H, N, splits, nope_width=DN, rope_width=DR, group_size=G, tile=tile, scale=0.25))
    got = evaluate_words(t, q[None], nope[None], scales[None], rope[None], index[None])[0]
    want = R.mla_decode_v32(q, nope, scales, rope, index, M.scale_log2_bits(0.25), splits=splits, group_size=G, tile=tile)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("valid", [0, 1])
def test_row_gates_are_the_reference(valid):
    n = 4
    nope, scales, rope = RNG.integers(0, 0x78, (n, 16)).astype(np.uint8), RNG.integers(120, 130, (n, 2)).astype(np.uint8), _bf16(n, 16)
    got = evaluate_words(bind(M.MlaDecodeRow, routine="flashmla", nope_width=16, rope_width=16, group_size=8), nope, scales, rope,
                         np.full(n, valid, np.uint8))
    assert got.reshape(n, -1).tolist() == [R.stage(nope[r], scales[r], rope[r], valid, 8) for r in range(n)]


def test_prefill_row_gates_are_the_reference():
    n = 4
    nope, scales, rope = RNG.integers(0, 0x78, (n, 16)).astype(np.uint8), RNG.integers(120, 130, (n, 2)).astype(np.uint8), _bf16(n, 16)
    got = evaluate_words(bind(M.MlaDecodeRow, routine="flashmla_prefill", nope_width=16, rope_width=16, group_size=8), nope, scales,
                         rope)
    assert got.reshape(n, -1).tolist() == [R.gather_row(nope[r], scales[r], rope[r], 8) for r in range(n)]


@pytest.mark.slow
def test_triton_gates_are_the_reference():
    H, T, DL, DR = 2, 40, 32, 16
    q, kv = _bf16(H, DL + DR), _bf16(T, DL + DR)
    t = bind(M.MlaDecode, **M.launch("triton", heads=H, keys=T, nope_width=DL, rope_width=DR, scale=0.125))
    assert np.array_equal(evaluate_words(t, q[None], kv[None])[0], R.mla_decode_triton(q, kv, _f32(0.125), nope_width=DL))
