"""`TrtllmRoutedExperts_v1`: its numpy kernel is its reference on random tokens, and the fold's strided view of vLLM's stored
TRT-LLM expert stack reads back the w31 rows the Definition takes."""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch

from verity_vllm.definitions.registry import trtllm_moe_routed as R
from verity_vllm.observe.events import ViewDesc
from verity_vllm.observe.fold.profiles.gen_trtllm_moe_patterns import logical_weight

E, TOPK, H, I, SCALE = 4, 2, 128, 128, 2.5


def _e4m3(rng, shape):
    b = rng.integers(0, 256, shape, dtype=np.uint8)
    return np.where((b & 0x7F) == 0x7F, b ^ 1, b).astype(np.uint8)


def _scales(rng, shape, lo, hi):
    return np.exp2(rng.uniform(lo, hi, shape)).astype(np.float32).view(np.uint32)


def test_the_kernel_is_the_reference_on_random_tokens():
    rng = np.random.default_rng(7)
    n = 2
    shared = [_e4m3(rng, (1, E * 2 * I * H)), _scales(rng, (1, E * 2 * I // 128 * H // 128), -12, -6),
              _e4m3(rng, (1, E * H * I)), _scales(rng, (1, E * H // 128 * I // 128), -12, -6)]
    args = [rng.standard_normal((n, E)).astype(np.float32).view(np.uint32),
            np.repeat((rng.standard_normal((1, E)) * 0.1).astype(np.float32).view(np.uint32), n, axis=0),
            _e4m3(rng, (n, H)), _scales(rng, (n, H // 128), -8, -4), *(np.repeat(s, n, axis=0) for s in shared)]
    D = bind(R.TrtllmRoutedExperts, E=E, TOPK=TOPK, SCALE=SCALE, H=H, I=I)
    got = evaluate_batch(D, *args)
    assert got.shape == (n, H) and not (got[0] == got[1]).all()
    assert (evaluate_batch(D, *(a[:1] for a in args), kernel="reference")[0] == got[0]).all()


def _stored(w: np.ndarray) -> np.ndarray:
    """vLLM's `_shuffle_deepseek_fp8_moe_weights` on [E, N, K] bytes: `shuffle_matrix_a`'s rows at epilogue tile 64, BlockMajorK."""
    e, n, k = w.shape
    row_map = np.array([0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15])
    old = np.arange(n)
    rows = np.empty(n, dtype=np.int64)
    rows[(old // 16) * 16 + row_map[old % 16]] = old
    return np.ascontiguousarray(w.reshape(e, n, k // 128, 128).transpose(0, 2, 1, 3)[:, :, rows, :])


def test_the_logical_view_of_the_stored_stack_is_the_w31_rows():
    rng = np.random.default_rng(3)
    e, n, k = 3, 64, 256
    w = rng.integers(0, 256, (e, n, k), dtype=np.uint8)
    flat = _stored(w).reshape(-1)
    v = logical_weight(ViewDesc(9, 0, (e, k // 128, n, 128), (k * n, n * 128, 128, 1), "float8_e4m3fn", "cuda:0"), e, n, k)
    assert v is not None
    idx = np.array(v.offset, dtype=np.int64)
    for size, stride in zip(v.shape, v.strides):
        idx = np.add.outer(idx, np.arange(size, dtype=np.int64) * stride)
    assert (flat[idx.reshape(-1)] == w.reshape(-1)).all()
    assert logical_weight(ViewDesc(9, 0, (e, n, k), (n * k, k, 1), "float8_e4m3fn", "cuda:0"), e, n, k) is None
