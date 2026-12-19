"""`FlashAttention_v1` and `MlaDecode_v1`: their references against the Definitions they replace, their gates against their
references, their lowering against the replaced Boolean Definitions', and their launch rules."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.attention import flash as F
from operations.attention import flash_reference as R
from operations.attention import mla_decode as M

RNG = np.random.default_rng(11)
D = 16
LOG2E = 1.4426950408889634


def _f32(x: float) -> int:
    return int(np.float32(x).view(np.uint32))


def _bf16(shape) -> np.ndarray:
    x = RNG.standard_normal(shape).astype(np.float32)
    return (x.view(np.uint32) >> 16).astype(np.uint16)


@pytest.mark.slow
@pytest.mark.parametrize("routine,step,softcap", [("fa3", "hopper_wgmma", False), ("fa2", "ampere_mma", False),
                                                         ("fa2", "hopper_wgmma", True)])
def test_gates_are_the_reference(routine, step, softcap):
    n, T, NH = 2, 18, 2
    t = bind(F.FlashAttention, keys=T, heads=NH, kv_heads=1, width=D, tile=16, step=step, routine=routine,
             masked_from=1, softcap=softcap, split=None, lse=False, scale=None)
    q, k, v = _bf16((n, NH, D)), _bf16((n, T, 1, D)), _bf16((n, T, 1, D))
    scale, cap = (_f32(50 * LOG2E), _f32(D ** -0.5 / 50)) if softcap else (_f32(D ** -0.5 * LOG2E), None)
    words = [np.full(n, w, np.uint32) for w in ((cap, scale) if softcap else (scale,))]
    got = evaluate_words(t, q, k, v, *words)
    want = np.stack([R.flash_attention(q[i], k[i], v[i], scale, tile=16, step=step, routine=routine,
                                       masked_from=1, softcap=cap) for i in range(n)])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("keys,queries,row,width,fa2,fa3", [
    (200, 1, 0, 128, (64, 2), (200, 128, 1)), (300, 300, 299, 64, (128, 1), (300, 128, 2)),
    (300, 300, 10, 128, (64, 0), (11, 128, 0)), (65, 2, 1, 64, (128, 0), (65, 192, 0))])
def test_launch_tiles_and_masked_tiles(keys, queries, row, width, fa2, fa3):
    s = F.launch("sm120", keys=keys, heads=8, kv_heads=1, width=width, row=row, queries=queries)
    assert (s["tile"], s["masked_from"]) == fa2
    s = F.launch("sm90", keys=keys, heads=8, kv_heads=1, width=width, row=row, queries=queries)
    assert (s["keys"], s["tile"], s["masked_from"]) == fa3


def test_launch_binds_each_architecture():
    assert F.launch("sm90", keys=300, heads=8, kv_heads=1, width=256, row=299, queries=300) == dict(
        keys=300, heads=8, kv_heads=1, width=256, softcap=False, split=None, lse=False, scale=None, tile=80, step="hopper_wgmma",
        routine="fa3", masked_from=3)
    assert F.launch("sm120", keys=200, heads=4, kv_heads=1, width=128, causal=False)["masked_from"] == 3
    assert F.launch("sm80", keys=200, heads=4, kv_heads=1, width=64, queries=200, row=199)["step"] == "ampere_mma"
    assert M.launch("flashmla", 16, 320, (0, 3, 5), window=128)["splits"] == (0, 3, 5)
    assert M.launch("triton", 20, 40)["splits"] == (0, 2)
    with pytest.raises(ValueError, match="no flash attention rule"):
        F.launch("sm70", keys=4, heads=1, kv_heads=1, width=64)


def _lse(n: int) -> np.ndarray:
    x = (RNG.standard_normal(n) * 4).astype(np.float32).view(np.uint32)
    x[:3] = [0xFF800000, 0x7F800000, 0x7FC00000][: len(x[:3])]
    return x


def test_merge_gates_are_the_reference():
    n, NH, D = 4, 3, 8
    p, s = _bf16((n, NH, D)), _bf16((n, NH, D))
    p_lse, s_lse = _lse(n * NH).reshape(n, NH), _lse(n * NH)[::-1].reshape(n, NH).copy()
    got = evaluate_words(bind(F.MergeAttentionStates, heads=NH, width=D), p, p_lse, s, s_lse)
    want = np.stack([R.merge_attention_states(p[i], p_lse[i], s[i], s_lse[i]) for i in range(n)])
    assert np.array_equal(got, want)


@pytest.mark.slow
@pytest.mark.parametrize("routine,split,lse", [("fa2", (3, 1), False), ("fa3", (3, 1), True)])
def test_split_gates_are_the_reference(routine, split, lse):
    n, T = 2, 33
    t = bind(F.FlashAttention, keys=T, heads=1, kv_heads=1, width=D, tile=16, step="hopper_wgmma", routine=routine,
             masked_from=1, softcap=False, split=split, lse=lse, scale=D ** -0.5)
    q, k, v = _bf16((n, 1, D)), _bf16((n, T, 1, D)), _bf16((n, T, 1, D))
    scale, sm = _f32(D ** -0.5 * LOG2E), _f32(D ** -0.5)
    got = evaluate_words(t, q, k, v)
    want = [R.flash_attention(q[i], k[i], v[i], scale, tile=16, step="hopper_wgmma", routine=routine, masked_from=1,
                              split=split, lse=lse, softmax_scale=sm) for i in range(n)]
    if lse:
        assert np.array_equal(got, np.stack([np.concatenate([w[0].ravel(), w[1]]) for w in want]))
    else:
        assert np.array_equal(got, np.stack(want))


def _lut_case(D: int = 32, K: int = 5):
    import struct

    q = _bf16((D,))
    k, v = RNG.integers(0, 256, (K, D)).astype(np.uint8), RNG.integers(0, 256, (K, D)).astype(np.uint8)
    sk, sv = _f32(0.02), RNG.uniform(0.001, 0.05, D).astype(np.float32).view(np.uint32)
    v0 = np.array([_f32(float(c)) for c in v[0].astype(np.int8)], np.uint32)
    return q, k, sk, v, sv, v0, struct.unpack("<Q", struct.pack("<d", D ** -0.5))[0]


def test_lut_gates_are_the_reference():
    q, k, sk, v, sv, v0, scale = _lut_case()
    got = evaluate_words(bind(F.LutAttention, width=32, keys=5, scale=32 ** -0.5), q[None], k[None], np.array([sk], np.uint32),
                         v[None], sv[None], v0[None])[0]
    assert np.array_equal(got, R.lut_attention(q, k, sk, v, sv, v0, scale))

