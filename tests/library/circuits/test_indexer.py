"""`operations.attention.indexer`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.attention import indexer as I
from operations.attention import indexer_reference as R

RNG = np.random.default_rng(11)


def _bf16(*shape, scale: float = 1.0) -> np.ndarray:
    return (np.float32(RNG.standard_normal(shape) * scale).view(np.uint32) >> 16).astype(np.uint16)


def _f32(*shape) -> np.ndarray:
    return np.float32(RNG.standard_normal(shape)).view(np.uint32)


def _e4m3(*shape) -> np.ndarray:
    return RNG.integers(0, 256, shape).astype(np.uint8)


def _rows(got: np.ndarray) -> list[list[int]]:
    return [[int(v) for v in row] for row in got.reshape(len(got), -1)]


@pytest.mark.slow
def test_key_gates_are_the_reference():
    n = 2
    k, w, b, cs = _bf16(n, 32), _f32(n, 32), _f32(n, 32), _bf16(n, 16)
    got = evaluate_words(bind(I.IndexerKey, width=32, rope_width=16, epsilon=1e-6), k, w, b, cs)
    want = [R.indexer_key(k[i], w[i], b[i], cs[i], 1e-6) for i in range(n)]
    assert _rows(got) == [[*q, s] for q, s in want]


@pytest.mark.parametrize("routine", [pytest.param("triton", marks=pytest.mark.slow), "cute_dsl"])
def test_query_head_gates_are_the_reference(routine):
    n = 2
    q, cs, w = _bf16(n, 32, scale=3.0), _bf16(n, 16), _bf16(n)
    got = evaluate_words(bind(I.IndexerQueryHead, width=32, rope_width=16, heads=32, routine=routine), q, cs, w)
    want = [R.indexer_query_head(q[i], cs[i], int(w[i]), 32, routine) for i in range(n)]
    assert _rows(got) == [[*x, s] for x, s in want]


@pytest.mark.slow
@pytest.mark.parametrize("fmt,tile", [("e4m3", None), ("e4m3_tiles", 64)])
def test_latent_row_gates_are_the_reference(fmt, tile):
    kv, w, cs, scale = _bf16(1, 264), _bf16(1, 256), _bf16(1, 8), R.bits(0.8125)
    args = (kv, w, cs, np.array([scale], np.uint32)) if fmt == "e4m3" else (kv, w, cs)
    got = evaluate_words(bind(I.LatentCacheRow, latent_width=256, rope_width=8, epsilon=1e-5, format=fmt, group_size=tile), *args)
    want = R.latent_cache_row(kv[0], w[0], cs[0], 1e-5, fmt, tile, scale)
    assert _rows(got) == [[v for part in want for v in part]]


@pytest.mark.parametrize("routine", ["deepgemm_wgmma", "deepgemm_tcgen05"])
def test_logit_gates_are_the_reference(routine):
    n = 4
    q, w, k, s = _e4m3(n, 8, 32), _f32(n, 8), _e4m3(n, 32), _f32(n)
    got = evaluate_words(bind(I.IndexerLogitsElement, heads=8, width=32, routine=routine), q, w, k, s).ravel()
    assert got.tolist() == [R.indexer_logit(q[i], w[i], k[i], int(s[i]), routine) for i in range(n)]


def test_launch():
    shape = dict(rope_width=64, latent_width=512, epsilon=1e-5, index_heads=32, index_width=128, index_epsilon=1e-6)
    hopper = I.launch((9, 0), "fp8_ds_mla", **shape)
    assert hopper["IndexerQuery"]["routine"] == "triton" and hopper["IndexerLogits"]["routine"] == "deepgemm_wgmma"
    assert (hopper["LatentCacheRow"]["format"], hopper["LatentCacheRow"]["group_size"]) == ("e4m3_tiles", 128)
    blackwell = I.launch((10, 3), "fp8", **shape)
    assert blackwell["IndexerQuery"]["routine"] == "cute_dsl" and blackwell["IndexerLogits"]["routine"] == "deepgemm_tcgen05"
    assert blackwell["LatentCacheRow"]["format"] == "e4m3"
    for name, statics in blackwell.items():
        bind(getattr(I, name), **statics).signature()
    with pytest.raises(ValueError):
        I.launch((8, 0), "fp8", **shape)
