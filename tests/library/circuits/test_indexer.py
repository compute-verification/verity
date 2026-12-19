"""`operations.attention.indexer`: its reference against the Definitions it replaces, its gates against its reference, its
lowering against a replaced Boolean Definition's pin, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate

from operations.attention import indexer as I
from operations.attention import indexer_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)


def _bf16(*shape, scale: float = 1.0) -> np.ndarray:
    return (np.float32(RNG.standard_normal(shape) * scale).view(np.uint32) >> 16).astype(np.uint16)


def _f32(*shape) -> np.ndarray:
    return np.float32(RNG.standard_normal(shape)).view(np.uint32)


def _e4m3(*shape) -> np.ndarray:
    return RNG.integers(0, 256, shape).astype(np.uint8)


def _ints(a) -> list[int]:
    return [int(v) for v in np.asarray(a).ravel()]


def test_reference_is_the_replaced_word_definitions():
    from op_circuits.registry import dsa
    from op_circuits.registry import dsa_ds_mla as M
    from op_circuits.registry import dsa_e4m3 as X
    from op_circuits.registry import dsa_norm as N

    k, w, b, cs = _bf16(32), _f32(32), _f32(32), _bf16(16)
    q, s = R.indexer_key(k, w, b, cs, 1e-6)
    assert (*q, s) == evaluate(bind(dsa.DsaIndexerKRow, D=32, ROPE=16, EPS=1e-6), _ints(k), _ints(w), _ints(b), _ints(cs))
    qh, wt = _bf16(32, scale=3.0), int(_bf16(1)[0])
    for routine, old in (("triton", dsa.DsaIndexerQHead), ("cute_dsl", X.DsaIndexerQCuteDslHead)):
        q, s = R.indexer_query_head(qh, cs, wt, 32, routine)
        assert (*q, s) == evaluate(bind(old, D=32, ROPE=16, NH=32), _ints(qh), _ints(cs), wt), routine
    qq, ww, kk, ks = _e4m3(16, 32), _f32(16), _e4m3(32), int(_f32(1)[0])
    for routine, old in (("deepgemm_wgmma", dsa.DsaMqaLogitV3), ("deepgemm_tcgen05", dsa.DsaMqaLogitBlackwell)):
        assert (R.indexer_logit(qq, ww, kk, ks, routine),) == evaluate(bind(old, H=16, D=32), _ints(qq), _ints(ww), _ints(kk), ks)
    nope, pe, cs8 = _bf16(64), _bf16(8), _bf16(8)
    assert tuple(R.attention_query_head(nope, pe, cs8, 0.5)) == evaluate(bind(X.DsaMqaQCuteDslHead, NOPE=64, R=8, SCALE=0.5),
                                                                   _ints(nope), _ints(pe), _ints(cs8))
    kv, wl, sc = _bf16(264), _bf16(256), R.bits(0.8125)
    args = (_ints(kv), _ints(wl), _ints(cs8))
    assert tuple(R.latent_cache_row(kv, wl, cs8, 1e-5, "bf16")) == evaluate(bind(N.DsaLatentRow, KVL=256, R=8, EPS=1e-5), *args)
    row, q = R.latent_cache_row(kv, wl, cs8, 1e-5, "e4m3", scale=sc)
    assert (*row, *q) == evaluate(bind(M.DsaLatentRowFp8, KVL=256, R=8, EPS=1e-5), *args, sc)
    row, q, s = R.latent_cache_row(kv, wl, cs8, 1e-5, "e4m3_tiles", tile=64)
    assert (*row, *q, *s) == evaluate(bind(M.DsaLatentRowDsMla, KVL=256, R=8, TILE=64, EPS=1e-5), *args)


@pytest.mark.parametrize("routine", ["deepgemm_wgmma", "deepgemm_tcgen05"])
def test_logit_gates_are_the_reference(routine):
    n = 4
    q, w, k, s = _e4m3(n, 8, 32), _f32(n, 8), _e4m3(n, 32), _f32(n)
    got = evaluate_words(bind(I.IndexerLogitsElement, heads=8, width=32, routine=routine), q, w, k, s).ravel()
    assert got.tolist() == [R.indexer_logit(q[i], w[i], k[i], int(s[i]), routine) for i in range(n)]


def test_attention_query_gates_are_the_reference():
    n = 4
    x, pe, cs = _bf16(n, 4), _bf16(n, 4), _bf16(n, 4)
    got = evaluate_words(bind(I.LatentAttentionQueryHead, latent_width=4, rotary_width=4, query_scale=0.5), x, pe, cs)
    assert got.tolist() == [R.attention_query_head(x[i], pe[i], cs[i], 0.5) for i in range(n)]


def test_logits_shared_lowering_is_the_replaced_definition():
    pin = json.loads((OLD / "boolean_dsa.circuit-check.json").read_text())["definitions"]["DsaMqaLogitsQ_v1{H=16,D=32}"]
    got = L.lower(bind(I.IndexerLogitsShared, heads=16, width=32))
    assert (got.ands, got.type) == (pin["and"], pin["type"])


def test_launch():
    shape = dict(heads=64, rotary_width=64, latent_width=512, epsilon=1e-5, index_heads=32, index_width=128, index_epsilon=1e-6)
    hopper = I.launch((9, 0), "fp8_ds_mla", **shape)
    assert hopper["IndexerQuery"]["routine"] == "triton" and hopper["IndexerLogits"]["routine"] == "deepgemm_wgmma"
    assert (hopper["LatentCacheRow"]["format"], hopper["LatentCacheRow"]["tile_size"]) == ("e4m3_tiles", 128)
    blackwell = I.launch((10, 3), "fp8", **shape)
    assert blackwell["IndexerQuery"]["routine"] == "cute_dsl" and blackwell["IndexerLogits"]["routine"] == "deepgemm_tcgen05"
    assert blackwell["LatentCacheRow"]["format"] == "e4m3"
    for name, statics in blackwell.items():
        bind(getattr(I, name), **statics).signature()
    with pytest.raises(ValueError):
        I.launch((8, 0), "fp8", **shape)
