"""`operations.loss.log_softmax`: its reference against the numpy model and the Definition it replaces, its gates against its
reference, its lowering against the replaced Boolean Definitions' pinned digests, its launch rule and refusals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.loss import log_softmax as L
from operations.loss import log_softmax_reference as R
from tests.library.circuits import lowering_compare as LC

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
V = 12288
F32_SPECIALS = np.array([0, 0x80000000, 1, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001,
                         0x3F800000, 0xBF800000], np.uint32)


def _pin(key: str) -> dict:
    return json.loads((OLD / "torch_loss.circuit-check.json").read_text())["definitions"][key]


def _f32(a) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.uint32)


def _logits(rng, rows: int) -> np.ndarray:
    x = (_f32(rng.normal(0, 3, (rows, V))) >> 16).astype(np.uint16)
    x[-1, [77, 5000, 1, 4096, 8191]] = [0x7FC1, 0x7F80, 0xFF80, 0x7F7F, 0xFF7F]
    return x


def _same(got, want) -> None:
    got, want = np.asarray(got, np.uint64), np.asarray(want, np.uint64)
    assert got.shape == want.shape and (got == want).all(), np.argwhere(got != want)[:5]


def _ev(d, *args) -> np.ndarray:
    return np.asarray(evaluate_words(d, *args), np.uint64)


def test_the_reference_is_the_replaced_numerics():
    """One row of 12,288 logits: about 4 s, most of it compiling each side's expf."""
    from op_circuits.numerics import torch_kernels as TK

    x = _logits(np.random.default_rng(1), 1)
    ts = R.tiles(x)
    m = np.stack([R.tile_max(ts[:, w]) for w in range(32)], 1)
    _same(m, TK.log_softmax_maxes(x))
    _same(np.stack([R.tile_sum_exp(ts[:, w], m) for w in range(32)], 1), TK.log_softmax_forward(x)[4])


def test_the_reference_log_softmax_is_the_replaced_definition():
    from verity.circuits.evaluation.reference import evaluate

    from op_circuits.registry import ref_prims

    rng = np.random.default_rng(2)
    x = np.concatenate([_f32(rng.normal(0, 3, (3, 16))), rng.choice(F32_SPECIALS, (1, 16))])
    for f, words in (("f32", x), ("bf16", (x >> 16).astype(np.uint16))):
        for r in words:
            want = evaluate(bind(ref_prims.LogSoftmaxRef, N=16, DT=f), r.tolist())
            assert evaluate(bind(L.ReferenceLogSoftmax, width=16, format=f), r.tolist()) == want
            assert tuple(int(v) for v in R.reference_log_softmax(r, f)) == want


def test_a_tiles_max_and_an_element_are_the_reference():
    rng = np.random.default_rng(3)
    ts = R.tiles(_logits(rng, 2))
    for w in (0, 31):
        _same(_ev(bind(L.LogSoftmaxTileMax, width=V), ts[:, w]).reshape(-1), R.tile_max(ts[:, w]))
    x = np.concatenate([(_f32(rng.normal(0, 3, 8)) >> 16).astype(np.uint16), np.array([0x7FFF, 0x7F80, 0x8000, 0xFF7F], np.uint16)])
    mx, ls = rng.choice(F32_SPECIALS, 12), rng.choice(F32_SPECIALS, 12)
    _same(_ev(L.LogSoftmaxElement, x, mx, ls).reshape(-1), R.element(x, mx, ls))


@pytest.mark.slow
def test_a_tiles_sum_is_the_reference():
    """Traces 12 expf's a thread and evaluates 384: about 10 s."""
    ts = R.tiles(_logits(np.random.default_rng(4), 2))
    m = np.stack([R.tile_max(ts[:, w]) for w in range(32)], 1)
    _same(_ev(bind(L.LogSoftmaxTileSumExp, width=V), ts[:, 7], m).reshape(-1), R.tile_sum_exp(ts[:, 7], m))


@pytest.mark.parametrize("old,new", [("LogSoftmaxAt_v1", L.LogSoftmaxElement),
                                     ("LogSoftmaxLaneMax_v1{KL=3}", bind(L.LogSoftmaxGroupMax, vectors=3))], ids=str)
def test_lowering_is_the_replaced_definitions(old, new):
    got = LC.lower(new)
    assert (got.ands, got.type) == (_pin(old)["and"], _pin(old)["type"]), old


def test_the_launch_rule():
    assert L.launch((8, 16), "float32", device="cpu") == bind(L.ReferenceLogSoftmax, width=16, format="f32")
    assert L.launch((16,), "bfloat16", device="cpu") == bind(L.ReferenceLogSoftmax, width=16, format="bf16")
    for kw in ({"device": "cuda"}, {"device": "cpu", "half_to_float": True}):
        with pytest.raises(ValueError):
            L.launch((8, V), "float32", **kw)


@pytest.mark.parametrize("d,statics", [
    (L.LogSoftmaxTileMax, {"width": 8192}), (L.LogSoftmaxTileMax, {"width": 12289}), (L.LogSoftmaxGroupMax, {"vectors": 2}),
    (L.LogSoftmaxGroupSumExp, {"vectors": 0}), (L.ReferenceLogSoftmax, {"width": 0, "format": "f32"}),
], ids=lambda a: getattr(a, "name", repr(a)))
def test_the_refusals(d, statics):
    with pytest.raises(ValueError):
        bind(d, **statics).signature()
