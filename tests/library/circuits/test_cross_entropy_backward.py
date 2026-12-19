"""`operations.loss.cross_entropy_backward`: its reference against the numpy model of the Definition it replaces, its gates
against its reference, its lowering against the replaced Boolean Definitions' pinned digests, its launch rule and refusals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.loss import cross_entropy_backward as L
from operations.loss import cross_entropy_backward_reference as R
from operations.loss import log_softmax as LS
from operations.loss import log_softmax_reference as LR
from tests.library.circuits import lowering_compare as LC

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
V = 12288
INVALID = 0xFFFFFF9C
F32_SPECIALS = np.array([0, 0x80000000, 1, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x3F800000], np.uint32)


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
    """Two rows of 12,288 logits: about 3 s, most of it compiling each side's expf."""
    from op_circuits.numerics import torch_blocks as TB

    x = _logits(np.random.default_rng(1), 2)
    t = np.array([4096 + 128 * 7 + 2, INVALID], np.uint32)
    mx = np.array([0x40A00000, 0x41000000], np.uint32)
    ls = np.full(2, 0x41140000, np.uint32)
    g = np.array([0xB9800000, 0x7FC00000], np.uint32)
    _same(R.row_backward(x, t, mx, ls, g), TB.row_backward(x, t, mx, ls, g))


def test_the_targets_and_an_elements_gradient_are_the_reference():
    t = np.array([0, 127, 128, 4095, 4096, 4096 + 128 * 5 + 3, V - 1, V, INVALID, 0xFFFFFFFF], np.uint32)
    g = np.full(len(t), 0xB9800000, np.uint32)
    g[1:4] = [0x80000000, 0x7FC00001, 0]
    _same(_ev(bind(L.CrossEntropyBackwardTargets, width=V), t, g), R.targets(t, g, V))
    for w in (0, 5):
        cols = LS.tile_columns(V, w)
        assert all(p == R.NO_POSITION or cols[p] == x for p, x in zip(R.targets(t, g, V)[:, w], t))
    rng = np.random.default_rng(5)
    n = 64
    x = np.concatenate([(_f32(rng.normal(0, 3, n - 4)) >> 16).astype(np.uint16), np.array([0x7FC1, 0x7F80, 0xFF80, 0x8000], np.uint16)])
    hit = rng.integers(0, 2, n).astype(np.uint8)
    mx, ls = rng.choice(np.array([0x40A00000, 0x41000000, 0x7F800000], np.uint32), n), np.full(n, 0x41140000, np.uint32)
    s, gr = rng.choice(F32_SPECIALS, n), np.full(n, 0xB9800000, np.uint32)
    _same(_ev(L.CrossEntropyBackwardElement, x, hit, mx, ls, s, gr).reshape(-1), R.element_backward(x, hit, mx, ls, s, gr))


@pytest.mark.slow
def test_a_tiles_gradient_is_the_reference():
    """Traces the element's expf and evaluates 384 of them a row: about 8 s."""
    x = _logits(np.random.default_rng(6), 2)
    t = np.array([4096 + 128 * 7 + 2, INVALID], np.uint32)
    g = np.array([0xB9800000, 0xB9800000], np.uint32)
    mx, ls = np.array([0x40A00000, 0x41000000], np.uint32), np.full(2, 0x41140000, np.uint32)
    tg = R.targets(t, g, V)
    got = _ev(bind(L.CrossEntropyBackwardTile, width=V), LR.tiles(x)[:, 7], tg[:, 7], mx, ls, tg[:, 32], g)
    _same(got, LR.tiles(R.row_backward(x, t, mx, ls, g))[:, 7])


@pytest.mark.parametrize("old,new", [("LogSoftmaxNllSlots_v1{V=12288}", bind(L.CrossEntropyBackwardTargets, width=V)),
                                     ("LogSoftmaxNllBackwardElem_v1", L.CrossEntropyBackwardElement)], ids=str)
def test_lowering_is_the_replaced_definitions(old, new):
    got = LC.lower(new)
    assert (got.ands, got.type) == (_pin(old)["and"], _pin(old)["type"]), old


def test_the_launch_rule():
    cuda = {"device": "cuda", "source_dtype": "bfloat16"}
    assert L.launch((256, 49152), "float32", **cuda) == bind(L.CrossEntropyBackwardRow, width=49152)
    for shape, kw in (((8, 4096), cuda), ((8, V), {"device": "cuda"})):
        with pytest.raises(ValueError):
            L.launch(shape, "float32", **kw)


@pytest.mark.parametrize("d,statics", [(L.CrossEntropyBackwardTargets, {"width": 100}), (L.CrossEntropyBackwardRow, {"width": 12289}),
                                       (L.CrossEntropyBackwardTile, {"width": 4096})], ids=lambda a: getattr(a, "name", repr(a)))
def test_the_refusals(d, statics):
    with pytest.raises(ValueError):
        bind(d, **statics).signature()
