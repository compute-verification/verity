"""`operations.loss.cross_entropy`: its reference against the numpy model of the Definition it replaces, its row end against
its reference, its launch rule and refusals. The row's lowering is its tiles' (`test_log_softmax`) and its Calls'."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.loss import cross_entropy as L
from operations.loss import cross_entropy_reference as R

V = 12288
INVALID = 0xFFFFFF9C
F32_SPECIALS = np.array([0, 0x80000000, 1, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x3F800000], np.uint32)


def _f32(a) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.uint32)


def _same(got, want) -> None:
    got, want = np.asarray(got, np.uint64), np.asarray(want, np.uint64)
    assert got.shape == want.shape and (got == want).all(), np.argwhere(got != want)[:5]


def test_the_reference_is_the_replaced_numerics():
    """Two rows of 12,288 logits: about 6 s, most of it compiling each side's expf and logf."""
    from op_circuits.numerics import torch_blocks as TB

    rng = np.random.default_rng(1)
    x = (_f32(rng.normal(0, 3, (2, V))) >> 16).astype(np.uint16)
    x[1, [77, 5000, 1]] = [0x7FC1, 0x7F80, 0xFF80]
    t = np.array([4096 * 2 + 128 * 31 + 127, INVALID], np.uint32)
    _same(R.row(x, t), np.stack(TB.row(x, t), 1))


def test_the_row_end_is_the_reference():
    rng = np.random.default_rng(4)
    m = np.concatenate([_f32(rng.normal(0, 3, (6, 32))), rng.choice(F32_SPECIALS, (2, 32))])
    s = np.concatenate([_f32(rng.uniform(0, 400, (6, 32))), rng.choice(F32_SPECIALS, (2, 32))])
    xt = np.concatenate([(_f32(rng.normal(0, 3, 4)) >> 16).astype(np.uint16), np.array([0x7FFF, 0x7F80, 0x8000, 0xFF7F], np.uint16)])
    _same(evaluate_words(L.CrossEntropyRowEnd, m, s, xt), R.row_end(m, s, xt))


def test_the_launch_rule():
    cuda = {"device": "cuda", "source_dtype": "bfloat16"}
    assert L.launch((256, 49152), "float32", **cuda) == bind(L.CrossEntropyRow, width=49152)
    for shape, kw in (((8, 4096), cuda), ((8, V), {"device": "cuda"}), ((8, V), {**cuda, "device": "cpu"})):
        with pytest.raises(ValueError):
            L.launch(shape, "float32", **kw)


@pytest.mark.parametrize("width", [4096, 12289])
def test_the_refusals(width):
    with pytest.raises(ValueError):
        bind(L.CrossEntropyRow, width=width).signature()
