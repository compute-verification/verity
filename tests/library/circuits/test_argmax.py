"""`ArgmaxIndex_v1`: its reference on stated rows, its gates against its reference, and the launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import argmax as A
from operations.sample import argmax_reference as R

RNG = np.random.default_rng(11)
EDGES = {"bf16": [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0x3F81, 0xBF80, 0x0001],
         "f32": [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x3F800000, 0x3F800001, 0xBF800000, 1]}


def _rows(n: int, V: int, fmt: str) -> np.ndarray:
    """Random words, two in five an edge (zeros, infinities, NaNs, ties), the first five rows edges only."""
    edges = np.array(EDGES[fmt], np.uint16 if fmt == "bf16" else np.uint32)
    w = RNG.integers(0, 1 << edges.itemsize * 8, size=(n, V), dtype=np.uint64).astype(edges.dtype)
    m = RNG.random((n, V)) < 0.4
    w[m] = RNG.choice(edges, size=int(m.sum()))
    w[:5] = RNG.choice(edges[:4], size=(5, V))
    return w


def _eq(a, b) -> bool:
    return np.array_equal(np.asarray(a).astype(np.int64) & 0xFFFFFFFF, np.asarray(b).astype(np.int64) & 0xFFFFFFFF)


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("row,skipped,selected", [
    ([1.0, 2.0, 2.0], 1, 1), ([0.0, -0.0], 0, 0), ([-0.0, 0.0, 1.0], 2, 2), ([NAN, 5.0], 0, 0), ([1.0, NAN, 3.0], 2, 1),
    ([-INF, -INF], 0, 0), ([-INF, NAN, NAN], 0, 1), ([3.0], 0, 0)])
def test_reference(row, skipped, selected):
    f32 = np.array([row], np.float32).view(np.uint32)
    bf16 = (f32 >> 16).astype(np.uint16)
    for words, fmt in ((f32, "f32"), (bf16, "bf16")):
        assert R.argmax(words, fmt, "skipped").tolist() == [skipped]
        assert R.argmax(words, fmt, "selected").tolist() == [selected]


@pytest.mark.parametrize("fmt,nan,red", [("bf16", "skipped", "tree"), ("bf16", "selected", "tree"), ("f32", "skipped", "tree"),
                                         ("f32", "selected", "tree"), ("bf16", "skipped", "scan"), ("f32", "skipped", "scan")])
def test_gates_are_the_reference(fmt, nan, red):
    for V in (2, 70):
        x = _rows(32, V, fmt)
        assert _eq(evaluate_words(bind(A.ArgmaxIndex, width=V, format=fmt, nan=nan, reduction=red), x), R.argmax(x, fmt, nan))


def test_launch():
    assert A.launch("aten.argmax", 154880, "bfloat16") == dict(width=154880, format="bf16", nan="selected", reduction="tree")
    assert A.launch("greedy_sample", 151936, "bfloat16") == dict(width=151936, format="bf16", nan="skipped", reduction="scan")
    with pytest.raises(ValueError):
        A.launch("aten.argmax", 16, "float16")
    with pytest.raises(ValueError):
        bind(A.ArgmaxIndex, width=16, format="bf16", nan="selected", reduction="scan").signature()


def test_step_is_the_reference():
    rng = np.random.default_rng(7)
    carry = rng.integers(0, 1 << 32, size=(64, 3), dtype=np.uint64)
    x = rng.integers(0, 1 << 32, size=(64, 1), dtype=np.uint64)
    x[:8, 0] = [0x7FC00000, 0, 0x80000000, 0x3F800000, 0xFF800000, 0x7F800000, 1, 0x80000001]
    carry[:8, 0] = [0, 0x80000000, 0, 0x7FC00000, 0, 0x7F800000, 0x80000001, 1]
    best, best_i, i = carry.T
    with np.errstate(invalid="ignore"):
        gt = x[:, 0].astype(np.uint32).view(np.float32) > best.astype(np.uint32).view(np.float32)
    index = np.where(gt, i, best_i)
    want = np.stack([np.where(gt, x[:, 0], best), index, (i + 1) & 0xFFFFFFFF, index], 1)
    assert _eq(evaluate_words(bind(A.ArgmaxIndexStep), carry, x), want)
