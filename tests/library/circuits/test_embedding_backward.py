"""`TokenEmbeddingBackward_v1`: its gates against its reference on both formats and routines, the launch rule and the
bindings it refuses."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.evaluation.bits import evaluate_words

from operations import embedding_backward as E
from operations import embedding_backward_reference as R

SPECIALS = np.array([0x7FC00001, 0xFFFFFFFF, 0x80000000, 0x00000000, 0x7F800000, 0xFF800000, 0x00000001, 0x807FFFFF,
                     0x7F7FFFFF, 0xFF7FFFFF], np.uint32)
ROUTINES = ("feature_kernel", "partial_sums")


def _case(M: int, V: int, H: int, fmt: str, seed: int):
    """M ids below V with one id repeated across chunks and partials, two outside [0, V), and gradients with `SPECIALS`."""
    rng = np.random.default_rng(seed)
    t = rng.integers(0, V, M).astype(np.uint32)
    t[rng.choice(M, min(M, 23), replace=False)] = 1 % V
    if M > 2:
        t[[M // 3, M // 2]] = V, 0xFFFFFFFF
    g = np.asarray(rng.normal(0, 2, (M, H)), np.float32).view(np.uint32).reshape(-1)
    n = min(g.size, len(SPECIALS))
    g[rng.choice(g.size, n, replace=False)] = SPECIALS[:n]
    g = g.reshape(M, H)
    return t, (g >> 16).astype(np.uint16) if fmt == "bf16" else g


@pytest.mark.parametrize("routine,M", [("feature_kernel", 70), ("partial_sums", 25)])
def test_f32_gates_are_the_reference(routine, M):
    t, g = _case(M, 5, 2, "f32", M)
    d = bind(E.TokenEmbeddingBackward, tokens=M, rows=5, width=2, format="f32", routine=routine)
    got = evaluate_batch(d, t[None], g[None], kernel="reference")
    assert np.array_equal(np.asarray(got, np.uint32).reshape(5, 2), R.gradient(t, g, 5, routine))


@pytest.mark.parametrize("routine,M", [("feature_kernel", 40), ("partial_sums", 23)])
def test_bf16_gates_are_the_reference(routine, M):
    t, g = _case(M, 4, 1, "bf16", M)
    d = bind(E.TokenEmbeddingBackward, tokens=M, rows=4, width=1, format="bf16", routine=routine)
    got = evaluate_words(d, t[None], g.reshape(1, -1))
    assert np.array_equal(np.asarray(got).reshape(4, 1), R.gradient(t, g, 4, routine))


def test_launch():
    assert E.launch("aten.embedding", (1000, 64), 7, 1000, "bfloat16") == (
        "TokenEmbedding_v1", {"rows": 1000, "width": 64, "start": None})
    assert E.launch("aten.embedding_dense_backward", (4, 256, 576), 1024, 49152, "float32", capability=(12, 0)) == (
        "TokenEmbeddingBackward_v1", {"tokens": 1024, "rows": 49152, "width": 576, "format": "f32", "routine": "feature_kernel"})
    assert E.launch("aten.embedding_dense_backward", (4096, 576), 4096, 49152, "bfloat16", capability=(9, 0))[1]["routine"] == (
        "partial_sums")
    assert E.launch("aten.embedding_dense_backward", (8, 4), 8, 10, "float32") is None
    assert E.launch("aten.embedding_dense_backward", (8, 4), 8, 10, "float32", padding_idx=0, capability=(9, 0)) is None
    assert E.launch("aten.embedding_dense_backward", (8, 4), 8, 10, "float16", capability=(9, 0)) is None


@pytest.mark.parametrize("d,statics", [
    (E.TokenEmbeddingBackward, dict(tokens=0, rows=8, width=4, format="f32", routine="partial_sums")),
    (E.TokenEmbeddingBackward, dict(tokens=8, rows=8, width=4, format="f16", routine="partial_sums")),
    (E.TokenEmbeddingBackward, dict(tokens=8, rows=8, width=4, format="bf16", routine="atomic")),
    (E.TokenEmbeddingBackward, dict(tokens=1 << 16, rows=1 << 16, width=1, format="f32", routine="partial_sums")),
    (E.TokenEmbeddingBackwardMove, dict(shift_width=4, width=1, bit=4)),
    (E.TokenEmbeddingBackwardFlagsElementF32, dict(rows=1 << 16, position_width=20, routine="partial_sums")),
], ids=lambda a: getattr(a, "name", repr(a)))
def test_bind_refuses_statics_outside_the_range(d, statics):
    with pytest.raises(ValueError, match="refuses this binding"):
        bind(d, **statics)
