"""`operations.optimizer.gradient_clip`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.optimizer import gradient_clip as G
from operations.optimizer import gradient_clip_reference as R
from tests.library.circuits.test_adamw import _f64

U32 = np.uint32


def _bf16_grads(rng, n: int) -> np.ndarray:
    g = (rng.standard_normal(n) * 1e-2).astype(np.float32).view(U32) >> 16
    spec = np.array([0, 0x8000, 0x7F80, 0x7FC0, 0x0001, 0x8001], np.uint16)
    return np.where(rng.random(n) < 0.05, spec[rng.integers(0, len(spec), n)], g).astype(np.uint16)


def test_clip_gates_are_the_reference():
    rng = np.random.default_rng(17)
    rows = 6
    g3, g4 = _bf16_grads(rng, 3 * rows).reshape(rows, 3), _bf16_grads(rng, 4 * rows).reshape(rows, 4)
    m = _f64(rng.choice([1.0, 0.5, 1e-3, 1e40], rows))
    g = np.concatenate([g3, g4], 1)
    got = np.asarray(evaluate_words(bind(G.GradientNormClip, widths=(3, 4)), g, m)).reshape(rows, 8)
    for i in range(rows):
        total, (c3, c4) = R.gradient_norm_clip([g3[i], g4[i]], int(m[i]))
        assert got[i].tolist() == [total, *c3.tolist(), *c4.tolist()], i


def test_launch_rule():
    assert G.launch((3, 4), dtype="bfloat16") == [(G.GradientNormClip, dict(widths=(3, 4)))]
    for bad in (dict(dtype="float32"), dict(foreach=False), dict(norm_type=1.0)):
        with pytest.raises(ValueError):
            G.launch((3,), **{"dtype": "bfloat16", **bad})
