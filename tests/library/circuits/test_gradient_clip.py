"""`operations.optimizer.gradient_clip`: its reference against the old numerics, its gates against its reference, its lowerings
against the replaced Definitions' pinned digests, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.numerics import torch_kernels as TK
from operations.optimizer import gradient_clip as G
from operations.optimizer import gradient_clip_reference as R
from tests.library.circuits import lowering_compare as L
from tests.library.circuits.test_adamw import _f64

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
U32 = np.uint32


def _bf16_grads(rng, n: int) -> np.ndarray:
    g = (rng.standard_normal(n) * 1e-2).astype(np.float32).view(U32) >> 16
    spec = np.array([0, 0x8000, 0x7F80, 0x7FC0, 0x0001, 0x8001], np.uint16)
    return np.where(rng.random(n) < 0.05, spec[rng.integers(0, len(spec), n)], g).astype(np.uint16)


def test_clip_reference_is_the_old_numerics():
    rng = np.random.default_rng(13)
    grads = [_bf16_grads(rng, n) for n in (3, 4, 65537, 200)]
    total, clipped = R.gradient_norm_clip(grads, int(_f64(1.0)))
    want_total, want = TK.clip_grad_norm(grads, 1.0)
    assert total == want_total
    assert all(np.array_equal(a, b) for a, b in zip(clipped, want))
    norms = [R.tensor_norm(g) for g in grads] * 30
    assert R.total_norm(norms) == TK.vector_norm(np.array(norms, np.uint16))[1]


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


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


@pytest.mark.parametrize("module,key,new", [
    ("torch_clip", "Bf16SumSquares_v1{J=1}", bind(G.GradientNormClipSquares, width=1)),
    ("torch_clip", "NormThreadSum_v1{K=4}", bind(G.GradientNormClipThread, width=4)),
    ("torch_clip", "ClipCoef_v1", G.GradientNormClipCoefficient),
    ("torch_clip", "LpNormChunk_v1{N=3,ALIGNED=0}", bind(G.GradientNormClipTile, width=3, vectorized=False)),
    ("torch_clip", "LpNormCleanup_v1{C=1}", bind(G.GradientNormClipTensorSum, tiles=1)),
    ("torch_clip", "ForeachNorm_v1{N=3}", bind(G.GradientNormClipTensor, width=3)),
    ("torch_clip", "VectorNormBf16_v1{L=2}", bind(G.GradientNormClipTotal, width=2)),
])
def test_lowering_is_the_replaced_definitions(module, key, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch_rule():
    assert G.launch((3, 4), dtype="bfloat16") == [(G.GradientNormClip, dict(widths=(3, 4)))]
    for bad in (dict(dtype="float32"), dict(foreach=False), dict(norm_type=1.0)):
        with pytest.raises(ValueError):
            G.launch((3,), **{"dtype": "bfloat16", **bad})
