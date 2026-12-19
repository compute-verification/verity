"""`RmsNorm_v1{routine="aten"}` and its gradients (`rmsnorm_backward`): the references against the old numpy models and a
GPU's words, the gates against the references, and the launch rules. Their circuits are the replaced Definitions' at the bindings
`lowering_compare` compares (none of those is pinned)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.numerics import torch_kernels as TK
from op_circuits.registry import torch_train as TT
from operations.norm import rmsnorm as R
from operations.norm import rmsnorm_backward as RB
from operations.norm import rmsnorm_backward_reference as REF
from operations.norm import rmsnorm_reference as FREF
from tests.library.circuits import torch_step as NS
from tests.library.circuits.test_layer_norm import _words

NORMS = Path(__file__).parent / "fixtures" / "torch-training-norm" / "norms.npz"
EPS = 0x3727C5AC
U32 = np.uint32


def test_references_are_the_old_models():
    rng = np.random.default_rng(1)
    x, w, g = _words(rng, 16, 160), _words(rng, 160), _words(rng, 16, 160)
    y, normed, rstd = FREF.rms_norm("aten", 32, x, w, EPS)
    old = NS.rms_forward(x, np.broadcast_to(w, x.shape), 32, EPS)
    assert all(np.array_equal(a, b) for a, b in zip((y, normed, rstd), old))
    assert np.array_equal(REF.rms_norm_backward(g, x, w, rstd, 32), NS.rms_backward(g, x, np.broadcast_to(w, x.shape), rstd, 32))
    for rows in (64, 1024, 4096):
        g, h = _words(rng, 8, rows), _words(rng, 8, rows)
        blocks = RB.column_blocks(rows, 576, TT.SM120_SMS, TT.SM120_THREADS)
        assert blocks == TT.column_ctas(rows, 576)
        assert np.array_equal(REF.rms_norm_weight_gradient(g, h, blocks), NS.weight_grad(g, h, rows, 576))


def test_forward_reference_is_the_gpu():
    """Four tokens of each of five norms of a training step at 256 tokens on an sm_120 GPU."""
    d = np.load(NORMS)
    block = R.launch("aten", 256, 576, None)["block"]
    for n in range(5):
        y, normed, rstd = FREF.rms_norm("aten", block, d[f"n{n}_x"], d[f"n{n}_w"], EPS)
        assert np.array_equal(y, d[f"n{n}_y"]) and np.array_equal(normed, d[f"n{n}_hb"]) and np.array_equal(rstd, d[f"n{n}_r"])


def test_normed_gates_are_the_reference():
    rng = np.random.default_rng(5)
    x, w, r = _words(rng, 16, 8), _words(rng, 16, 8), rng.integers(0, 1 << 32, 16, dtype=np.uint64).astype(U32)
    o = evaluate_words(bind(R.RmsNormNormed, width=8), x, w, r)
    assert np.array_equal(o[:, 8:], TK.bf16(TK.mul(TK.f32(x), r[:, None])))
    assert np.array_equal(o[:, :8], TK.bf16_mul(w, o[:, 8:]))


def test_weight_gradient_gates_are_the_reference():
    rng = np.random.default_rng(9)
    g, h = _words(rng, 8, 64), _words(rng, 8, 64)
    assert np.array_equal(evaluate_words(bind(RB.RmsNormWeightGradient, rows=64, blocks=1), g, h),
                          REF.rms_norm_weight_gradient(g, h, 1))


@pytest.mark.slow
def test_forward_and_backward_gates_are_the_references():
    """At the smallest vectorized row; tracing the two takes about a minute."""
    rng = np.random.default_rng(6)
    x, w, g = _words(rng, 8, 128), _words(rng, 8, 128), _words(rng, 8, 128)
    o = evaluate_words(bind(R.RmsNorm, width=128, routine="aten", block=32, warps=None, residual=None), x, w,
                       np.full(8, EPS, U32))
    y, normed, rstd = o[:, :128], o[:, 128:256], o[:, 256].astype(U32)
    want = FREF.rms_norm("aten", 32, x[:1], w[0], EPS)
    assert np.array_equal(y[:1], want[0]) and np.array_equal(normed[:1], want[1]) and np.array_equal(rstd[:1], want[2])
    got = evaluate_words(bind(RB.RmsNormBackward, width=128, block=32), g, x, w, rstd)
    assert np.array_equal(got[:1], REF.rms_norm_backward(g[:1], x[:1], w[0], rstd[:1], 32))


def test_launch():
    assert R.launch("aten", 256, 576, None) == {"width": 576, "routine": "aten", "block": 32, "warps": None, "residual": None}
    assert RB.launch(rows=4096, width=576, multiprocessors=188, threads=1536) == (
        {"width": 576, "block": 32}, {"rows": 4096, "blocks": 64})
    for bad in (lambda: R.launch("aten", 256, 64, None), lambda: RB.launch(rows=32, width=576, multiprocessors=188, threads=1536)):
        with pytest.raises(ValueError):
            bad()
