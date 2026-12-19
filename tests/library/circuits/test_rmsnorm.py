"""`RmsNorm_v1`: its gates against its reference, its scale and apply cut, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops import fp32 as W

from operations.norm import rmsnorm as N
from operations.norm import rmsnorm_reference as R

RNG = np.random.default_rng(11)
EPS = 1e-5
EPS_BITS = W.bits_of(np.float32(EPS))


def _words(*shape: int) -> np.ndarray:
    f = (RNG.standard_normal(shape) * RNG.choice([1e-3, 1.0, 40.0], shape)).astype(np.float32)
    return (f.view(np.uint32) >> 16).astype(np.uint16)


@pytest.mark.parametrize("routine,n,block,residual", [
    ("triton_block", 64, 64, None), ("triton_block", 384, 512, None),
    ("cuda_scalar", 16, 16, "add"), ("cuda_scalar", 16, 4, None), ("cuda_vector", 16, 2, None), ("cuda_vector", 16, 2, "add"),
    ("triton_chunked", 16, 1024, None),
])
def test_gates_are_the_reference(routine, n, block, residual):
    rows = 8
    x, w, res = _words(rows, n), _words(n), _words(rows, n)
    eps = np.full(rows, EPS_BITS, np.uint32)
    warps = {"triton_chunked": 4, "triton_block": 1}.get(routine)
    t = bind(N.RmsNorm, width=n, routine=routine, block=block, warps=warps, residual=residual)
    ws = np.broadcast_to(w, (rows, n))
    want = R.rms_norm(routine, block, x, w, EPS_BITS, res if residual == "add" else None, warps=warps)
    if residual == "add":
        got = np.asarray(evaluate_words(t, x, ws, eps, res)).reshape(rows, 2 * n)
        assert np.array_equal(got[:, :n], want[0]) and np.array_equal(got[:, n:], want[1])
    else:
        assert np.array_equal(np.asarray(evaluate_words(t, x, ws, eps)).reshape(rows, n), want)


@pytest.mark.parametrize("tokens,n,residual,block", [(1, 6144, None, 768), (300, 6144, None, 256), (1, 6144, "add", 1024),
                                                     (300, 7168, "add", 256), (1, 64, None, 8)])
def test_launch_rule_of_the_vector_kernels(tokens, n, residual, block):
    assert N.launch("cuda_vector", tokens, n, residual)["block"] == block


def test_launch_rule_of_the_other_kernels():
    assert N.launch("cuda_scalar", 300, 6144, "add")["block"] == 1024
    assert N.launch("triton_chunked", 1, 6144, None) == dict(width=6144, routine="triton_chunked", block=1024, warps=4,
                                                                residual=None)
    assert N.launch("triton_block", 1, 6144, None, warps=4) == dict(width=6144, routine="triton_block", block=8192, warps=4,
                                                                      residual=None)


@pytest.mark.parametrize("routine,block,residual", [("cuda_vector", 2, None), ("cuda_scalar", 16, "add")])
def test_the_scale_and_apply_cut_is_the_norm(routine, block, residual):
    n, g, rows = 16, 8, 4
    x, w, res = _words(rows, n), _words(n), _words(rows, n)
    eps = np.full(rows, EPS_BITS, np.uint32)
    st = dict(width=n, routine=routine, block=block, warps=None, residual=residual)
    ins = (x, eps) + ((res,) if residual == "add" else ())
    scale = np.asarray(evaluate_words(bind(N.RmsNormScale, **st), *ins)).reshape(rows)
    want = R.rms_norm(routine, block, x, w, EPS_BITS, res if residual == "add" else None)
    apply = bind(N.RmsNormApply, width=g, residual=residual)
    for j in range(n // g):
        cols = slice(j * g, (j + 1) * g)
        part = (x[:, cols],) + ((res[:, cols],) if residual == "add" else ()) + (np.broadcast_to(w[cols], (rows, g)), scale)
        got = np.asarray(evaluate_words(apply, *part)).reshape(rows, -1)
        if residual == "add":
            assert np.array_equal(got[:, :g], want[0][:, cols]) and np.array_equal(got[:, g:], want[1][:, cols])
        else:
            assert np.array_equal(got, want[:, cols])
