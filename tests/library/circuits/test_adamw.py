"""`operations.optimizer.adamw`: its reference against the replaced Definition, its gates against its reference, and its launch
rule; its pins equal the replaced Definitions' (circuit-check)."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.registry import torch_optim as TO
from operations.optimizer import adamw as A
from operations.optimizer import adamw_reference as R

U32, U64 = np.uint32, np.uint64
SPECIALS = np.array([0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x3F000000, 0x3EFFFFFF,
                     0xBF000000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001, 0x7FFFFFFF], U32)
FLAGS = {"fma": 1, "mul_add": 0}


def _words(rng, n: int, scale: float = 1.0) -> np.ndarray:
    normal = (rng.standard_normal(n) * scale * np.exp2(rng.integers(-40, 10, n))).astype(np.float32).view(U32)
    raw = rng.integers(0, 1 << 32, n, dtype=np.uint64).astype(U32)
    pick = rng.integers(0, 10, n)
    return np.where(pick < 6, normal, np.where(pick < 8, raw, SPECIALS[rng.integers(0, len(SPECIALS), n)])).astype(U32)


def _scalars(rng, n: int) -> np.ndarray:
    """Scalars of a recipe (lr 3e-4, betas (0.9, 0.95), eps 1e-8, weight decay 0.1) at random steps, a tenth raw words."""
    rows = []
    for _ in range(n):
        t = float(rng.integers(1, 1 << 20))
        bc1, bc2 = 1 - 0.9 ** t, 1 - 0.95 ** t
        rows.append([1 - 3e-4 * 0.1, 1 - 0.9, 0.95, 1 - 0.95, bc2 ** 0.5, 1e-8, (3e-4 / bc1) * -1])
    k = np.array(rows, np.float32).view(U32)
    return np.where(rng.random(k.shape) < 0.1, _words(rng, k.size).reshape(k.shape), k).astype(U32)


def _state(rng, n: int, width: int = 1):
    p, g, m = (_words(rng, n * width, s).reshape(n, width) for s in (0.04, 1e-3, 1e-3))
    v = np.abs(_words(rng, n * width, 1e-3).view(np.float32) ** 2).view(U32).reshape(n, width)
    return p, g, m, v, _scalars(rng, n)


@pytest.mark.parametrize("contraction", A.CONTRACTIONS)
def test_adamw_reference_is_the_replaced_definition(contraction):
    rng = np.random.default_rng(3)
    p, g, m, v, k = _state(rng, 300)
    old = evaluate_words(bind(TO.AdamWForeach, N=1, LERP_FMA=FLAGS[contraction], BF16=1), p, g, m, v, k).reshape(300, 4)
    want = R.adamw_step(contraction, "bf16", p, g, m, v, k)
    for j in range(4):
        assert np.array_equal(old[:, j], want[j].reshape(-1)), j


@pytest.mark.parametrize("contraction,copy", [("fma", None), ("mul_add", "bf16")])
def test_adamw_gates_are_the_reference(contraction, copy):
    rng = np.random.default_rng(5)
    p, g, m, v, k = _state(rng, 12, 2)
    got = evaluate_words(bind(A.AdamWStep, width=2, contraction=contraction, copy=copy), p, g, m, v, k)
    want = R.adamw_step(contraction, copy, p, g, m, v, k)
    assert np.array_equal(np.asarray(got).reshape(12, len(want), 2), np.stack(want, 1))


def _f64(x) -> np.ndarray:
    return np.asarray(x, np.float64).view(U64)


@pytest.mark.slow
def test_scalars_are_the_reference():
    """The whole host computation, glibc's pow included, on a few recipes: about 80 s, the only test that evaluates the
    bias corrections' and the square root's gates."""
    rng = np.random.default_rng(11)
    n = 6
    lr = _f64(10 ** rng.uniform(-6, -1, n))
    b1, b2 = _f64(rng.choice([0.9, 0.0, 0.99], n)), _f64(rng.choice([0.95, 0.999, 0.5], n))
    eps, wd = _f64(rng.choice([1e-8, 0.0], n)), _f64(rng.choice([0.1, 0.0], n))
    step = np.array(rng.choice([0.0, 1.0, 9.0, 999.0, 2.5], n), np.float32).view(U32)
    got = np.asarray(evaluate_words(bind(A.AdamWStepScalars), lr, b1, b2, eps, wd, step)).reshape(n, 9)
    for i in range(n):
        words, t, ok = R.adamw_step_scalars(*(int(a[i]) for a in (lr, b1, b2, eps, wd, step)))
        assert (int(got[i, 7]), bool(got[i, 8])) == (t, ok), i
        if ok:
            assert got[i, :7].tolist() == words, i


def test_scalar_words_are_the_reference():
    rng = np.random.default_rng(19)
    n = 40
    lr, eps = _f64(10 ** rng.uniform(-6, -1, n)), _f64(rng.choice([1e-8, 0.0, 1e300], n))
    b1, b2 = _f64(rng.choice([0.9, 0.0, 0.99], n)), _f64(rng.choice([0.95, 0.999, 0.5], n))
    wd, t = _f64(rng.choice([0.1, 0.0, -1.0], n)), rng.integers(1, 1 << 20, n).astype(np.float64)
    bc1, s2 = _f64(1 - b1.view(np.float64) ** t), _f64((1 - b2.view(np.float64) ** t) ** 0.5)
    one = np.ones((n, 1), np.uint8)
    got = np.asarray(evaluate_words(A.AdamWStepScalarsWords, lr, b1, b2, eps, wd, bc1, s2, one, one)).reshape(n, 8)
    for i in range(n):
        step = int(np.array([t[i] - 1], np.float32).view(U32)[0])
        words, _, ok = R.adamw_step_scalars(*(int(a[i]) for a in (lr, b1, b2, eps, wd)), step)
        assert bool(got[i, 7]) == ok, i
        if ok:
            assert got[i, :7].tolist() == words, i


def test_launch_rule():
    assert A.launch((128, 64), dtype="float32", copy_dtype="bfloat16") == [
        (A.AdamWStepScalars, {}), (A.AdamWStep, dict(width=64, contraction="fma", copy="bf16"))]
    assert A.launch((64,), dtype="float32")[1][1]["copy"] is None
    for bad in (dict(fused=True), dict(amsgrad=True), dict(device="cpu"), dict(dtype="bfloat16")):
        with pytest.raises(ValueError):
            A.launch((64,), **{"dtype": "float32", **bad})
    with pytest.raises(ValueError):
        A.launch((100,), dtype="float32")
