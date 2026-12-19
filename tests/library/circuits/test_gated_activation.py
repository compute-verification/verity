"""`GatedActivation_v1`: its reference against the Definitions it replaces, its gates against its reference, and its lowering against
the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.activation import gated as G
from operations.activation import gated_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(7)
N = 512


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _words(n: int = N) -> np.ndarray:
    w = RNG.integers(0, 1 << 16, size=n, dtype=np.uint16)
    edges = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0xC2B2, 0xC2C0, 0x0001, 0x8001], np.uint16)
    return np.concatenate([edges, w[len(edges):]])


def _old_word(act: str, math: str):
    from op_circuits.registry import act as A
    from op_circuits.registry import dense as D
    from op_circuits.registry import prims as P

    return {("silu", "correctly_rounded"): P.SiluMulBf16.evaluate, ("silu", "cuda_expf"): A.SiluMulBf16.evaluate,
            ("gelu_tanh", "cuda"): D.GeluTanhMulBf16.evaluate, ("gelu_erf", "cuda"): lambda g, _u: A.GeluErfBf16.evaluate(g)}[(act, math)]


@pytest.mark.parametrize("act,math", [("silu", "correctly_rounded"), ("silu", "cuda_expf"), ("gelu_tanh", "cuda"), ("gelu_erf", "cuda")])
def test_reference_is_the_replaced_word_definitions(act, math):
    g, u = _words(), _words()[::-1].copy()
    up = None if act == "gelu_erf" else u
    got = R.gated_activation(act, math, g, up)
    old = _old_word(act, math)
    want = np.array([old(int(a), int(b)) for a, b in zip(g, u)], dtype=np.uint16)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("act,math,up", [("silu", "correctly_rounded", True), ("silu", "cuda_expf", True), ("gelu_erf", "cuda", False)])
def test_gates_are_the_reference(act, math, up):
    n, I = 64, 8
    g, u = _words(n * I).reshape(n, I), _words(n * I)[::-1].reshape(n, I)
    t = bind(G.GatedActivation, width=I, activation=act, routine=math, gated=up, quantization=None)
    got = evaluate_words(t, g, u) if up else evaluate_words(t, g)
    assert np.array_equal(got, R.gated_activation(act, math, g, u if up else None))


@pytest.mark.parametrize("old,module,key,statics", [
    ("SiluMulBf16_v4", "act", "SiluMulBf16_v4", dict(width=1, activation="silu", routine="cuda_expf", gated=True)),
    ("SiluMulBf16_v3", "boolean_silu", "SiluMulBf16_v3", dict(width=1, activation="silu", routine="correctly_rounded", gated=True)),
    ("GeluErfBf16_v2", "boolean_gelu_erf", "GeluErfBf16_v2", dict(width=1, activation="gelu_erf", routine="cuda", gated=False)),
])
def test_lowering_is_the_replaced_definitions(old, module, key, statics):
    got = L.lower(bind(G.GatedActivation, quantization=None, **statics))
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), old
