"""`RotaryEmbedding_v1`: its reference against the Definitions it replaces, its gates against its reference, and its lowering
against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.position import rope as R
from operations.position import rope_reference as REF
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
EDGES = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x0001, 0x8001], np.uint16)


def _words(*shape: int) -> np.ndarray:
    w = RNG.integers(0, 1 << 16, size=int(np.prod(shape)), dtype=np.uint16)
    w[:len(EDGES)] = EDGES[:w.size]
    return RNG.permutation(w).reshape(shape)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _old_head(pairing: str, x: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """vLLM's head by the old word primitives: `RoPEHead_v1` (neox) and `RoPEHeadGptJ_v2` (gptj)."""
    from op_circuits.registry import prims as P

    D = x.shape[-1]
    Rh = D // 2
    out = np.empty_like(x)
    for idx in np.ndindex(x.shape[:-1]):
        row, c, s = x[idx], cs[idx[:-1]][:Rh], cs[idx[:-1]][Rh:]
        for i in range(Rh):
            if pairing == "halves":
                a, b = int(row[i]), int(row[i + Rh])
                out[idx + (i,)] = P.RopeOut.evaluate(a, b, int(c[i]), int(s[i]))
                out[idx + (i + Rh,)] = P.RopeOutAdd.evaluate(a, b, int(c[i]), int(s[i]))
            else:
                a, b = int(row[2 * i]), int(row[2 * i + 1])
                out[idx + (2 * i,)] = P.RopeOut.evaluate(a, b, int(c[i]), int(s[i]))
                out[idx + (2 * i + 1,)] = P.RopeOutAdd.evaluate(b, a, int(s[i]), int(c[i]))
    return out


@pytest.mark.parametrize("pairing", ["halves", "interleaved"])
def test_vllm_reference_is_the_replaced_word_definitions(pairing):
    x, cs = _words(32, 2, 16), _words(32, 16)
    assert np.array_equal(REF.rotary_embedding(x, cs, pairing=pairing, routine="vllm"), _old_head(pairing, x, cs))


def test_inductor_reference_is_the_replaced_twins():
    from op_circuits.numerics import inductor_rows as IR

    x, cs, w = _words(16, 2, 64), _words(16, 64), _words(64)
    assert np.array_equal(REF.rotary_embedding(x, cs, pairing="halves", routine="inductor"), IR.rope_rows(x, cs))
    eps = int(np.float32(1e-6).view(np.uint32))
    got = REF.rotary_embedding(x, cs, pairing="halves", routine="inductor", norm=(1, 64, 1), weight=w, eps=eps)
    want = IR.qk_norm_rope_rows(x, w, cs, NHEADS=2, D=64, EPS=1e-6, XBLOCK=1, R0_BLOCK=64, NUM_WARPS=1)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("pairing,routine", [("halves", "vllm"), ("interleaved", "vllm"), ("halves", "inductor")])
def test_gates_are_the_reference(pairing, routine):
    n, heads, width = 32, 2, 8
    x, cs = _words(n, heads, width), _words(n, width)
    t = bind(R.RotaryEmbedding, heads=heads, width=width, pairing=pairing, routine=routine, norm=None)
    assert np.array_equal(evaluate_words(t, x, cs), REF.rotary_embedding(x, cs, pairing=pairing, routine=routine))


def test_qk_norm_gates_are_the_reference():
    n, D = 4, 64
    x, cs, w = _words(n, 1, D), _words(n, D), _words(D)
    x = (x & 0x8FFF) | 0x3000
    eps = int(np.float32(1e-6).view(np.uint32))
    t = bind(R.RotaryEmbedding, heads=1, width=D, pairing="halves", routine="inductor", norm=(1, 64, 1))
    got = evaluate_words(t, x, np.broadcast_to(w, (n, D)).copy(), np.full(n, eps, dtype=np.uint32), cs)
    want = REF.rotary_embedding(x, cs, pairing="halves", routine="inductor", norm=(1, 64, 1), weight=w, eps=eps)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("module,key,target", [
    ("boolean_rope", "RopeOut_v2", bind(R.RotaryEmbeddingElement, half="first")),
    ("boolean_rope", "RopeOutAdd_v2", bind(R.RotaryEmbeddingElement, half="second")),
    ("boolean_rope", "RoPEHead_v2{D=8}", bind(R.RotaryEmbeddingHead, width=8, pairing="halves", routine="vllm", norm=None)),
    ("boolean_rope", "RoPE_v2{NHEADS=2,D=8}",
     bind(R.RotaryEmbedding, heads=2, width=8, pairing="halves", routine="vllm", norm=None)),
    ("boolean_rope", "RoPEGptJ_v3{NHEADS=2,D=8}",
     bind(R.RotaryEmbedding, heads=2, width=8, pairing="interleaved", routine="vllm", norm=None)),
    ("boolean_sigma", "InductorRoPE_v2{NHEADS=1,D=4}",
     bind(R.RotaryEmbedding, heads=1, width=4, pairing="halves", routine="inductor", norm=None)),
])
def test_lowering_is_the_replaced_definitions(module, key, target):
    got = L.lower(target)
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch():
    assert R.launch(routine="vllm", heads=4, head_dim=64, rotary_dim=64, is_neox=False) == dict(
        heads=4, width=64, pairing="interleaved", routine="vllm", norm=None)
    with pytest.raises(ValueError):
        R.launch(routine="inductor", heads=4, head_dim=64, rotary_dim=64, is_neox=False)
    with pytest.raises(ValueError):
        R.launch(routine="vllm", heads=4, head_dim=128, rotary_dim=64, is_neox=True)
