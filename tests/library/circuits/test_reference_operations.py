"""`operations.reference`: its Definitions and its numpy reference against the reference Definitions they replace, on random words,
and its lowerings against theirs."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.reference import evaluate

from operations import reference as R
from operations import reference_numpy as N

RNG = np.random.default_rng(11)
EDGES = {"bf16": [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x3F80, 0xBF80],
         "f32": [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x00000001, 0x3F800000, 0xBF800000]}


def _words(format: str, *shape: int, edges: bool = False) -> np.ndarray:
    """Finite words of moderate magnitude, with the special words mixed in when ``edges``."""
    n = int(np.prod(shape))
    x = RNG.normal(0, 2, n).astype(np.float32)
    w = x.view(np.uint32) if format == "f32" else (x.view(np.uint32) >> 16).astype(np.uint16)
    if edges:
        k = min(n, len(EDGES[format]))
        w[RNG.choice(n, k, replace=False)] = EDGES[format][:k]
    return w.reshape(shape)


def _same(new, reference, *args):
    flat = [np.asarray(a).ravel().tolist() if np.ndim(a) else int(a) for a in args]
    assert evaluate(new, *flat) == tuple(int(v) for v in np.ravel(reference))


@pytest.mark.parametrize("format", ["bf16", "f32"])
@pytest.mark.parametrize("operation", ["add", "multiply", "relu", "silu"])
def test_pointwise(format, operation):
    x, y = _words(format, 6, edges=True), _words(format, 6, edges=True)[::-1].copy()
    two = R.POINTWISE[operation] == 2
    args = (x, y) if two else (x,)
    _same(bind(R.ReferencePointwise, width=6, format=format, operation=operation),
          N.pointwise(operation, format, *args), *args)


def test_gelu_tanh():
    x = _words("bf16", 2, edges=True)
    _same(bind(R.ReferencePointwise, width=2, format="bf16", operation="gelu_tanh"),
          N.pointwise("gelu_tanh", "bf16", x), x)


@pytest.mark.parametrize("format,bias", [("bf16", True), ("f32", False)])
def test_linear(format, bias):
    x, w, b = _words(format, 5), _words(format, 3, 5), _words(format, 3)
    args = (x, w, b) if bias else (x, w)
    _same(bind(R.ReferenceLinear, depth=5, width=3, format=format, bias=bias),
          N.linear(x, w, b if bias else None, format), *args)


@pytest.mark.parametrize("format", ["bf16", "f32"])
def test_norms(format):
    x, w, b, eps = _words(format, 6), _words(format, 6), _words(format, 6), int(N.const(1e-5))
    _same(bind(R.ReferenceRmsNorm, width=6, format=format),
          N.rms_norm(x, w, eps, format), x, w, eps)
    _same(bind(R.ReferenceLayerNorm, width=6, format=format),
          N.layer_norm(x, w, b, eps, format), x, w, b, eps)


@pytest.mark.parametrize("format", ["bf16", "f32"])
def test_softmax_and_rotary(format):
    x = _words(format, 5)
    _same(bind(R.ReferenceSoftmax, width=5, format=format), N.softmax(x, format), x)
    h, c, s = _words(format, 2, 4), _words(format, 4), _words(format, 4)
    _same(bind(R.ReferenceRotaryEmbedding, heads=2, width=4, format=format),
          N.rotary_embedding(h, c, s, format), h, c, s)


@pytest.mark.parametrize("format,scale", [("bf16", "multiply"), ("f32", "divide")])
def test_attention(format, scale):
    q, k, v = _words(format, 4, 4), _words(format, 3, 2, 4), _words(format, 3, 2, 4)
    _same(bind(R.ReferenceAttention, keys=3, heads=4, kv_heads=2, width=4, format=format, scale=scale),
          N.attention(q, k, v, format, scale), q, k, v)


@pytest.mark.parametrize("format", ["bf16", "f32"])
def test_embedding_and_argmax(format):
    table = _words(format, 8, 3)
    for token in (0, 5, 8, 0xFFFFFFFF):
        _same(bind(R.ReferenceEmbedding, rows=8, width=3, format=format),
              N.embedding(token, table, format), token, table)
    logits = _words(format, 8)
    logits[5] = logits[2] = logits[np.argmax(N._f(N.widen(logits, format)))]
    _same(bind(R.ReferenceArgmax, width=8, format=format), N.argmax(logits, format), logits)


def test_launch():
    assert R.launch("linear", "bfloat16", (5,), outputs=3, bias=True) == bind(R.ReferenceLinear, depth=5, width=3, format="bf16", bias=True)
    assert R.launch("rotary_embedding", "float32", (2, 4)) == bind(R.ReferenceRotaryEmbedding, heads=2, width=4, format="f32")
    assert R.launch("argmax", "float32", (8,)) == bind(R.ReferenceArgmax, width=8, format="f32")
