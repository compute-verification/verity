"""`operations.reference`: its Definitions and its numpy reference against the reference Definitions they replace, on random words,
and its lowerings against theirs."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.reference import evaluate

from op_circuits.registry import ref_prims as OLD
from op_circuits.registry import value_inputs as OLD_VALUE
from operations import reference as R
from operations import reference_numpy as N
from tests.library.circuits import lowering_compare as L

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


def _same(old, new, reference, *args):
    flat = [np.asarray(a).ravel().tolist() if np.ndim(a) else int(a) for a in args]
    want = evaluate(old, *flat)
    assert evaluate(new, *flat) == want
    assert tuple(int(v) for v in np.ravel(reference)) == want


@pytest.mark.parametrize("format", ["bf16", "f32"])
@pytest.mark.parametrize("operation,old", [("add", OLD.AddRef), ("multiply", OLD.MulRef), ("relu", OLD.ReluRef), ("silu", OLD.SiluRef)])
def test_pointwise(format, operation, old):
    x, y = _words(format, 6, edges=True), _words(format, 6, edges=True)[::-1].copy()
    two = R.POINTWISE[operation] == 2
    args = (x, y) if two else (x,)
    _same(bind(old, N=6, DT=format), bind(R.ReferencePointwise, width=6, format=format, operation=operation),
          N.pointwise(operation, format, *args), *args)


def test_gelu_tanh():
    x = _words("bf16", 2, edges=True)
    _same(bind(OLD.GeluRef, N=2, DT="bf16", APPROX="tanh"), bind(R.ReferencePointwise, width=2, format="bf16", operation="gelu_tanh"),
          N.pointwise("gelu_tanh", "bf16", x), x)


@pytest.mark.parametrize("format,bias", [("bf16", True), ("f32", False)])
def test_linear(format, bias):
    x, w, b = _words(format, 5), _words(format, 3, 5), _words(format, 3)
    args = (x, w, b) if bias else (x, w)
    _same(bind(OLD.LinearRef, K=5, N=3, DT=format, BIAS=bias), bind(R.ReferenceLinear, width=5, outputs=3, format=format, bias=bias),
          N.linear(x, w, b if bias else None, format), *args)


@pytest.mark.parametrize("format", ["bf16", "f32"])
def test_norms(format):
    x, w, b, eps = _words(format, 6), _words(format, 6), _words(format, 6), int(N.const(1e-5))
    _same(bind(OLD_VALUE.RMSNormRefV2, N=6, DT=format), bind(R.ReferenceRmsNorm, width=6, format=format),
          N.rms_norm(x, w, eps, format), x, w, eps)
    _same(bind(OLD_VALUE.LayerNormRefV2, N=6, DT=format), bind(R.ReferenceLayerNorm, width=6, format=format),
          N.layer_norm(x, w, b, eps, format), x, w, b, eps)
    assert evaluate(bind(OLD.RMSNormRef, N=6, EPS=1e-5, DT=format), x.tolist(), w.tolist()) == \
        evaluate(bind(R.ReferenceRmsNorm, width=6, format=format), x.tolist(), w.tolist(), eps)


@pytest.mark.parametrize("format", ["bf16", "f32"])
def test_softmax_and_rotary(format):
    x = _words(format, 5)
    _same(bind(OLD.SoftmaxRef, N=5, DT=format), bind(R.ReferenceSoftmax, width=5, format=format), N.softmax(x, format), x)
    h, c, s = _words(format, 2, 4), _words(format, 4), _words(format, 4)
    _same(bind(OLD.RoPEHeadsRef, NHEADS=2, D=4, DT=format), bind(R.ReferenceRotaryEmbedding, heads=2, width=4, format=format),
          N.rotary_embedding(h, c, s, format), h, c, s)


@pytest.mark.parametrize("format,scale", [("bf16", "multiply"), ("f32", "divide")])
def test_attention(format, scale):
    q, k, v = _words(format, 4, 4), _words(format, 3, 2, 4), _words(format, 3, 2, 4)
    old = bind(OLD.EagerAttentionRef, T=3, NH=4, KVH=2, D=4, DT=format, SCALE_OP={"multiply": "mul", "divide": "div"}[scale])
    _same(old, bind(R.ReferenceAttention, keys=3, heads=4, kv_heads=2, width=4, format=format, scale=scale),
          N.attention(q, k, v, format, scale), q, k, v)


@pytest.mark.parametrize("format", ["bf16", "f32"])
def test_embedding_and_argmax(format):
    table = _words(format, 8, 3)
    for token in (0, 5, 8, 0xFFFFFFFF):
        _same(bind(OLD.EmbeddingRef, V=8, H=3, DT=format), bind(R.ReferenceEmbedding, vocabulary=8, width=3, format=format),
              N.embedding(token, table, format), token, table)
    logits = _words(format, 8)
    logits[5] = logits[2] = logits[np.argmax(N._f(N.widen(logits, format)))]
    _same(bind(OLD.ArgmaxRef, V=8, DT=format), bind(R.ReferenceArgmax, vocabulary=8, format=format), N.argmax(logits, format), logits)


@pytest.mark.parametrize("old,new", [
    ('DotRef_v1{K=4}', 'ReferenceDot_v1{width=4}'),
    ('AddRef_v1{N=2,DT="bf16"}', 'ReferencePointwise_v1{width=2,format="bf16",operation="add"}'),
    ('ReluRef_v1{N=2,DT="f32"}', 'ReferencePointwise_v1{width=2,format="f32",operation="relu"}'),
    ('RoPERef_v1{D=4,DT="bf16"}', 'ReferenceRotaryEmbeddingHead_v1{width=4,format="bf16"}'),
    ('EmbeddingRef_v1{V=8,H=4,DT="bf16"}', 'ReferenceEmbedding_v1{vocabulary=8,width=4,format="bf16"}'),
    ('ArgmaxRef_v1{V=8,DT="f32"}', 'ReferenceArgmax_v1{vocabulary=8,format="f32"}'),
])
def test_lowering_is_the_replaced_definitions(old, new):
    a, b = L.compare(old, new)
    assert (a.ands, a.type) == (b.ands, b.type)


def test_launch():
    assert R.launch("linear", "bfloat16", (5,), outputs=3, bias=True) == bind(R.ReferenceLinear, width=5, outputs=3, format="bf16", bias=True)
    assert R.launch("rotary_embedding", "float32", (2, 4)) == bind(R.ReferenceRotaryEmbedding, heads=2, width=4, format="f32")
    assert R.launch("argmax", "float32", (8,)) == bind(R.ReferenceArgmax, vocabulary=8, format="f32")
