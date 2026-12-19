"""`TokenEmbeddingGradient_v1`: its reference against the kernels' model it replaces, its gates against its reference on both
formats and routines, its Calls' lowerings against the replaced Boolean Definitions' pinned digests, the training forward as
`TokenEmbedding_v1` on each token, and the launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.types import Array

from operations.training import embedding as E
from operations.training import embedding_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
SPECIALS = np.array([0x7FC00001, 0xFFFFFFFF, 0x80000000, 0x00000000, 0x7F800000, 0xFF800000, 0x00000001, 0x807FFFFF,
                     0x7F7FFFFF, 0xFF7FFFFF], np.uint32)
ROUTINES = ("feature_kernel", "partial_sums")


def _pin(key: str) -> dict:
    return json.loads((OLD / "torch_embedding.circuit-check.json").read_text())["definitions"][key]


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


@pytest.mark.parametrize("fmt", ["bf16", "f32"])
@pytest.mark.parametrize("routine", ROUTINES)
def test_reference_is_the_kernels_model(fmt, routine):
    from op_circuits.numerics import torch_kernels as TK

    t, g = _case(70, 9, 3, fmt, 1)
    model = TK.embedding_backward_feature if routine == "feature_kernel" else TK.embedding_backward_sort
    assert np.array_equal(R.gradient(t, g, 9, routine), model(t, g, range(9)))


@pytest.mark.parametrize("routine,M", [("feature_kernel", 70), ("partial_sums", 25)])
def test_f32_gates_are_the_reference(routine, M):
    t, g = _case(M, 5, 2, "f32", M)
    d = bind(E.TokenEmbeddingGradient, tokens=M, rows=5, width=2, format="f32", routine=routine)
    got = evaluate_batch(d, t[None], g[None], kernel="reference")
    assert np.array_equal(np.asarray(got, np.uint32).reshape(5, 2), R.gradient(t, g, 5, routine))


@pytest.mark.parametrize("routine,M", [("feature_kernel", 40), ("partial_sums", 23)])
def test_bf16_gates_are_the_reference(routine, M):
    t, g = _case(M, 4, 1, "bf16", M)
    d = bind(E.TokenEmbeddingGradient, tokens=M, rows=4, width=1, format="bf16", routine=routine)
    got = evaluate_words(d, t[None], g.reshape(1, -1))
    assert np.array_equal(np.asarray(got).reshape(4, 1), R.gradient(t, g, 4, routine))


@pytest.mark.parametrize("key,new", [
    ("EmbeddingBackwardKey_v1{V=9}", (E.TokenEmbeddingGradientKey, dict(rows=9))),
    ("EmbeddingBackwardSwap_v1{KB=10,H=3}", (E.TokenEmbeddingGradientSwap, dict(key_width=10, width=3))),
    ("EmbeddingBackwardMove_v1{NS=14,H=1,J=11}", (E.TokenEmbeddingGradientMove, dict(shift_width=14, width=1, bit=11))),
    ("EmbeddingBackwardSlot_v1{H=3}", (E.TokenEmbeddingGradientSlot, dict(width=3))),
    ("EmbeddingBackwardSegmentRun_v1{N=12,V=9,NP=4,FEATURE=0}",
     (E.TokenEmbeddingGradientFlags, dict(tokens=12, rows=9, position_width=4, routine="partial_sums"))),
    ("EmbeddingBackwardSegmentStep_v1{V=9,NP=6,FEATURE=1}",
     (E.TokenEmbeddingGradientFlagsElement, dict(rows=9, position_width=6, routine="feature_kernel"))),
    ("EmbeddingBackwardSortedStep_v1{FEATURE=0}", (E.TokenEmbeddingGradientSumElement, dict(routine="partial_sums"))),
    ("EmbeddingBackwardSortedStep_v1{FEATURE=1}", (E.TokenEmbeddingGradientSumElement, dict(routine="feature_kernel"))),
    ("EmbeddingBackwardRoute_v1{M=40,V=9,H=3}", (E.TokenEmbeddingGradientRoute, dict(tokens=40, rows=9, width=3))),
])
def test_lowering_is_the_replaced_definitions(key, new):
    got = L.lower(bind(new[0], **new[1]))
    assert (got.ands, got.type) == (_pin(key)["and"], _pin(key)["type"]), key


def test_forward_is_token_embedding_on_each_token():
    """`EmbeddingTorch_v1{M=3, V=64, H=4}`'s pin is `TokenEmbedding_v1` batched over the tokens, the table shared."""
    from operations.embedding import BF16, TOKEN, TokenEmbedding

    M, V, H = 3, 64, 4
    forward = CompositeDefinition(
        "TrainingForward", 1, (), lambda S: ((("token", Array(M, TOKEN)), ("table", Array(V, Array(H, BF16)))),
                                             Array(M, Array(H, BF16))),
        lambda B, S, t, w: B.batch(bind(TokenEmbedding, rows=V, width=H, start=None), t, w, axes=(0, None)), register=False)
    got, pin = L.lower(bind(forward)), _pin("EmbeddingTorch_v1{M=3,V=64,H=4}")
    assert (got.ands, got.type) == (pin["and"], pin["type"])


def test_launch():
    assert E.launch("aten.embedding", (1000, 64), 7, 1000, "bfloat16") == (
        "TokenEmbedding_v1", {"rows": 1000, "width": 64, "start": None})
    assert E.launch("aten.embedding_dense_backward", (4, 256, 576), 1024, 49152, "float32", capability=(12, 0)) == (
        "TokenEmbeddingGradient_v1", {"tokens": 1024, "rows": 49152, "width": 576, "format": "f32", "routine": "feature_kernel"})
    assert E.launch("aten.embedding_dense_backward", (4096, 576), 4096, 49152, "bfloat16", capability=(9, 0))[1]["routine"] == (
        "partial_sums")
    assert E.launch("aten.embedding_dense_backward", (8, 4), 8, 10, "float32") is None
    assert E.launch("aten.embedding_dense_backward", (8, 4), 8, 10, "float32", padding_idx=0, capability=(9, 0)) is None
    assert E.launch("aten.embedding_dense_backward", (8, 4), 8, 10, "float16", capability=(9, 0)) is None


@pytest.mark.parametrize("d,statics", [
    (E.TokenEmbeddingGradient, dict(tokens=0, rows=8, width=4, format="f32", routine="partial_sums")),
    (E.TokenEmbeddingGradient, dict(tokens=8, rows=8, width=4, format="f16", routine="partial_sums")),
    (E.TokenEmbeddingGradient, dict(tokens=8, rows=8, width=4, format="bf16", routine="atomic")),
    (E.TokenEmbeddingGradient, dict(tokens=1 << 16, rows=1 << 16, width=1, format="f32", routine="partial_sums")),
    (E.TokenEmbeddingGradientMove, dict(shift_width=4, width=1, bit=4)),
    (E.TokenEmbeddingGradientFlagsElementF32, dict(rows=1 << 16, position_width=20, routine="partial_sums")),
], ids=lambda a: getattr(a, "name", repr(a)))
def test_bind_refuses_statics_outside_the_range(d, statics):
    with pytest.raises(ValueError, match="refuses this binding"):
        bind(d, **statics)
