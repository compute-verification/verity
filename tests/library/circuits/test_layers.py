"""`operations.training.layers`: its reference against the old numerics and a GPU's words, its gates against its reference,
its pins against the replaced Definitions' pins, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.numerics import torch_kernels as TK
from op_circuits.registry import torch_attention as TA
from op_circuits.registry import torch_train as TT
from operations.training import layers as T
from operations.training import layers_reference as REF
from tests.library.circuits import torch_step as NS

ROOT = Path(__file__).parents[3]
OLD = ROOT / "library/circuits/op_circuits/registry"
NEW = ROOT / "library/circuits/operations/training/layers.circuit-check.json"
NORMS = Path(__file__).parent / "fixtures" / "torch-training-norm" / "norms.npz"
EPS = 0x3727C5AC
U32 = np.uint32
EDGES = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x0001, 0x8001], np.uint16)


def _words(rng, *shape: int, raw: float = 0.02) -> np.ndarray:
    """bf16 words of normal values times 2^-6 .. 2^6, a fraction ``raw`` of them raw words or `EDGES`."""
    n = int(np.prod(shape))
    v = (rng.standard_normal(n) * np.exp2(rng.integers(-6, 7, n))).astype(np.float32)
    out = TK.bf16(v.view(U32)).astype(np.uint16)
    pick = rng.random(n)
    out = np.where(pick < raw / 2, rng.integers(0, 1 << 16, n).astype(np.uint16), out)
    out = np.where(pick > 1 - raw / 2, EDGES[rng.integers(0, len(EDGES), n)], out)
    return out.reshape(shape)


# --- the reference against the old numerics -----------------------------------------------------------------------------------

def test_rms_norm_reference_is_the_old_models():
    rng = np.random.default_rng(1)
    x, w = _words(rng, 16, 160), _words(rng, 160)
    y, normed, rstd = REF.rms_norm_forward(x, w, EPS, 32)
    old = NS.rms_forward(x, np.broadcast_to(w, x.shape), 32, EPS)
    assert all(np.array_equal(a, b) for a, b in zip((y, normed, rstd), old))
    g = _words(rng, 16, 160)
    assert np.array_equal(REF.rms_norm_backward(g, x, w, rstd, 32), NS.rms_backward(g, x, np.broadcast_to(w, x.shape), rstd, 32))
    for rows, width in ((64, 576), (1024, 576), (4096, 576)):
        g, h = _words(rng, 8, rows), _words(rng, 8, rows)
        blocks = T.column_blocks(rows, width, TT.SM120_SMS, TT.SM120_THREADS)
        assert blocks == TT.column_ctas(rows, width)
        assert np.array_equal(REF.rms_norm_weight_gradient(g, h, blocks), NS.weight_grad(g, h, rows, width))


def test_rms_norm_reference_is_the_gpu():
    """Four tokens of each of five norms of a training step on an sm_120 GPU (the old test's fixture)."""
    d = np.load(NORMS)
    for n in range(5):
        x, w = d[f"n{n}_x"], d[f"n{n}_w"]
        y, normed, rstd = REF.rms_norm_forward(x, w, EPS, T.reduce_lanes(576, 256))
        assert np.array_equal(y, d[f"n{n}_y"]) and np.array_equal(normed, d[f"n{n}_hb"]) and np.array_equal(rstd, d[f"n{n}_r"])


def test_silu_reference_is_the_old_model():
    """SiLU's forward, `launch`'s GatedActivation_v1, is the old model on every bf16 word; then its gradient on random ones."""
    from operations.activation import gated_reference

    x = np.arange(1 << 16, dtype=np.uint16)
    assert np.array_equal(gated_reference.gated_activation("silu", "cuda_expf", x), NS.silu(x))
    rng = np.random.default_rng(2)
    g, x = _words(rng, 4096), np.arange(1 << 16, dtype=np.uint16)[rng.permutation(1 << 16)[:4096]]
    for math in T.MATHS:
        assert np.array_equal(REF.silu_backward(g, x, math), NS.silu_backward(g, x, math == "fma"))


def test_rotary_embedding_reference_is_the_old_gates():
    rng = np.random.default_rng(3)
    x, cs = _words(rng, 64, 8), _words(rng, 64, 8)
    assert np.array_equal(REF.rotary_embedding_forward(x, cs), evaluate_words(bind(TA.RopeHf, D=8), x, cs))
    assert np.array_equal(REF.rotary_embedding_backward(x, cs), evaluate_words(bind(TA.RopeHfBackward, D=8), x, cs))


# --- the gates against the reference -----------------------------------------------------------------------------------------

def test_layer_norm_gates_are_the_reference():
    rng = np.random.default_rng(4)
    x, w, b = _words(rng, 32, 4), _words(rng, 32, 4), _words(rng, 32, 4)
    x[:8] = _words(rng, 8, 4, raw=0)
    eps = np.full(32, EPS, U32)
    got = evaluate_words(bind(T.LayerNorm, width=4), x, w, b, eps)
    assert np.array_equal(got, np.stack([REF.layer_norm(x[i:i + 1], w[i], b[i], EPS)[0] for i in range(32)]))


def test_rms_norm_output_gates_are_the_reference():
    rng = np.random.default_rng(5)
    x, w, r = _words(rng, 16, 8), _words(rng, 16, 8), rng.integers(0, 1 << 32, 16, dtype=np.uint64).astype(U32)
    o = evaluate_words(bind(T.RmsNormForwardOutput, width=8), x, w, r)
    y, normed = o[:, :8], o[:, 8:]
    assert np.array_equal(normed, TK.bf16(TK.mul(TK.f32(x), r[:, None])))
    assert np.array_equal(y, TK.bf16_mul(w, normed))


def test_rms_norm_weight_gradient_gates_are_the_reference():
    rng = np.random.default_rng(9)
    g, h = _words(rng, 8, 64), _words(rng, 8, 64)
    got = evaluate_words(bind(T.RmsNormWeightGradient, rows=64, blocks=1), g, h)
    assert np.array_equal(got, REF.rms_norm_weight_gradient(g, h, 1))


@pytest.mark.slow
def test_rms_norm_gates_are_the_reference():
    """The forward's and the backward's gates at the smallest vectorized row; tracing them takes about a minute each."""
    rng = np.random.default_rng(6)
    x, w, g = _words(rng, 8, 128), _words(rng, 8, 128), _words(rng, 8, 128)
    o = evaluate_words(bind(T.RmsNormForward, width=128, lanes=32), x, w, np.full(8, EPS, U32))
    y, normed, rstd = o[:, :128], o[:, 128:256], o[:, 256].astype(U32)
    want = REF.rms_norm_forward(x[:1], w[0], EPS, 32)
    assert np.array_equal(y[:1], want[0]) and np.array_equal(normed[:1], want[1]) and np.array_equal(rstd[:1], want[2])
    got = evaluate_words(bind(T.RmsNormBackward, width=128, lanes=32), g, x, w, rstd)
    assert np.array_equal(got[:1], REF.rms_norm_backward(g[:1], x[:1], w[0], rstd[:1], 32))


def test_rotary_embedding_gates_are_the_reference():
    rng = np.random.default_rng(7)
    x, cs = _words(rng, 64, 8), _words(rng, 64, 8)
    assert np.array_equal(evaluate_words(bind(T.RotaryEmbeddingForward, width=8), x, cs), REF.rotary_embedding_forward(x, cs))
    assert np.array_equal(evaluate_words(bind(T.RotaryEmbeddingBackward, width=8), x, cs), REF.rotary_embedding_backward(x, cs))


@pytest.mark.parametrize("math", T.MATHS)
def test_silu_backward_gates_are_the_reference(math):
    rng = np.random.default_rng(8)
    g, x = _words(rng, 256, 2), _words(rng, 256, 2)
    assert np.array_equal(evaluate_words(bind(T.SiluBackward, width=2, math=math), g, x), REF.silu_backward(g, x, math))


# --- the pins ------------------------------------------------------------------------------------------------------------------

#: each replaced Definition's pinned binding and the binding that lowers to the same circuit
SAME = [
    ("torch_attention", "RopeHf_v1{D=8}", "RotaryEmbeddingForward_v1{width=8}"),
    ("torch_attention", "RopeHf_v1{D=16}", "RotaryEmbeddingForward_v1{width=16}"),
    ("torch_attention", "RopeHfBackward_v1{D=8}", "RotaryEmbeddingBackward_v1{width=8}"),
    ("torch_attention", "RopeHfBackward_v1{D=16}", "RotaryEmbeddingBackward_v1{width=16}"),
    ("torch_train", "SiluTorchIn_v1{N=8}", "SiluBackwardReduction_v1{width=8}"),
    ("torch_train", "SiluTorchBackward_v1{N=2,EX2=MufuEx2Ftz_v2,CONTRACT=0}", "SiluBackward_v1{width=2,math='mul_add'}"),
    ("torch_train", "SiluTorchBackward_v1{N=2,EX2=MufuEx2Ftz_v2,CONTRACT=1}", "SiluBackward_v1{width=2,math='fma'}"),
    ("torch_train", "SiluTorchBackwardOut_v1{N=2,CONTRACT=0}", "SiluBackwardOutput_v1{width=2,math='mul_add'}"),
    ("torch_train", "SiluTorchBackwardOut_v1{N=2,CONTRACT=1}", "SiluBackwardOutput_v1{width=2,math='fma'}"),
]


@pytest.mark.parametrize("module,old,new", SAME)
def test_pins_are_the_replaced_definitions(module, old, new):
    pins = json.loads(NEW.read_text())["definitions"]
    assert pins[new] == json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][old]


# --- the launch rule -------------------------------------------------------------------------------------------------------------

def test_launch():
    from operations.activation import gated
    from operations.linear import matmul as MM

    bf = ("bf16",) * 3
    assert T.launch("aten.native_layer_norm", [(8, 768), (768,), (768,)], bf) == (T.LayerNorm, {"width": 768})
    assert T.launch("rms_norm", [(256, 576), (576,)], bf[:2]) == (T.RmsNormForward, {"width": 576, "lanes": 32})
    f, s = T.launch("rms_norm_weight_backward", [(4096, 576), (4096, 576)], bf[:2], multiprocessors=188, threads=1536)
    assert (f, s) == (T.RmsNormWeightGradient, {"rows": 4096, "blocks": 64})
    assert T.launch("aten.silu", [(4, 1536)], bf[:1])[0] is gated.GatedActivation
    assert T.launch("aten.silu_backward", [(4, 1536), (4, 1536)], bf[:2]) == (T.SiluBackward, {"width": 1536, "math": "fma"})
    f, s = T.launch("aten.mm", [(256, 1536), (1536, 576)], bf[:2], layouts=("row", "row"), cc=(12, 0))
    assert f is MM.Matmul and s["depth"] == 1536 and s["width"] == 576 and s["routine"] == ("split_k", 8, "bf16")
    f, s = T.launch("aten.mm", [(576, 256), (256, 576)], bf[:2], layouts=("col", "row"), cc=(12, 0))
    assert s["routine"] == "tiled" and (s["depth"], s["width"]) == (256, 576)
    for bad in (lambda: T.launch("aten.native_layer_norm", [(8, 6), (6,), (6,)], bf),
                lambda: T.launch("rms_norm", [(256, 64), (64,)], bf[:2]),
                lambda: T.launch("aten.mm", [(256, 576), (576, 576)], bf[:2], layouts=("col", "col"), cc=(12, 0)),
                lambda: T.launch("aten.silu", [(4, 8)], ("f32",))):
        with pytest.raises(ValueError):
            bad()
