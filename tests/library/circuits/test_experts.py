"""`ExpertMatmul_v1`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean import gemm as BG

from operations.moe import experts as X
from operations.moe import experts_reference as R

RNG = np.random.default_rng(11)
P = 8


def _f32(shape, lo=-4.0, hi=4.0) -> np.ndarray:
    return RNG.uniform(lo, hi, size=shape).astype(np.float32).view(np.uint32)


def _bf16(shape) -> np.ndarray:
    return (_f32(shape) >> 16).astype(np.uint16)


def _e4m3(shape) -> np.ndarray:
    w = RNG.integers(0, 256, size=shape, dtype=np.uint8)
    return np.where((w & 0x7F) == 0x7F, np.uint8(0x38), w)


def _ids(E: int) -> np.ndarray:
    ids = RNG.integers(0, E, size=P).astype(np.uint32)
    ids[0] = E + 3
    return ids


def _statics(**s) -> dict:
    return dict(dict(experts=None, routed_weight=False, group_size=None, depth_tile=None, scale_order=None, quantization=None, routine="triton"), **s)


def _bind(S: dict, d=X.ExpertMatmul):
    dots = {"HopperBF16WgmmaDot16": BG.HopperBF16WgmmaDot16, "HopperE4m3MmaV2Dot32": BG.HopperE4m3MmaV2Dot32,
            "BlackwellE4m3QmmaDot32": BG.BlackwellE4m3QmmaDot32, "HopperE4m3QgmmaDot32": BG.HopperE4m3QgmmaDot32, None: None}
    return bind(d, **(S | {"step": dots[S["step"]]}))


def test_bf16_gates_are_the_reference():
    S = _statics(experts=3, depth=32, width=2, format="bf16", routed_weight=True, step="HopperBF16WgmmaDot16")
    ports = [_bf16((P, 32)), _ids(3), _f32((P,), 0, 1), _bf16((P, 3, 2, 32))]
    assert np.array_equal(evaluate_words(_bind(S), *ports), R.experts(S, *ports))


@pytest.mark.parametrize("dot,swap", [("HopperE4m3MmaV2Dot32", True), ("BlackwellE4m3QmmaDot32", False),
                                      ("HopperE4m3QgmmaDot32", True)])
def test_e4m3_gates_are_the_reference(dot, swap):
    S = _statics(experts=3, depth=64, width=3, format="e4m3", routed_weight=True, step=dot, group_size=32, depth_tile=32, scale_order=ORDER[swap])
    ports = [_e4m3((P, 64)), _f32((P, 2), 0, .1), _ids(3), _f32((P,), 0, 1), _e4m3((P, 3, 3, 64)), _f32((P, 3, 1, 2), 0, .1)]
    assert np.array_equal(evaluate_words(_bind(S), *ports), R.experts(S, *ports))


def test_trtllm_coordinate_is_the_reference():
    S = _statics(depth=128, width=1, format="e4m3", routine="trtllm", step=None, group_size=128)
    x, sx, w, sw = _e4m3((P, 128)), _f32((P, 1), 0, .1), _e4m3((P, 128)), _f32((P, 1), 0, .1)
    got = evaluate_words(_bind({k: S[k] for k in X.ELEMENT_STATICS}, X.ExpertMatmulElement), w, sw, x, sx)
    assert np.array_equal(got.reshape(P), R.experts(S, x, sx, w[:, None], sw[:, None])[:, 0])


def test_trtllm_quantization_is_the_reference():
    acc = _f32((P, 128), -50, 50)
    got = evaluate_words(bind(X.ExpertMatmulGroupE4m3), acc)
    want_q, want_s = R.quantize_groups(acc)
    assert np.array_equal(got[:, :128], want_q) and np.array_equal(got[:, 128], want_s[:, 0])


ORDER = {False: "activation_first", True: "weight_first"}

@pytest.mark.parametrize("major,tile,swap,dot", [
    (9, (8, 32, 128, 4), False, "HopperE4m3MmaV2Dot32"), (9, (8, 64, 128, 4), True, "HopperE4m3MmaV2Dot32"),
    (9, (16, 64, 128, 4), True, "HopperE4m3QgmmaDot32"), (9, (64, 128, 128, 4), False, "HopperE4m3QgmmaDot32"),
    (10, (64, 64, 128, 4), False, "BlackwellE4m3QmmaDot32"), (10, (16, 64, 128, 4), False, "HopperE4m3MmaV2Dot32"),
])
def test_launch_rule(major, tile, swap, dot):
    S = X.launch(routine="triton", capability=(major, 0), experts=256, depth=6144, width=512, block=128, tile=tile)
    assert (S["scale_order"], S["step"].name, S["depth_tile"]) == (ORDER[swap], dot, 128)
    bind(X.ExpertMatmul, **S).signature()


