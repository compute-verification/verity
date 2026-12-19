"""`Quantize_v1` and `Dequantize_v1`: the gates against the reference, and the launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.quant import quantize as Q
from operations.quant import quantize_reference as R

EDGES = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0x0001, 0x8001, 0x4380, 0x43E0], np.uint16)
SCALES = np.array([0x3F800000, 0x3B800000, 0x40400000, 0x00000001, 0x7F7FFFFF, 0x3E000000], np.uint32)


def _rows(m: int, k: int, seed: int = 3) -> np.ndarray:
    """Random bf16 rows: the specials, one of normal magnitudes, one of zeros, the rest any words."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 1 << 16, size=(m, k), dtype=np.uint16)
    x[0, :min(k, len(EDGES))] = EDGES[:k]
    x[1] = (rng.normal(0, 4, size=k).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    x[2] = 0
    return x


def _q(width, group_size, fmt, scaling, routine, scale_format="f32"):
    return dict(width=width, group_size=group_size, format=fmt, scaling=scaling, routine=routine, scale_format=scale_format)


def _split(words, S: dict) -> tuple[np.ndarray, np.ndarray]:
    words = np.asarray(words)
    return words[:, :S["width"]].astype(np.uint8), words[:, S["width"]:]


def _same(got, q, s) -> bool:
    return np.array_equal(got[0], q) and np.array_equal(got[1], s.astype(got[1].dtype))


@pytest.mark.parametrize("S", [_q(32, 32, "e4m3", "power_of_two", "per_group"), _q(8, 8, "int8", "absmax", "int8_exact"),
                               _q(64, 32, "e4m3", "absmax", "per_group"), pytest.param(_q(256, 256, "e4m3", "absmax", "per_token"), marks=pytest.mark.slow)],
                         ids=["ue8m0", "int8", "per_group", "per_token"])
def test_gates_are_the_reference(S):
    x = _rows(8, S["width"])
    assert _same(R.quantize(x, **S), *_split(evaluate_words(bind(Q.Quantize, **S), x), S))


def test_ds_mla_gates_are_the_reference():
    S = _q(32, 32, "e4m3", "absmax", "ds_mla")
    x = (_rows(4, 32).astype(np.uint32) << 16) | np.random.default_rng(6).integers(0, 1 << 16, size=(4, 32), dtype=np.uint32)
    assert _same(R.quantize(x, **S), *_split(evaluate_words(bind(Q.Quantize, **S), x), S))


def test_nvfp4_gates_are_the_reference():
    S, x = _q(32, 16, "e2m1", "absmax", "nvfp4"), _rows(6, 32)
    assert _same(R.quantize(x, scale=SCALES, **S), *_split(evaluate_words(bind(Q.Quantize, **S), x, SCALES), S))


def test_dequantize_gates_are_the_reference():
    q = np.random.default_rng(5).integers(0, 256, size=(6, 8), dtype=np.uint8)
    got = evaluate_words(bind(Q.Dequantize, width=8, group_size=8, format="e4m3"), q, SCALES[:, None])
    assert np.array_equal(got, R.dequantize(q, SCALES[:, None], width=8, group_size=8))


@pytest.mark.parametrize("routine", ["static_cuda", "static_div_full"])
def test_static_gates_are_the_reference(routine):
    S, x = _q(8, 8, "e4m3", "given", routine), _rows(6, 8)
    assert np.array_equal(np.asarray(evaluate_words(bind(Q.Quantize, **S), x, SCALES), np.uint8), R.quantize(x, scale=SCALES, **S))


def test_launch_rule():
    assert Q.launch_statics("_C.per_token_group_fp8_quant", 6144, {"group_size": 128, "scale_ue8m0": True}) == \
        _q(6144, 128, "e4m3", "power_of_two", "per_group")
    assert Q.launch_statics("fp8_blockscale_gemm", 6144)["routine"] == "flashinfer"
    assert Q.launch_statics("_C.per_token_group_fp8_quant_packed", 7168)["scale_format"] == "ue8m0"
