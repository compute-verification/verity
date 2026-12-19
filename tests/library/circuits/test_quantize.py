"""`Quantize_v1` and `Dequantize_v1`: the reference against the replaced Definitions, the gates against the reference, and lowerings
against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation import evaluate

from operations.quant import quantize as Q
from operations.quant import quantize_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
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


@pytest.mark.parametrize("old,S", [
    ("Fp8ActQuant_v2{K=256}", _q(256, 256, "e4m3", "absmax", "per_token")),
    ("Fp8GroupQuant_v2{K=64,G=32}", _q(64, 32, "e4m3", "absmax", "per_group")),
    ("Fp8GroupQuantUe8m0_v2{K=64,G=32}", _q(64, 32, "e4m3", "power_of_two", "per_group")),
    ("Int8RowQuant_v2{K=64}", _q(64, 64, "int8", "absmax", "int8_exact")),
])
def test_reference_is_the_replaced_definitions(old, S):
    x = _rows(6, S["width"])
    assert _same(R.quantize(x, **S), *_split(evaluate_words(L.parse(old), x), S))


@pytest.mark.parametrize("routine,old", [("static_div_full", "quant_rows"), ("static_cuda", "quant_cuda_rows")])
def test_static_reference_is_the_replaced_rows(routine, old):
    from op_circuits.registry import fp8_static as FS

    x = _rows(6, 64)
    assert np.array_equal(R.quantize(x, scale=SCALES, **_q(64, 64, "e4m3", "given", routine)), getattr(FS, old)(x, SCALES)[0])


def test_nvfp4_reference_is_the_replaced_definition():

    x, S = _rows(6, 32), _q(32, 16, "e2m1", "absmax", "nvfp4")
    old = L.parse("Nvfp4ActQuant_v1{K=32}")
    q, s = R.quantize(x, scale=SCALES, **S)
    assert np.array_equal(np.hstack([q, s]), np.array([evaluate(old, [int(v) for v in r], int(g)) for r, g in zip(x, SCALES)]))


def test_dequantize_reference_is_the_replaced_rows():
    from op_circuits.registry import fp8_static as FS

    q = np.random.default_rng(5).integers(0, 256, size=(6, 64), dtype=np.uint8)
    assert np.array_equal(R.dequantize(q, SCALES[:, None], width=64, group_size=64), FS.dequant_rows(q, SCALES)[0])


@pytest.mark.parametrize("S", [_q(32, 32, "e4m3", "power_of_two", "per_group"), _q(8, 8, "int8", "absmax", "int8_exact")], ids=["ue8m0", "int8"])
def test_gates_are_the_reference(S):
    x = _rows(8, S["width"])
    assert _same(R.quantize(x, **S), *_split(evaluate_words(bind(Q.Quantize, **S), x), S))


def test_ds_mla_tile_is_the_replaced_definition_and_its_gates():
    from op_circuits.registry import dsa_ds_mla as M

    S = _q(32, 32, "e4m3", "absmax", "ds_mla")
    x = (_rows(4, 32).astype(np.uint32) << 16) | np.random.default_rng(6).integers(0, 1 << 16, size=(4, 32), dtype=np.uint32)
    q, s = R.quantize(x, **S)
    assert np.array_equal(np.hstack([q, s]), np.array([evaluate(bind(M.DsMlaFp8Tile, T=32), [int(v) for v in r]) for r in x]))
    assert _same((q, s), *_split(evaluate_words(bind(Q.Quantize, **S), x), S))


def test_static_gates_are_the_reference():
    S, x = _q(8, 8, "e4m3", "given", "static_cuda"), _rows(6, 8)
    assert np.array_equal(np.asarray(evaluate_words(bind(Q.Quantize, **S), x, SCALES), np.uint8), R.quantize(x, scale=SCALES, **S))


def _pin(module: str, key: str) -> tuple[int, str]:
    p = json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]
    return p["and"], p["type"]


@pytest.mark.parametrize("key,S", [
    ("Int8RowQuant_v2{K=4}", _q(4, 4, "int8", "absmax", "int8_exact")),
    ("Int8StaticQuant_v2{K=4}", _q(4, 4, "int8", "given", "int8_exact")),
])
def test_lowering_is_the_replaced_definitions(key, S):
    got = L.lower(bind(Q.Quantize, **S))
    assert (got.ands, got.type) == _pin("boolean_int8", key)


def test_launch_rule():
    assert Q.launch_statics("_C.per_token_group_fp8_quant", 6144, {"group_size": 128, "scale_ue8m0": True}) == \
        _q(6144, 128, "e4m3", "power_of_two", "per_group")
    assert Q.launch_statics("fp8_blockscale_gemm", 6144)["routine"] == "flashinfer"
    assert Q.launch_statics("_C.per_token_group_fp8_quant_packed", 7168)["scale_format"] == "ue8m0"
