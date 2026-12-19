"""`MatrixMultiply_v1`: its reference against the replaced numpy models, its gates against its reference, and its lowering
against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean import gemm as BG

from operations.linear import gemm as G
from operations.linear import gemm_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
H2, H3 = BG.HopperBF16WgmmaDot16, BG.HopperBF16WgmmaDot16V3
RNG = np.random.default_rng(11)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _bf16(shape, lo=-6, hi=6) -> np.ndarray:
    f = RNG.standard_normal(shape, dtype=np.float32) * np.exp2(RNG.integers(lo, hi, shape)).astype(np.float32)
    w = (f.view(np.uint32) >> 16).astype(np.uint16)
    flat = w.reshape(-1)
    edges = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8001, 0x7F7F], np.uint16)
    picks = RNG.choice(flat.size, size=min(4, flat.size), replace=False)
    flat[picks] = RNG.choice(edges, size=picks.size)
    return w


def _same(a, b) -> bool:
    """Equal words, every NaN one NaN: the replaced models keep numpy's payloads."""
    a, b = np.asarray(a).astype(np.uint32), np.asarray(b).astype(np.uint32)
    wide = a.max(initial=0) > 0xFFFF or b.max(initial=0) > 0xFFFF
    exp, man = (0x7F800000, 0x7FFFFF) if wide else (0x7F80, 0x7F)
    nan_a, nan_b = ((a & exp) == exp) & ((a & man) != 0), ((b & exp) == exp) & ((b & man) != 0)
    return bool(np.array_equal(nan_a, nan_b) and np.array_equal(np.where(nan_a, 0, a), np.where(nan_b, 0, b)))


def _old_models():
    from op_circuits.registry import bf16_gemm_check as C

    return C


@pytest.mark.parametrize("route,statics", [
    ({"kernel": "nosplit"}, dict(K=64, N=5, OUT="bf16")),
    ({"kernel": "splitk", "SPLIT_K": 4}, dict(K=256, N=5, OUT="bf16")),
    ({"kernel": "splitk", "SPLIT_K": 3, "partial": "bf16"}, dict(K=192, N=5, OUT="bf16")),
    ({"kernel": "serialk", "SPLIT_K": 3}, dict(K=192, N=5, OUT="bf16")),
    ({"kernel": "splitk", "SPLIT_K": 3, "partial": "bf16", "align": 8, "tile_k": 32}, dict(K=200, N=5, OUT="bf16")),
    ({"kernel": "serialk", "SPLIT_K": 3, "align": 8, "tile_k": 32}, dict(K=200, N=5, OUT="bf16")),
    ({"kernel": "gemv", "LANES": 16}, dict(K=64, N=5, OUT="bf16")),
])
def test_reference_is_the_replaced_cublas_models(route, statics):
    C = _old_models()
    x, w = _bf16((3, statics["K"])), _bf16((statics["N"], statics["K"]), -10, 2)
    want = C.cublas_route_rows(route, x, w)
    s = G.launch_statics(route, DOT=H2, **statics)
    assert _same(R.matrix_multiply(x, w, **s), want)


@pytest.mark.parametrize("kind,st", [("dotprod", dict(BS=64, VEC=2, FMA=1)), ("dotprod", dict(BS=32, VEC=8, FMA=0)),
                                     ("ll_splitk", dict(SPLIT_K=2, TILE_K=64, WARPS=2))])
def test_reference_is_the_replaced_router_models(kind, st):
    C = _old_models()
    x, w = _bf16((2, 256)), _bf16((3, 256), -10, 2)
    if kind == "dotprod":
        want = C.dotprod_rows(x, w, st["BS"], st["VEC"], st["FMA"])
    else:
        want = C.splitk_rows(x, w, st["SPLIT_K"], st["TILE_K"], st["WARPS"])
    s = G.launch_statics({"kernel": kind, **st}, K=256, N=3, DOT=H2, OUT="f32")
    assert _same(R.matrix_multiply(x, w, **s), want)


def test_reference_is_the_replaced_tf32_words():
    from op_circuits.registry.boolean_tf32_wgmma import HopperTf32WgmmaDot8V2 as TF32
    from op_circuits.registry.tf32_wgmma import tf32_dot_total

    x = RNG.standard_normal((1, 16), dtype=np.float32).view(np.uint32)
    w = RNG.standard_normal((2, 16), dtype=np.float32).view(np.uint32)
    w[1, 3] = 0x7F800001
    want = [tf32_dot_total(tf32_dot_total(0, [int(v) for v in x[0, :8]], [int(v) for v in w[n, :8]]),
                           [int(v) for v in x[0, 8:]], [int(v) for v in w[n, 8:]]) for n in range(2)]
    got = R.matrix_multiply(x, w, K=16, N=2, DOT=TF32, SCHEDULE="tile", OUT="f32")[0]
    assert [int(v) for v in got] == want


@pytest.mark.parametrize("DOT,SCHEDULE,OUT,K,N,BIAS", [
    (H2, "tile", "f32", 32, 3, False),
    (H3, "tile", "bf16", 40, 2, False),
    (BG.AmpereBF16TcDot16, "tile", "bf16", 16, 2, True),
    (H2, ("splitk", 2, "bf16"), "bf16", 64, 2, False),
    (H3, ("splitk", 3, "none", 8, 16), "bf16", 64, 2, False),
    (None, ("lanes", 16, 1, "fma"), "bf16", 48, 2, False),
    (None, ("lanes", 32, 2, "mul_add"), "f32", 101, 2, False),
    (H2, ("cluster", 2, 32, 2), "f32", 128, 2, False),
])
def test_gates_are_the_reference(DOT, SCHEDULE, OUT, K, N, BIAS):
    M = 6
    x, w, b = _bf16((M, K)), _bf16((N, K), -10, 2), _bf16((N,))
    t = bind(G.MatrixMultiply, K=K, N=N, B=None, DOT=DOT, SCHEDULE=SCHEDULE, OUT=OUT, BIAS=BIAS)
    ws = np.broadcast_to(w, (M, N, K))
    got = evaluate_words(t, x, ws, np.broadcast_to(b, (M, N))) if BIAS else evaluate_words(t, x, ws)
    assert np.array_equal(got, R.matrix_multiply(x, w, b if BIAS else None, K=K, N=N, DOT=DOT, SCHEDULE=SCHEDULE, OUT=OUT,
                                                  BIAS=BIAS))


@pytest.mark.parametrize("module,key,statics", [
    ("cublas_bf16", "GemmF32Out_v2{K=16,N=3,DOT=HopperBF16WgmmaDot16_v2}", dict(K=16, N=3, DOT=H2, SCHEDULE="tile", OUT="f32")),
    ("cublas_bf16", "GemmPad_v2{T=40,K=48,N=3,DOT=HopperBF16WgmmaDot16_v3}",
     dict(K=40, N=3, DOT=H3, SCHEDULE="tile", OUT="bf16")),
    ("ll_bf16", "LlBf16FmaStep_v1", None),
])
def test_lowering_is_the_replaced_definitions(module, key, statics):
    t = bind(G.MatrixMultiplyStep, STEP="fma") if statics is None else bind(G.MatrixMultiply, B=None, BIAS=False, **statics)
    got = L.lower(t)
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"])


def test_launch_statics():
    assert G.launch_statics({"kernel": "gemv", "LANES": 32}, K=64, N=4, DOT=H2)["SCHEDULE"] == ("lanes", 32, 1, "fma")
    assert G.launch_statics({"kernel": "serialk", "SPLIT_K": 5}, K=12288, N=8, DOT=H2)["SCHEDULE"] == ("splitk", 5, "none")
    with pytest.raises(ValueError, match="tail"):
        G.launch_statics({"kernel": "skinny", "BS": 64, "VEC": 8}, K=600, N=2)
