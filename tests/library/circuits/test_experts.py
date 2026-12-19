"""`ExpertMatmul_v1`: its reference against the Definitions it replaces' numerics, its gates against its reference, its lowering
against the replaced Boolean Definitions' pinned digests, and its launch rule against the adapter's."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean import gemm as BG

from operations.moe import experts as X
from operations.moe import experts_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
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


def test_reference_is_the_replaced_numerics():
    from op_circuits.numerics import derived_rows as DR
    from op_circuits.numerics import fp8_moe_rows as FR
    from op_circuits.numerics import trtllm_moe_twins as TT

    x, w = _bf16((P, 64)), _bf16((P, 1, 5, 64))
    S = _statics(experts=None, depth=64, width=5, format="bf16", step="HopperBF16WgmmaDot16")
    acc, _nf = DR.dot_bf16_hopper(x[:, None, :], w[:, 0])
    assert np.array_equal(R.experts(S, x, w[:, 0]), DR.f2fp_bf16(acc))

    xq, sx, wq, ws, g = _e4m3((1, 128)), _f32((1, 2), 0, .1), _e4m3((1, 40, 128)), _f32((1, 1, 2), 0, .1), _f32((1,), 0, 1)
    for dot, twin in (("HopperE4m3MmaV2Dot32", "mmav2"), ("BlackwellE4m3QmmaDot32", "blackwell"), ("HopperE4m3QgmmaDot32", "hopper")):
        S = _statics(depth=128, width=40, format="e4m3", routed_weight=True, step=dot, group_size=64, depth_tile=32, scale_order="weight_first")
        want, _nf = FR.moe_expert_fp8_block_row(xq[0], sx[0], wq[0], ws[0], G=64, KB=32, swap=True, g=int(g[0]), dot=twin)
        assert np.array_equal(R.experts(S, xq, sx, g, wq, ws)[0], want), dot

    xq, sx, wq, ws = _e4m3((2, 256)), _f32((2, 2), 0, .1), _e4m3((128, 256)), _f32((1, 2), 0, .1)
    S = _statics(depth=256, width=128, format="e4m3", routine="trtllm", step=None, group_size=128, quantization="e4m3")
    q, s = R.experts(S, xq, sx, np.broadcast_to(wq, (2, 128, 256)), np.broadcast_to(ws, (2, 1, 2)))
    want_q, want_s = TT.gemm1_quant_rows(TT.dsfp8_accs(xq, sx, wq, ws))
    assert np.array_equal(q, want_q) and np.array_equal(s, want_s)
    y = R.experts(dict(S, quantization=None), xq, sx, np.broadcast_to(wq, (2, 128, 256)), np.broadcast_to(ws, (2, 1, 2)))
    assert np.array_equal(y, TT.bf16_satfinite(TT.dsfp8_accs(xq, sx, wq, ws)))


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


ORDER = {False: "activation_first", True: "weight_first"}
E4M3 = dict(experts=None, width=1, format="e4m3")
PINS = [
    ("boolean_sigma", "MoeExpertGemm_v3{E=2,K=16,N=2,DOT=HopperBF16WgmmaDot16_v2}",
     _statics(experts=2, depth=16, width=2, format="bf16", step="HopperBF16WgmmaDot16")),
    ("boolean_sigma", "MoeExpertGemmW_v3{E=2,K=16,N=2,DOT=HopperBF16WgmmaDot16_v2}",
     _statics(experts=2, depth=16, width=2, format="bf16", routed_weight=True, step="HopperBF16WgmmaDot16")),
    ("boolean_fp8_moe", "MoeExpertFp8BlockCoordinate_v4{K=64,G=32,KB=32,SWAP=False,DOT=BlackwellE4m3QmmaDot32_v2}",
     _statics(depth=64, step="BlackwellE4m3QmmaDot32", group_size=32, depth_tile=32, scale_order="activation_first", **E4M3)),
    ("boolean_fp8_moe", "MoeExpertFp8BlockCoordinate_v4{K=64,G=32,KB=32,SWAP=False,DOT=HopperE4m3MmaV2Dot32_v2}",
     _statics(depth=64, step="HopperE4m3MmaV2Dot32", group_size=32, depth_tile=32, scale_order="activation_first", **E4M3)),
    ("boolean_fp8_moe", "MoeExpertFp8BlockCoordinateW_v4{K=128,G=128,KB=128,SWAP=True,DOT=HopperE4m3MmaV2Dot32_v2}",
     _statics(depth=128, routed_weight=True, step="HopperE4m3MmaV2Dot32", group_size=128, depth_tile=128, scale_order="weight_first", **E4M3)),
]


@pytest.mark.parametrize("module,key,statics", PINS, ids=[p[1].split("{")[0] for p in PINS])
def test_lowering_is_the_replaced_definitions(module, key, statics):
    got = L.lower(_bind(statics))
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


@pytest.mark.parametrize("G,swap,last", [(32, False, False), (64, True, True)])
def test_chunk_lowering_is_the_replaced_definitions(G, swap, last):
    key = (f"MoeExpertFp8CoordinateChunk_v2{{E=3,K=64,G={G},KB=32,SWAP={swap},DOT=HopperE4m3MmaV2Dot32_v2,FIRST=False,"
           f"LAST={last}}}")
    got = L.lower(bind(X.ExpertMatmulTile, experts=3, depth=64, group_size=G, depth_tile=32, scale_order=ORDER[swap], step=BG.HopperE4m3MmaV2Dot32, first=False,
                       last=last))
    assert (got.ands, got.type) == (_pin("boolean_fp8_moe", key)["and"], _pin("boolean_fp8_moe", key)["type"])


@pytest.mark.parametrize("major,tile,swap,dot", [
    (9, (8, 32, 128, 4), False, "HopperE4m3MmaV2Dot32"), (9, (8, 64, 128, 4), True, "HopperE4m3MmaV2Dot32"),
    (9, (16, 64, 128, 4), True, "HopperE4m3QgmmaDot32"), (9, (64, 128, 128, 4), False, "HopperE4m3QgmmaDot32"),
    (10, (64, 64, 128, 4), False, "BlackwellE4m3QmmaDot32"), (10, (16, 64, 128, 4), False, "HopperE4m3MmaV2Dot32"),
])
def test_launch_rule_is_the_adapters(major, tile, swap, dot):
    from op_circuits.registry import fp8_moe

    S = X.launch(routine="triton", capability=(major, 0), experts=256, depth=6144, width=512, block=128, tile=tile)
    assert (S["scale_order"], S["step"].name, S["depth_tile"]) == (ORDER[swap], dot, 128)
    assert fp8_moe.launch_dot(major, tile[0], tile[1], tile[3], swap).name == dot
    bind(X.ExpertMatmul, **S).signature()


@pytest.mark.slow
def test_ffn_gates_are_the_replaced_kernel():
    """`ExpertFfn_v1` (trtllm) on one token against the replaced `MoeFfnTrtllm_v1`'s kernel, which chains the trtllm twins; about
    14 s at the smallest statics the routine takes (depth and width 128)."""
    from op_circuits.registry import trtllm_moe_routed as OLDF

    from operations.moe import ffn as FF

    E, K, H, NI = 2, 1, 128, 128
    ports = [_f32((1, E), -2, 2), _f32((1, E), 0, .1), _e4m3((1, H)), _f32((1, 1), 0, .1), _e4m3((1, E, 2 * NI, H)),
             _f32((1, E, 2, 1), 0, .1), _e4m3((1, E, H, NI)), _f32((1, E, 1, 1), 0, .1)]
    got = evaluate_words(bind(FF.ExpertFfn, experts=E, k=K, scale=2.5, depth=H, width=NI, routine="trtllm"), *ports)
    want, _ = OLDF.routed_rows(*ports, E=E, TOPK=K, SCALE=2.5, H=H, I=NI)
    assert np.array_equal(np.asarray(got).reshape(1, H), want)
