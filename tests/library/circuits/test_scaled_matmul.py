"""`ScaledGemm_v1`: its reference against the Definitions it replaces, its gates against its reference, its lowering against the
replaced Boolean Definitions' pinned digests, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate
from verity.circuits.ops.boolean import gemm as BG

from operations.linear import scaled_matmul as S
from operations.linear import scaled_matmul_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
HOPPER, BLACKWELL = BG.HopperE4m3QgmmaDot32, BG.BlackwellE4m3QmmaDot32
NONE = dict(scale_order=None, bias=False)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _f32(shape, lo=-6, hi=3) -> np.ndarray:
    return (np.float32(2.0) ** RNG.integers(lo, hi, size=shape) * RNG.uniform(1, 2, size=shape).astype(np.float32)).astype(np.float32).view(np.uint32)


def _e4m3(shape) -> np.ndarray:
    b = RNG.integers(0, 256, size=shape, dtype=np.uint8)
    return np.where((b & 0x7F) == 0x7F, b ^ 1, b).astype(np.uint8)


def _operands(st: dict):
    """x, x_scale, weight, weight_scale and the bias or out_scale of one row at the statics ``st``."""
    K, N, G, f, sc = st["depth"], st["width"], st["group_size"], st["format"], st["scales"]
    if f == "nvfp4":
        x, w = RNG.integers(0, 16, K, dtype=np.uint8), RNG.integers(0, 16, (N, K), dtype=np.uint8)
        sx, sw = RNG.integers(0x30, 0x40, K // G, dtype=np.uint8), RNG.integers(0x30, 0x40, (N, K // G), dtype=np.uint8)
        return x, sx, w, sw, _f32(())
    if f == "int8":
        return RNG.integers(0, 256, K, dtype=np.uint8), _f32(()), RNG.integers(0, 256, (N, K), dtype=np.uint8), _f32(N), None
    x, w = _e4m3(K), _e4m3((N, K))
    if sc == "tensor":
        return x, _f32(()), w, _f32(()), (_f32(N) >> 16).astype(np.uint16) if st["bias"] else None
    if f == "mxf8":
        nk = K // G
        sx = RNG.integers(120, 135, nk, dtype=np.uint8)
        sw = RNG.integers(120, 135, (N, 4 * -(-nk // 4)) if sc == "rows" else (S.weight_blocks(N, G), nk), dtype=np.uint8)
        return x, sx, w, sw, None
    return x, _f32(K // G), w, _f32((S.weight_blocks(N, G), K // G)), None


def _ints(a):
    return [int(v) for v in np.asarray(a).ravel()] if np.ndim(a) else int(a)


CASES = {
    "tensor_activation_first": dict(depth=64, width=3, format="e4m3", group_size=None, scales="tensor", scale_order="activation_first", step=HOPPER, bias=False),
    "tensor_bias": dict(depth=64, width=3, format="e4m3", group_size=None, scales="tensor", scale_order="weight_first", step=BLACKWELL, bias=True),
    "block": dict(depth=64, width=3, format="e4m3", group_size=32, scales="block", step=HOPPER, **NONE),
    "mxf8_rows": dict(depth=256, width=2, format="mxf8", group_size=128, scales="rows", step=BG.E4m3Mxf8Dot32, **NONE),
    "nvfp4": dict(depth=64, width=2, format="nvfp4", group_size=16, scales="rows", step=BG.BlackwellNvf4OmmaDot64, **NONE),
    "int8": dict(depth=32, width=2, format="int8", group_size=None, scales="channel", step=BG.BlackwellS8ImmaDot32, **NONE),
}


def _old(case: str, st: dict):
    """The replaced word Definition at ``st``, and its arguments from ours."""
    from verity.circuits.ops import gemm as GEMM
    from verity.circuits.ops import prims as P

    from op_circuits.registry import deepgemm, fp8, nvfp4

    K, N = st["depth"], st["width"]
    return {
        "tensor_activation_first": lambda: bind(fp8.ScaledMmFp8, K=K, N=N, BIAS=False),
        "tensor_bias": lambda: bind(fp8.ScaledMmFp8NoSwap, K=K, N=N, BIAS=True, DOT=P.BlackwellE4m3QmmaDot32),
        "block": lambda: bind(fp8.ScaledMmFp8BlockSharedScale, K=K, N=N, G=st["group_size"]),
        "mxf8_rows": lambda: bind(deepgemm.ScaledMmMxf8Rows, K=K, N=N),
        "nvfp4": lambda: bind(nvfp4.ScaledMmNvfp4, K=K, N=N, DOT=P.BlackwellNvf4OmmaDot64),
        "int8": lambda: bind(GEMM.ScaledMmS8, K=K, N=N, DOT=P.BlackwellS8ImmaDot32),
    }[case]()


@pytest.mark.parametrize("case", sorted(CASES))
def test_reference_is_the_replaced_word_definitions(case):
    st = dict(CASES[case])
    x, sx, w, sw, extra = _operands(st)
    got = R.scaled_matmul(st, x, sx, w, sw, extra)
    args = [_ints(x), _ints(sx), _ints(w), _ints(sw)] + ([] if extra is None else [_ints(extra)])
    want = np.array(evaluate(_old(case, st), *args), dtype=np.uint16)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("case", sorted(CASES))
def test_gates_are_the_reference(case):
    st = CASES[case]
    rows = [_operands(st) for _ in range(4)]
    t = bind(S.ScaledMatmul, groups=None, **st)
    ports = [np.stack([np.asarray(r[i]) for r in rows]) for i in range(5 if rows[0][4] is not None else 4)]
    got = evaluate_words(t, *ports)
    for j, r in enumerate(rows):
        assert np.array_equal(np.asarray(got[j], dtype=np.uint16), R.scaled_matmul(st, *r)), j


@pytest.mark.parametrize("old,module,new", [
    ("DotE4m3_v3{K=32}", "boolean_fp8", bind(S.ScaledMatmulAccumulator, depth=32, step=HOPPER)),
    ("ScaledMmFp8_v2{K=32,N=2,BIAS=False}", "boolean_fp8",
     bind(S.ScaledMatmul, depth=32, width=2, format="e4m3", group_size=None, scales="tensor", scale_order="activation_first", step=HOPPER, bias=False, groups=None)),
    ("ScaledMmFp8BlockCoordinateGivenScale_v2{K=64,G=32}", "boolean_fp8",
     bind(S.ScaledMatmulElement, depth=64, format="e4m3", group_size=32, scales="block", step=HOPPER, **NONE)),
    ("ScaledMmFp8BlockSharedScale_v2{K=64,N=2,G=32}", "boolean_fp8",
     bind(S.ScaledMatmul, depth=64, width=2, format="e4m3", group_size=32, scales="block", step=HOPPER, groups=None, **NONE)),
])
def test_lowering_is_the_replaced_definitions(old, module, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin(module, old)["and"], _pin(module, old)["type"]), old


def test_launch_rule():
    assert S.launch("dynamic_flashinfer_deepgemm_blockscale_gemm", (9, 0), 6144, 4, tokens=31)["quantization"] == "flashinfer"
    assert S.launch("dynamic_flashinfer_deepgemm_blockscale_gemm", (9, 0), 6144, 4, tokens=32)["quantization"] == "ue8m0"
    assert S.launch("cutlass_scaled_mm", (9, 0), 1536, 2048)["scale_order"] == "activation_first"
    assert S.launch("cutlass_scaled_mm", (12, 0), 4096, 1280, bias=True)["step"] is BLACKWELL
    for op in ("cutlass_scaled_mm_blockwise", "fp8_gemm_nt", "cutlass_scaled_fp4_mm", "int8_scaled_mm"):
        st = S.launch(op, (10, 0) if op == "fp8_gemm_nt" else (12, 0), 256, 4)
        bind(S.ScaledMatmul, groups=None, **st).signature()
