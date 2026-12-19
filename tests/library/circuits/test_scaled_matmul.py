"""`ScaledMatmul_v1`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean import gemm as BG

from operations.linear import scaled_matmul as S
from operations.linear import scaled_matmul_reference as R

RNG = np.random.default_rng(11)
HOPPER, BLACKWELL = BG.HopperE4m3QgmmaDot32, BG.BlackwellE4m3QmmaDot32
NONE = dict(scale_order=None, bias=False)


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


CASES = {
    "tensor_activation_first": dict(depth=64, width=3, format="e4m3", group_size=None, scales="tensor", scale_order="activation_first", step=HOPPER, bias=False),
    "tensor_bias": dict(depth=64, width=3, format="e4m3", group_size=None, scales="tensor", scale_order="weight_first", step=BLACKWELL, bias=True),
    "block": dict(depth=64, width=3, format="e4m3", group_size=32, scales="block", step=HOPPER, **NONE),
    "mxf8_rows": dict(depth=256, width=2, format="mxf8", group_size=128, scales="rows", step=BG.E4m3Mxf8Dot32, **NONE),
    "nvfp4": dict(depth=64, width=2, format="nvfp4", group_size=16, scales="rows", step=BG.BlackwellNvf4OmmaDot64, **NONE),
    "int8": dict(depth=32, width=2, format="int8", group_size=None, scales="channel", step=BG.BlackwellS8ImmaDot32, **NONE),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_gates_are_the_reference(case):
    st = CASES[case]
    rows = [_operands(st) for _ in range(4)]
    t = bind(S.ScaledMatmul, groups=None, **st)
    ports = [np.stack([np.asarray(r[i]) for r in rows]) for i in range(5 if rows[0][4] is not None else 4)]
    got = evaluate_words(t, *ports)
    for j, r in enumerate(rows):
        assert np.array_equal(np.asarray(got[j], dtype=np.uint16), R.scaled_matmul(st, *r)), j


def test_launch_rule():
    assert S.launch("dynamic_flashinfer_deepgemm_blockscale_gemm", (9, 0), 6144, 4, tokens=31)["quantization"] == "flashinfer"
    assert S.launch("dynamic_flashinfer_deepgemm_blockscale_gemm", (9, 0), 6144, 4, tokens=32)["quantization"] == "ue8m0"
    assert S.launch("cutlass_scaled_mm", (9, 0), 1536, 2048)["scale_order"] == "activation_first"
    assert S.launch("cutlass_scaled_mm", (12, 0), 4096, 1280, bias=True)["step"] is BLACKWELL
    for op in ("cutlass_scaled_mm_blockwise", "fp8_gemm_nt", "cutlass_scaled_fp4_mm", "int8_scaled_mm"):
        st = S.launch(op, (10, 0) if op == "fp8_gemm_nt" else (12, 0), 256, 4)
        bind(S.ScaledMatmul, groups=None, **st).signature()
