"""`Matmul_v1`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean import gemm as BG

from operations.linear import matmul as G
from operations.linear import matmul_reference as R

H2, H3 = BG.HopperBF16WgmmaDot16, BG.HopperBF16WgmmaDot16V3
RNG = np.random.default_rng(11)


def _bf16(shape, lo=-6, hi=6) -> np.ndarray:
    f = RNG.standard_normal(shape, dtype=np.float32) * np.exp2(RNG.integers(lo, hi, shape)).astype(np.float32)
    w = (f.view(np.uint32) >> 16).astype(np.uint16)
    flat = w.reshape(-1)
    edges = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8001, 0x7F7F], np.uint16)
    picks = RNG.choice(flat.size, size=min(4, flat.size), replace=False)
    flat[picks] = RNG.choice(edges, size=picks.size)
    return w


@pytest.mark.parametrize("step,routine,output,depth,width,bias", [
    (H2, "tiled", "f32", 32, 3, False),
    (H3, "tiled", "bf16", 40, 2, False),
    (BG.AmpereBF16TcDot16, "tiled", "bf16", 16, 2, True),
    (G.HopperTf32WgmmaDot8, "tiled", "f32", 16, 2, False),
    (H2, ("split_k", 2, "bf16"), "bf16", 64, 2, False),
    (H3, ("split_k", 3, None, 8, 16), "bf16", 64, 2, False),
    (None, ("lanes", 16, 1, "fma"), "bf16", 48, 2, False),
    (None, ("lanes", 32, 2, "mul_add"), "f32", 101, 2, False),
    (H2, ("cluster_split_k", 2, 32, 2), "f32", 128, 2, False),
])
def test_gates_are_the_reference(step, routine, output, depth, width, bias):
    m = 6
    x, w, b = _bf16((m, depth)), _bf16((width, depth), -10, 2), _bf16((width,))
    if step is G.HopperTf32WgmmaDot8:
        x, w = RNG.standard_normal((m, depth), dtype=np.float32).view(np.uint32), RNG.standard_normal((width, depth), dtype=np.float32).view(np.uint32)
        w[1, 3] = 0x7F800001
    t = bind(G.Matmul, depth=depth, width=width, batch=None, step=step, routine=routine, output=output, bias=bias)
    ws = np.broadcast_to(w, (m, width, depth))
    got = evaluate_words(t, x, ws, np.broadcast_to(b, (m, width))) if bias else evaluate_words(t, x, ws)
    want = R.matmul(x, w, b if bias else None, depth=depth, width=width, step=step, routine=routine, output=output,
                    bias=bias)
    assert np.array_equal(got, want)


def test_launch_statics():
    assert G.launch_statics({"kernel": "gemv", "LANES": 32}, depth=64, width=4, step=H2)["routine"] == ("lanes", 32, 1, "fma")
    assert G.launch_statics({"kernel": "serialk", "SPLIT_K": 5}, depth=12288, width=8, step=H2)["routine"] == ("split_k", 5, None)
    with pytest.raises(ValueError, match="tail"):
        G.launch_statics({"kernel": "skinny", "BS": 64, "VEC": 8}, depth=600, width=2)
