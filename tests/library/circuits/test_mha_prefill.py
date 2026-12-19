"""`MultiHeadAttentionPrefill_v1`: its gates against its reference in each rope layout and with context, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean.gemm import HopperBF16WgmmaDot16

from operations.attention import mha_prefill as M
from operations.attention import mha_prefill_reference as R

RNG = np.random.default_rng(5)
SCALE = 0.0625
DN, DR, DV = 16, 16, 16
SMALL = {"heads": 2, "nope_width": DN, "rope_width": DR, "value_width": DV, "tile": 128, "step": HopperBF16WgmmaDot16,
         "scale": SCALE}


def _bf16(*shape: int) -> np.ndarray:
    return (RNG.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _bits(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint64) << np.arange(mask.shape[1], dtype=np.uint64)).sum(1)[:, None]


def _keys(n: int, keys: int, heads: int, layout: str):
    """(the ports, the joined words) of ``keys`` keys: joined, or a no-rope part per head and one rope part every head shares."""
    if layout == "joined":
        k = _bf16(n, keys, heads, DN + DR)
        return (k.reshape(n, -1),), k
    nope, rope = _bf16(n, keys, heads, DN), _bf16(n, keys, DR)
    joined = np.concatenate([nope, np.broadcast_to(rope[:, :, None, :], (n, keys, heads, DR))], axis=3)
    return (nope.reshape(n, -1), rope.reshape(n, -1)), joined


def _query(n: int, heads: int, layout: str):
    q = _bf16(n, heads, DN + DR)
    return ((q.reshape(n, -1),) if layout == "joined" else
            (q[:, :, :DN].copy().reshape(n, -1), q[:, :, DN:].copy().reshape(n, -1))), q


@pytest.mark.parametrize("routine", M.ROUTINES)
@pytest.mark.parametrize("context,layout", [(None, "joined"), (None, "separate"), (0, "joined"), (2, "joined"), (2, "separate")])
def test_gates_are_the_reference(routine, context, layout):
    n, T, H = 3, 2, SMALL["heads"]
    C = context or 0
    qp, q = _query(n, H, layout)
    cp, kc = _keys(n, C, H, layout)
    kp, k = _keys(n, T, H, layout)
    vc, v = _bf16(n, C, H, DV), _bf16(n, T, H, DV)
    mask = RNG.integers(0, 2, size=(n, C + T)).astype(np.uint8)
    mask[:, C] = 1
    t = bind(M.MultiHeadAttentionPrefill, routine=routine, context=context, keys=T, lse=context is None, rope_layout=layout,
             **SMALL)
    ctx = (*cp, vc.reshape(n, -1)) if C else ()
    bits = (_bits(mask),) if routine == "flash_attention_4" else ()
    got = evaluate_words(t, *qp, *ctx, *kp, v.reshape(n, -1), *bits)
    for i in range(n):
        m = mask[i] if routine == "flash_attention_4" else None
        if context is None:
            out, lse = R.mha_prefill(routine, q[i], k[i], v[i], SCALE, m)
            want = np.concatenate([out.ravel(), lse])
        else:
            want = R.mha_prefill(routine, q[i], k[i], v[i], SCALE, m, kc[i] if C else None, vc[i] if C else None,
                                 context=True).ravel()
        assert np.array_equal(got[i].ravel(), want)


def test_launch():
    s = M.launch(False, True, 0, 4, 8, 192, 64, 256, 128, HopperBF16WgmmaDot16, SCALE)
    assert (s["routine"], s["context"], s["keys"], s["lse"], s["rope_layout"]) == ("trtllm", None, 5, False, "separate")
    assert M.launch(True, False, 2048, 0, 8, 192, 64, 256, 128, HopperBF16WgmmaDot16, SCALE)["context"] == 2048
