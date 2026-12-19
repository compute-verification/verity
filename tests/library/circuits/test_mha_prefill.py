"""`MultiHeadAttentionPrefill_v1`: its reference against the word Definitions it replaces, its gates against its reference in
each rope layout, and its units' lowering against the replaced Definitions' on bits (`lowering_compare.sigma`)."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.ops.boolean.gemm import HopperBF16WgmmaDot16

from operations.attention import mha_prefill as M
from operations.attention import mha_prefill_reference as R
from tests.library.circuits import lowering_compare as L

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
def test_reference_is_the_replaced_word_definitions(routine):
    from op_circuits.registry import hopper
    from op_circuits.registry import masked_mha_fa4 as F
    from op_circuits.registry import ragged_mha_trtllm as X
    from verity.circuits.evaluation.reference import evaluate

    T = 3
    _, q = _query(2, 1, "joined")
    _, k = _keys(2, T, 1, "joined")
    v = _bf16(2, T, 1, DV)
    mask = RNG.integers(0, 2, size=(2, T)).astype(np.uint8)
    mask[:, 0] = 1
    old = bind(F.MaskedMhaHeadFa4 if routine == "flash_attention_4" else X.RaggedMhaHeadTrtllm, T=T, DN=DN, DR=DR, DV=DV, BN=128,
               DOT=hopper.HopperBF16WgmmaDot16, SCALE=SCALE, LSE=True)
    for i in range(2):
        out, lse = R.mha_prefill(routine, q[i], k[i], v[i], SCALE, mask[i] if routine == "flash_attention_4" else None)
        bits = ([int(b) for b in mask[i]],) if routine == "flash_attention_4" else ()
        want = evaluate(old, [int(x) for x in q[i, 0]], [int(x) for x in k[i, :, 0].ravel()], [int(x) for x in v[i, :, 0].ravel()],
                        *bits)
        assert list(want) == [int(x) for x in out[0]] + [int(lse[0])]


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


@pytest.mark.parametrize("old,new", [
    ("RaggedMhaSoftmaxTrtllm_v1{NVIS=5,FIRST=True,BN=16,SCALE=0.0625}",
     "MultiHeadAttentionPrefillTile_v1{routine='trtllm',visible=5,first=True,tile=16,scale=0.0625}"),
    ("MaskedMhaEndFa4_v1{DV=16,SCALE=0.0625,LSE=False}",
     "MultiHeadAttentionPrefillRow_v1{routine='flash_attention_4',value_width=16,scale=0.0625,lse=False}"),
    ("RaggedMhaPartsTrtllm_v1{T=1,NH=1,DN=16,DR=16,DV=16,BN=128,DOT=HopperBF16WgmmaDot16_v1,SCALE=0.0625,LSE=False}",
     "MultiHeadAttentionPrefill_v1{routine='trtllm',context=None,keys=1,heads=1,lse=False,rope_layout='separate',"
     "nope_width=16,rope_width=16,value_width=16,tile=128,step=HopperBF16WgmmaDot16_v2,scale=0.0625}"),
])
def test_lowering_is_the_replaced_definitions(old, new):
    a, b = L.compare(f"sigma({old})", new)
    assert (a.ands, a.type) == (b.ands, b.type)


def test_launch():
    s = M.launch(False, True, 0, 4, 8, 192, 64, 256, 128, HopperBF16WgmmaDot16, SCALE)
    assert (s["routine"], s["context"], s["keys"], s["lse"], s["rope_layout"]) == ("trtllm", None, 5, False, "separate")
    assert M.launch(True, False, 2048, 0, 8, 192, 64, 256, 128, HopperBF16WgmmaDot16, SCALE)["context"] == 2048
