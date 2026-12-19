"""`MhaPrefill_v1`: its reference against the word Definitions it replaces, its gates against its reference, and its units'
lowering against the replaced Definitions' on bits (`lowering_compare.deep_sigma`)."""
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
SMALL = {"NH": 1, "DN": 16, "DR": 16, "DV": 16, "BN": 128, "DOT": HopperBF16WgmmaDot16, "SCALE": SCALE}


def _bf16(*shape: int) -> np.ndarray:
    return (RNG.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _bits(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint64) << np.arange(mask.shape[1], dtype=np.uint64)).sum(1)[:, None]


def _inputs(n: int, C: int, T: int):
    D, NH, DV = SMALL["DN"] + SMALL["DR"], SMALL["NH"], SMALL["DV"]
    mask = RNG.integers(0, 2, size=(n, C + T)).astype(np.uint8)
    mask[:, C] = 1
    return _bf16(n, NH, D), _bf16(n, C, NH, D), _bf16(n, C, NH, DV), _bf16(n, T, NH, D), _bf16(n, T, NH, DV), mask


@pytest.mark.parametrize("impl", M.IMPLS)
def test_reference_is_the_replaced_word_definitions(impl):
    from op_circuits.registry import hopper
    from op_circuits.registry import masked_mha_fa4 as F
    from op_circuits.registry import ragged_mha_trtllm as X
    from verity.circuits.evaluation.reference import evaluate

    T = 3
    q, _, _, k, v, mask = _inputs(2, 0, T)
    head = {k_: v_ for k_, v_ in SMALL.items() if k_ != "NH"} | {"DOT": hopper.HopperBF16WgmmaDot16}
    old = bind(F.MaskedMhaHeadFa4 if impl == "fa4_masked" else X.RaggedMhaHeadTrtllm, T=T, LSE=True, **head)
    for i in range(2):
        out, lse = R.mha_prefill(impl, q[i], k[i], v[i], SCALE, mask[i] if impl == "fa4_masked" else None)
        bits = ([int(b) for b in mask[i]],) if impl == "fa4_masked" else ()
        want = evaluate(old, [int(x) for x in q[i, 0]], [int(x) for x in k[i, :, 0].ravel()], [int(x) for x in v[i, :, 0].ravel()],
                        *bits)
        assert list(want) == [int(x) for x in out[0]] + [int(lse[0])]


@pytest.mark.parametrize("impl", M.IMPLS)
@pytest.mark.parametrize("C", [None, 0, 2])
def test_gates_are_the_reference(impl, C):
    n, T = 3, 2
    q, kc, vc, k, v, mask = _inputs(n, C or 0, T)
    t = bind(M.MhaPrefill, IMPL=impl, C=C, T=T, LSE=C is None, **SMALL)
    ctx = (kc.reshape(n, -1), vc.reshape(n, -1)) if C else ()
    bits = (_bits(mask if C is not None else mask[:, (C or 0):]),) if impl == "fa4_masked" else ()
    got = evaluate_words(t, q.reshape(n, -1), *ctx, k.reshape(n, -1), v.reshape(n, -1), *bits)
    for i in range(n):
        m = mask[i] if impl == "fa4_masked" else None
        if C is None:
            out, lse = R.mha_prefill(impl, q[i], k[i], v[i], SCALE, m)
            want = np.concatenate([out.ravel(), lse])
        else:
            want = R.mha_prefill(impl, q[i], k[i], v[i], SCALE, m, kc[i] if C else None, vc[i] if C else None,
                                 context=True).ravel()
        assert np.array_equal(got[i].ravel(), want)


@pytest.mark.parametrize("old,new", [
    ("RaggedMhaSoftmaxTrtllm_v1{NVIS=5,FIRST=True,BN=16,SCALE=0.0625}",
     "MhaPrefillSoftmax_v1{IMPL='trtllm_ragged',NVIS=5,FIRST=True,BN=16,SCALE=0.0625}"),
    ("MaskedMhaEndFa4_v1{DV=16,SCALE=0.0625,LSE=False}", "MhaPrefillEnd_v1{IMPL='fa4_masked',DV=16,SCALE=0.0625,LSE=False}"),
])
def test_lowering_is_the_replaced_definitions(old, new):
    a, b = L.compare(f"sigma({old})", new)
    assert (a.ands, a.type) == (b.ands, b.type)


def test_launch():
    s = M.launch(False, 0, 4, 8, 192, 64, 256, 128, HopperBF16WgmmaDot16, SCALE)
    assert (s["IMPL"], s["C"], s["T"], s["LSE"]) == ("trtllm_ragged", None, 5, False)
    assert M.launch(True, 2048, 0, 8, 192, 64, 256, 128, HopperBF16WgmmaDot16, SCALE)["C"] == 2048
