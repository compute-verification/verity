"""`FlashAttention_v1` and `MlaDecode_v1`: their references against the Definitions they replace, their gates against their
references, their lowering against the replaced Boolean Definitions', and their launch rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate

from operations.attention import flash as F
from operations.attention import flash_reference as R
from operations.attention import mla_decode as M
from operations.attention import mla_decode_reference as MR
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
D = 16
LOG2E = 1.4426950408889634


def _f32(x: float) -> int:
    return int(np.float32(x).view(np.uint32))


def _bf16(shape) -> np.ndarray:
    x = RNG.standard_normal(shape).astype(np.float32)
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _old_flash(routine: str, softcap: bool):
    from verity.circuits.ops import mufu as MU
    from verity.circuits.ops import prims as P

    from op_circuits.registry import fa2_check_inf, hopper, value_inputs

    dot = P.HopperBF16WgmmaDot16
    if softcap:
        return value_inputs.AttentionSoftcapV5, dict(DOT=dot, INV=MU.Fa2InvSum)
    if routine == "fa3":
        return value_inputs.AttentionV13, dict(DOT=dot, INV=hopper.Fa3InvSum)
    return fa2_check_inf.AttentionV11, dict(DOT=dot, INV=MU.Fa2InvSum)


@pytest.mark.parametrize("routine,softcap", [("fa3", False), ("fa2", False), pytest.param("fa2", True, marks=pytest.mark.slow)])
def test_reference_is_the_replaced_word_definitions(routine, softcap):
    T, NH, KVH = 20, 2, 1
    q, k, v = _bf16((NH, D)), _bf16((T, KVH, D)), _bf16((T, KVH, D))
    scale, cap = (_f32(50 * LOG2E), _f32(D ** -0.5 / 50)) if softcap else (_f32(D ** -0.5 * LOG2E), None)
    old, kw = _old_flash(routine, softcap)
    words = (cap, scale) if softcap else (scale,)
    want = evaluate(bind(old, T=T, NH=NH, KVH=KVH, D=D, BN=16, MASKED_FROM=1, **kw), q.ravel().tolist(), k.ravel().tolist(),
                    v.ravel().tolist(), *words)
    got = R.flash_attention(q, k, v, scale, tile=16, instruction="hopper_wgmma", routine=routine, masked_from=1, softcap=cap)
    assert np.array_equal(np.array(want, np.uint16).reshape(NH, D), got)


@pytest.mark.slow
@pytest.mark.parametrize("routine,instruction,softcap", [("fa3", "hopper_wgmma", False), ("fa2", "ampere_mma", False),
                                                         ("fa2", "hopper_wgmma", True)])
def test_gates_are_the_reference(routine, instruction, softcap):
    n, T, NH = 2, 18, 2
    t = bind(F.FlashAttention, keys=T, heads=NH, kv_heads=1, head_size=D, tile=16, instruction=instruction, routine=routine,
             masked_from=1, softcap=softcap)
    q, k, v = _bf16((n, NH, D)), _bf16((n, T, 1, D)), _bf16((n, T, 1, D))
    scale, cap = (_f32(50 * LOG2E), _f32(D ** -0.5 / 50)) if softcap else (_f32(D ** -0.5 * LOG2E), None)
    words = [np.full(n, w, np.uint32) for w in ((cap, scale) if softcap else (scale,))]
    got = evaluate_words(t, q, k, v, *words)
    want = np.stack([R.flash_attention(q[i], k[i], v[i], scale, tile=16, instruction=instruction, routine=routine,
                                       masked_from=1, softcap=cap) for i in range(n)])
    assert np.array_equal(got, want)


@pytest.mark.slow
def test_first_tile_lowers_as_the_replaced_block():
    from op_circuits.registry import boolean_attention as BA

    old = L.lower(bind(BA.AttnBlockV14, D=D, NVIS=1, FIRST=True, BN=16))
    new = L.lower(bind(F.FlashAttentionTile, head_size=D, visible=1, first=True, tile=16, instruction="ampere_mma",
                       routine="fa2", checked=True, softcap=False))
    assert (new.ands, new.type) == (old.ands, old.type)


@pytest.mark.parametrize("old,module,new", [
    ("FlashMlaKvRow_v2{DN=16,DR=16,QT=8}", "boolean_flashmla", bind(M.MlaDecodeRow, nope_size=16, rope_size=16, group_size=8)),
    ("FlashMlaRowValid_v2", "boolean_flashmla", bind(M.MlaDecodeRowValid)),
])
def test_mla_rows_lower_as_the_replaced_definitions(old, module, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin(module, old)["and"], _pin(module, old)["type"])


@pytest.mark.parametrize("splits", [(0, 1), (0, 1, 2)])
def test_mla_reference_is_the_replaced_word_definition(splits):
    from verity.circuits.ops import prims as P

    from op_circuits.registry import flashmla as FM

    NH, DN, DR, QT, BN, NW = 1, 8, 8, 8, 16, 16
    N = splits[-1] * BN
    q, rope = _bf16((NH, DN + DR)), _bf16((N, DR))
    nope = RNG.integers(0, 0x78, (N, DN)).astype(np.uint8)
    scales = RNG.integers(120, 130, (N, DN // QT)).astype(np.uint8)
    index = RNG.integers(-1, 5, N).astype(np.int64) & 0xFFFFFFFF
    lengths, sink = [13, 9][:1 + (N > NW)], [_f32(0.3)] * NH
    old = bind(FM.FlashMlaDecode, NH=NH, SPLITS=splits, NW=NW, DN=DN, DR=DR, QT=QT, BN=BN, DOT=P.HopperBF16WgmmaDot16, SCALE=0.25)
    want = evaluate(old, q.ravel().tolist(), nope.ravel().tolist(), scales.ravel().tolist(), rope.ravel().tolist(),
                    index.tolist(), *lengths, sink)
    got = MR.mla_decode(q, nope, scales, rope, index, lengths, sink, FM.scale_log2_bits(0.25), splits=splits, window=NW,
                        group_size=QT, tile=BN)
    assert np.array_equal(np.array(want, np.uint16).reshape(NH, -1), got)


@pytest.mark.parametrize("keys,queries,row,head_size", [(200, 1, 0, 128), (300, 300, 299, 64), (300, 300, 10, 128), (65, 2, 1, 64)])
def test_launch_is_the_replaced_rules(keys, queries, row, head_size):
    from op_circuits.numerics import fa3_model
    from op_circuits.registry import attention_vocab as V

    fa2 = F.launch("sm120", keys=keys, heads=8, kv_heads=1, head_size=head_size, row=row, queries=queries)
    assert fa2["masked_from"] == V.fa2_masked_from(keys, queries, row, fa2["tile"], True)
    fa3 = F.launch("sm90", keys=keys, heads=8, kv_heads=1, head_size=head_size, row=row, queries=queries)
    tile_rows = fa3_model.kblock_m_for(head_size, queries, 8)
    assert fa3["tile"] == fa3_model.kblock_n_for(head_size, queries, 8)
    assert fa3["masked_from"] == V.fa3_masked_from(fa3["keys"], fa3["tile"], row, tile_rows, 8)


def test_launch_binds_each_architecture():
    assert F.launch("sm90", keys=300, heads=8, kv_heads=1, head_size=256, row=299, queries=300) == dict(
        keys=300, heads=8, kv_heads=1, head_size=256, softcap=False, tile=80, instruction="hopper_wgmma", routine="fa3",
        masked_from=3)
    assert F.launch("sm120", keys=200, heads=4, kv_heads=1, head_size=128, causal=False)["masked_from"] == 3
    assert F.launch("sm80", keys=200, heads=4, kv_heads=1, head_size=64, queries=200, row=199)["instruction"] == "ampere_mma"
    assert M.launch(16, (0, 3, 5), 128)["splits"] == (0, 3, 5)
    with pytest.raises(ValueError, match="no flash attention rule"):
        F.launch("sm70", keys=4, heads=1, kv_heads=1, head_size=64)
