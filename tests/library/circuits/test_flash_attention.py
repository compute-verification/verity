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
    got = R.flash_attention(q, k, v, scale, tile=16, step="hopper_wgmma", routine=routine, masked_from=1, softcap=cap)
    assert np.array_equal(np.array(want, np.uint16).reshape(NH, D), got)


@pytest.mark.slow
@pytest.mark.parametrize("routine,step,softcap", [("fa3", "hopper_wgmma", False), ("fa2", "ampere_mma", False),
                                                         ("fa2", "hopper_wgmma", True)])
def test_gates_are_the_reference(routine, step, softcap):
    n, T, NH = 2, 18, 2
    t = bind(F.FlashAttention, keys=T, heads=NH, kv_heads=1, width=D, tile=16, step=step, routine=routine,
             masked_from=1, softcap=softcap, split=None, lse=False, scale=None)
    q, k, v = _bf16((n, NH, D)), _bf16((n, T, 1, D)), _bf16((n, T, 1, D))
    scale, cap = (_f32(50 * LOG2E), _f32(D ** -0.5 / 50)) if softcap else (_f32(D ** -0.5 * LOG2E), None)
    words = [np.full(n, w, np.uint32) for w in ((cap, scale) if softcap else (scale,))]
    got = evaluate_words(t, q, k, v, *words)
    want = np.stack([R.flash_attention(q[i], k[i], v[i], scale, tile=16, step=step, routine=routine,
                                       masked_from=1, softcap=cap) for i in range(n)])
    assert np.array_equal(got, want)


@pytest.mark.slow
def test_first_tile_lowers_as_the_replaced_block():
    from op_circuits.registry import boolean_attention as BA

    old = L.lower(bind(BA.AttnBlockV14, D=D, NVIS=1, FIRST=True, BN=16))
    new = L.lower(bind(F.FlashAttentionTile, width=D, visible=1, first=True, tile=16, step="ampere_mma",
                       routine="fa2", checked=True, softcap=False, scale=None))
    assert (new.ands, new.type) == (old.ands, old.type)


@pytest.mark.parametrize("old,module,new", [
    ("FlashMlaKvRow_v2{DN=16,DR=16,QT=8}", "boolean_flashmla", bind(M.MlaDecodeRow, routine="flashmla", nope_width=16, rope_width=16, group_size=8)),
    ("FlashMlaRowValid_v2", "boolean_flashmla", bind(M.MlaDecodeRowValid)),
    ("FlashMlaGatherRow_v2{DN=16,DR=16,QT=8}", "boolean_flashmla_prefill",
     bind(M.MlaDecodeRow, routine="flashmla_prefill", nope_width=16, rope_width=16, group_size=8)),
    ("FlashMlaPrefillValid_v2", "boolean_flashmla_prefill", bind(M.MlaDecodeWorkspaceValid)),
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


@pytest.mark.parametrize("keys,queries,row,width", [(200, 1, 0, 128), (300, 300, 299, 64), (300, 300, 10, 128), (65, 2, 1, 64)])
def test_launch_is_the_replaced_rules(keys, queries, row, width):
    from op_circuits.numerics import fa3_model
    from op_circuits.registry import attention_vocab as V

    fa2 = F.launch("sm120", keys=keys, heads=8, kv_heads=1, width=width, row=row, queries=queries)
    assert fa2["masked_from"] == V.fa2_masked_from(keys, queries, row, fa2["tile"], True)
    fa3 = F.launch("sm90", keys=keys, heads=8, kv_heads=1, width=width, row=row, queries=queries)
    tile_rows = fa3_model.kblock_m_for(width, queries, 8)
    assert fa3["tile"] == fa3_model.kblock_n_for(width, queries, 8)
    assert fa3["masked_from"] == V.fa3_masked_from(fa3["keys"], fa3["tile"], row, tile_rows, 8)


def test_launch_binds_each_architecture():
    assert F.launch("sm90", keys=300, heads=8, kv_heads=1, width=256, row=299, queries=300) == dict(
        keys=300, heads=8, kv_heads=1, width=256, softcap=False, split=None, lse=False, scale=None, tile=80, step="hopper_wgmma",
        routine="fa3", masked_from=3)
    assert F.launch("sm120", keys=200, heads=4, kv_heads=1, width=128, causal=False)["masked_from"] == 3
    assert F.launch("sm80", keys=200, heads=4, kv_heads=1, width=64, queries=200, row=199)["step"] == "ampere_mma"
    assert M.launch("flashmla", 16, 320, (0, 3, 5), window=128)["splits"] == (0, 3, 5)
    assert M.launch("triton", 20, 40)["splits"] == (0, 2)
    with pytest.raises(ValueError, match="no flash attention rule"):
        F.launch("sm70", keys=4, heads=1, kv_heads=1, width=64)


def _lse(n: int) -> np.ndarray:
    x = (RNG.standard_normal(n) * 4).astype(np.float32).view(np.uint32)
    x[:3] = [0xFF800000, 0x7F800000, 0x7FC00000][: len(x[:3])]
    return x


def test_merge_reference_is_the_replaced_word_definition():
    from op_circuits.registry import merge_attn_states as MA

    NH, D = 6, 8
    p, s, p_lse, s_lse = _bf16((NH, D)), _bf16((NH, D)), _lse(NH), _lse(NH)[::-1].copy()
    want = evaluate(bind(MA.MergeAttnStates, NH=NH, D=D), p.ravel().tolist(), p_lse.tolist(), s.ravel().tolist(), s_lse.tolist())
    assert np.array_equal(np.array(want, np.uint16).reshape(NH, D), R.merge_attention_states(p, p_lse, s, s_lse))


def test_merge_gates_are_the_reference():
    n, NH, D = 4, 3, 8
    p, s = _bf16((n, NH, D)), _bf16((n, NH, D))
    p_lse, s_lse = _lse(n * NH).reshape(n, NH), _lse(n * NH)[::-1].reshape(n, NH).copy()
    got = evaluate_words(bind(F.MergeAttentionStates, heads=NH, width=D), p, p_lse, s, s_lse)
    want = np.stack([R.merge_attention_states(p[i], p_lse[i], s[i], s_lse[i]) for i in range(n)])
    assert np.array_equal(got, want)


def test_merge_lowers_as_the_lifted_word_definition():
    from verity.circuits.ops.boolean.versions import sigma_lift

    from op_circuits.registry import merge_attn_states as MA

    L.registry()
    old = L.lower(bind(sigma_lift(MA.MergeAttnStatesHead, 2, register=False), D=8))
    new = L.lower(bind(F.MergeAttentionStatesRow, width=8))
    assert (new.ands, new.type) == (old.ands, old.type)


def _split_case(T: int, routine: str, split, lse: bool):
    from verity.circuits.ops import mufu as MU
    from verity.circuits.ops import prims as P

    from op_circuits.registry import fa2_split, fa3_split, hopper

    if routine == "fa2":
        return bind(fa2_split.Fa2AttentionSplit, T=T, NS=split[0], NH=1, KVH=1, D=D, BN=16, DOT=P.HopperBF16WgmmaDot16,
                    INV=MU.Fa2InvSum, MASKED_FROM=1)
    kw = dict(T=T, D=D, BN=16, MASKED_FROM=1, DOT=P.HopperBF16WgmmaDot16, INV=hopper.Fa3InvSum)
    if split is None:
        return bind(fa3_split.AttentionHeadLse, **kw)
    return bind(fa3_split.AttentionHeadSplitLse if lse else fa3_split.AttentionHeadSplit, PER=split[1], **kw)


SPLITS = [("fa2", (4, 1), False), ("fa3", (2, 2), False), ("fa3", (3, 1), True), ("fa3", None, True)]


@pytest.mark.parametrize("routine,split,lse", SPLITS)
def test_split_reference_is_the_replaced_word_definitions(routine, split, lse):
    from op_circuits.registry import b1

    T = 40
    q, k, v = _bf16((1, D)), _bf16((T, 1, D)), _bf16((T, 1, D))
    want = evaluate(_split_case(T, routine, split, lse), q.ravel().tolist(), k.ravel().tolist(), v.ravel().tolist())
    got = R.flash_attention(q, k, v, b1.scale_log2_bits(D), tile=16, step="hopper_wgmma", routine=routine, masked_from=1,
                            split=split, lse=lse, softmax_scale=_f32(D ** -0.5))
    assert list(want) == (np.concatenate([got[0].ravel(), got[1]]).tolist() if lse else got.ravel().tolist())


@pytest.mark.slow
@pytest.mark.parametrize("routine,split,lse", [("fa2", (3, 1), False), ("fa3", (3, 1), True)])
def test_split_gates_are_the_reference(routine, split, lse):
    n, T = 2, 33
    t = bind(F.FlashAttention, keys=T, heads=1, kv_heads=1, width=D, tile=16, step="hopper_wgmma", routine=routine,
             masked_from=1, softcap=False, split=split, lse=lse, scale=D ** -0.5)
    q, k, v = _bf16((n, 1, D)), _bf16((n, T, 1, D)), _bf16((n, T, 1, D))
    scale, sm = _f32(D ** -0.5 * LOG2E), _f32(D ** -0.5)
    got = evaluate_words(t, q, k, v)
    want = [R.flash_attention(q[i], k[i], v[i], scale, tile=16, step="hopper_wgmma", routine=routine, masked_from=1,
                              split=split, lse=lse, softmax_scale=sm) for i in range(n)]
    if lse:
        assert np.array_equal(got, np.stack([np.concatenate([w[0].ravel(), w[1]]) for w in want]))
    else:
        assert np.array_equal(got, np.stack(want))


@pytest.mark.parametrize("splits", [(0, 1), (0, 1, 2)])
def test_mla_v32_reference_is_the_replaced_word_definition_and_its_gates(splits):
    from verity.circuits.ops import prims as P

    from op_circuits.registry import flashmla as FM
    from op_circuits.registry import flashmla_dsv32 as V

    NH, DN, DR, QT, BN = 1, 16, 16, 8, 16
    N = splits[-1] * BN
    q, rope = _bf16((NH, DN + DR)), _bf16((N, DR))
    nope = RNG.integers(0, 0x78, (N, DN)).astype(np.uint8)
    scales = RNG.uniform(0.5, 2, (N, DN // QT)).astype(np.float32).view(np.uint32)
    index = RNG.integers(-1, 5, N).astype(np.int64) & 0xFFFFFFFF
    scale = FM.scale_log2_bits(0.25)
    old = bind(V.FlashMlaV32Decode, NH=NH, SPLITS=splits, DN=DN, DR=DR, QT=QT, BN=BN, DOT=P.HopperBF16WgmmaDot16, SCALE=0.25)
    want = evaluate(old, q.ravel().tolist(), nope.ravel().tolist(), scales.ravel().tolist(), rope.ravel().tolist(), index.tolist())
    ref = MR.mla_decode_v32(q, nope, scales, rope, index, scale, splits=splits, group_size=QT, tile=BN)
    assert np.array_equal(np.array(want, np.uint16).reshape(NH, DN), ref)
    t = bind(M.MlaDecode, **M.launch("flashmla_v32", NH, N, splits, nope_width=DN, rope_width=DR, group_size=QT, tile=BN,
                                     scale=0.25))
    got = evaluate_words(t, q[None], nope[None], scales[None], rope[None], index[None])[0]
    assert np.array_equal(got, ref)


@pytest.mark.slow
def test_mla_triton_reference_is_the_replaced_definition_and_its_gates():
    from verity.circuits.ops.boolean import gemm as BG

    from op_circuits.registry import mla as TM

    H, T, DL, DR, scale = 2, 40, 32, 16, _f32(0.125)
    q, kv = _bf16((H, DL + DR)), _bf16((T, DL + DR))
    old = bind(TM.TritonMlaDecode, H=H, T=T, DL=DL, DR=DR, BN=32, SPLITS=1, SCALE=scale, DOT=BG.HopperBF16WgmmaDot16)
    ref = MR.mla_decode_triton(q, kv, scale, nope_width=DL)
    assert np.array_equal(evaluate_words(old, q[None], kv[None])[0], ref)
    t = bind(M.MlaDecode, **M.launch("triton", heads=H, keys=T, nope_width=DL, rope_width=DR, scale=0.125))
    assert np.array_equal(evaluate_words(t, q[None], kv[None])[0], ref)


@pytest.mark.parametrize("old,new", [
    ("FlashMlaV32KvRow", dict(routine="flashmla_v32", nope_width=16, rope_width=16, group_size=8)),
])
def test_mla_v32_row_lowers_as_the_lifted_word_definition(old, new):
    from verity.circuits.ops.boolean.versions import sigma_lift

    from op_circuits.registry import flashmla_dsv32 as V

    L.registry()
    a = L.lower(bind(sigma_lift(getattr(V, old), 2, register=False), DN=16, DR=16, QT=8))
    b = L.lower(bind(M.MlaDecodeRow, **new))
    assert (b.ands, b.type) == (a.ands, a.type)


@pytest.mark.parametrize("pairs", [1, 2])
def test_mla_prefill_reference_is_the_replaced_word_definition(pairs):
    from verity.circuits.ops import prims as P

    from op_circuits.registry import flashmla as FM
    from op_circuits.registry import flashmla_prefill as FP

    NH, D, BN = 1, 32, 16
    N = 2 * pairs * BN
    q, kv = _bf16((NH, D)), _bf16((N, D))
    index = RNG.integers(-2, 40, N).astype(np.int64) & 0xFFFFFFFF
    length, rows, sink = N - 5, 36, [_f32(0.2)]
    old = bind(FP.FlashMlaPrefill, NH=NH, NP=pairs, D=D, BN=BN, DOT=P.HopperBF16WgmmaDot16, SCALE=0.25)
    want = evaluate(old, q.ravel().tolist(), kv.ravel().tolist(), index.tolist(), length, rows, sink)
    got = MR.mla_prefill(q, kv, index, length, rows, sink, FM.scale_log2_bits(0.25), tile=BN)
    assert np.array_equal(np.array(want, np.uint16).reshape(NH, D), got)


def test_mla_gather_reference_is_the_replaced_word_definition():
    from op_circuits.registry import flashmla_prefill as FP

    nope, scales = RNG.integers(0, 0x78, (4, 16)).astype(np.uint8), RNG.integers(120, 130, (4, 2)).astype(np.uint8)
    rope = _bf16((4, 16))
    for r in range(4):
        want = evaluate(bind(FP.FlashMlaGatherRow, DN=16, DR=16, QT=8), nope[r].tolist(), scales[r].tolist(), rope[r].tolist())
        assert list(want) == MR.gather_row(nope[r], scales[r], rope[r], 8)


def _lut_case(D: int = 32, K: int = 5):
    import struct

    q = _bf16((D,))
    k, v = RNG.integers(0, 256, (K, D)).astype(np.uint8), RNG.integers(0, 256, (K, D)).astype(np.uint8)
    sk, sv = _f32(0.02), RNG.uniform(0.001, 0.05, D).astype(np.float32).view(np.uint32)
    v0 = np.array([_f32(float(c)) for c in v[0].astype(np.int8)], np.uint32)
    return q, k, sk, v, sv, v0, struct.unpack("<Q", struct.pack("<d", D ** -0.5))[0]


def test_lut_reference_is_the_replaced_word_definition_and_its_gates():
    from op_circuits.registry import int8_exact as IE

    q, k, sk, v, sv, v0, scale = _lut_case()
    want = evaluate(bind(IE.Int8LutAttentionRow, D=32, S=5, SCALE=32 ** -0.5), q.tolist(), k.ravel().tolist(), sk,
                    v.ravel().tolist(), sv.tolist(), v0.tolist())
    ref = R.lut_attention(q, k, sk, v, sv, v0, scale)
    assert list(want) == ref.tolist()
    got = evaluate_words(bind(F.LutAttention, width=32, keys=5, scale=32 ** -0.5), q[None], k[None], np.array([sk], np.uint32),
                         v[None], sv[None], v0[None])[0]
    assert np.array_equal(got, ref)


@pytest.mark.parametrize("module,key,new", [
    ("boolean_int8", "Int8LutSoftmax_v3{S=3}", lambda: bind(F.LutAttentionSoftmax, keys=3)),
    ("boolean_int8", "Int8AttnOut_v2", lambda: bind(F.LutAttentionOutput)),
    ("boolean_int8", "Int8AttnScale_v2{SCALE=0.1767766952966369}", lambda: bind(F.LutAttentionScale, scale=32 ** -0.5)),
    ("boolean_fa2_split", "Fa2SplitEnd_v2{D=16,INV=Fa2InvSum_v2,SCALE=0.25}",
     lambda: bind(F.FlashAttentionSplitEnd, width=16, routine="fa2", scale=0.25)),
    ("boolean_sparse_mla_split", "SparseMlaSplitEnd_v2{DV=16,INV=Fa3InvSum_v2,SCALE=0.0625}",
     lambda: bind(F.FlashAttentionSplitEnd, width=16, routine="fa3", scale=0.0625)),
])
def test_folded_scale_pieces_lower_as_the_replaced_definitions(module, key, new):
    got = L.lower(new())
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"])
