"""CPU checks for the B300 glue capture's operands, models and verdict."""
from __future__ import annotations

import numpy as np

from tests.properties import glm53_b300_glue_capture_gpu as X
from verity_vllm.definitions.registry import fp8_ds_mla_upconvert as U
from verity_vllm.records.property_record import REGISTRY


def test_schema_is_registered() -> None:
    assert X.SCHEMA == REGISTRY["glm53_b300_glue_capture"].schema


def test_residual_models_differ_only_on_nan() -> None:
    a, b = X.residual_operands()
    assert a.shape == b.shape == (len(X.RESIDUAL_B) + X.RESIDUAL_RANDOM, 1 << 16)
    m = X.residual_models(a, b)
    differ = m["Bf16AddRow_v1"] != m["ResidualAdd_v1"]
    assert differ.any()
    assert set(m["Bf16AddRow_v1"][differ].tolist()) == {0x7FFF} and set(m["ResidualAdd_v1"][differ].tolist()) == {0x7FC0}
    from verity.circuits.ops.rows import add_row

    row = 6  # b = NaN 0x7FC0
    assert add_row(a[row, :4096].tolist(), b[row, :4096].tolist()) == m["Bf16AddRow_v1"][row, :4096].tolist()


def test_q_operands_hold_every_word() -> None:
    x = X.q_operands()
    assert x.shape == (X.Q_TOKENS, X.HEADS, X.NOPE + X.ROPE)
    assert len(np.unique(x)) == 1 << 16


def test_dequant_rows_follow_the_block_table() -> None:
    o = X.dequant_operands()
    assert set(np.unique(o["cache"]).tolist()) == set(range(256))
    s = X.SCALES[1]
    got = X.dequant_rows_at(o, s)
    assert got.shape == (int(o["cu_seq_lens"][-1]), X.ENTRY)
    r, i = 2, 70  # request 2's token 70 sits at position 134: logical block 2, row 6
    row = o["cache"][o["block_table"][r, 2], 6]
    assert got[o["cu_seq_lens"][r] + i].tolist() == [U.reference_word(int(v), s) for v in row]


def test_index_rows_compact_valid_slots_in_column_order() -> None:
    o = {"req_id": np.array([1], np.int32), "block_table": np.array([[3, 4], [7, 9]], np.int32),
         "token_indices": np.array([[-1, 70, 5, 128, -5, 64, 1000]], np.int32)}
    out, counts = X.index_rows(o, 72)
    assert counts.tolist() == [3]
    assert out[0].tolist() == [9 * 72 + 6, 7 * 72 + 5, 9 * 72 + 0, -1, -1, -1, -1]


def test_index_operands_cover_every_case() -> None:
    o = X.index_operands()
    tok = o["token_indices"]
    width = o["block_table"].shape[1]
    assert (tok == -1).any() and (tok == -5).any() and (tok // X.BLOCK >= width).any()
    assert (tok[3] == -1).all() and (tok[4] >= 0).all()


def test_verdict_needs_every_phase() -> None:
    doc = {"gate": {"ok": True}, "errors": {}, **{p: {"ok": True} for p in X.PHASES}}
    assert X._verdict(doc)
    for p in X.PHASES:
        assert not X._verdict({**doc, p: {"ok": False}})
    assert not X._verdict({**doc, "errors": {"index": "boom"}})
    assert not X._verdict({**doc, "gate": {"ok": False}})
