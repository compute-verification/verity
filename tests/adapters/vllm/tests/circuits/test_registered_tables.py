"""The tables a program brings as registered inputs (`registry.tables`): the read takes the table as an operand, and the Definitions
that read it compute what their twins, whose primitive evaluator holds the table, compute."""

from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.boolean import table as BT
from verity.circuits.defs import REGISTRY
from verity.circuits.evaluation import evaluate
from verity.circuits.types import Array, Value

from op_circuits.registry import dense as D
from op_circuits.registry import tables as T


def test_the_read_takes_the_entry_at_the_index_low_bits_its_words_low_first():
    rng = np.random.default_rng(11)
    r16 = T.table_read(16, 1)
    assert r16.id == "TableRead16x1_v1" and r16.params[0][1] == Value(16) and r16.ret == Value(16)
    assert r16.params[1][1] == T.table_type("gelu_tanh_bf16") == Array(1024, Array(64, Value(16)))
    words = rng.integers(0, 1 << 16, 1 << 16).tolist()
    for i in [0, 1, 0xFFFF, *rng.integers(0, 1 << 16, 8).tolist()]:
        assert evaluate(r16, i, words) == (words[i],)
    r27 = T.table_read(27, 2)
    assert r27.id == "TableRead27x2_v1" and r27.params[0][1] == Value(32) and r27.ret == Value(32)
    assert r27.params[1][1] == T.table_type("tanh_rn") == Array(1 << 22, Array(64, Value(16)))
    word = lambda j: (j * 0x9E37) & 0xFFFF   # noqa: E731
    for idx in [0, (1 << 27) - 1, 0xF8000005, 0x0123_4567]:
        e = idx & ((1 << 27) - 1)
        assert r27.evaluate_lazy(lambda j, idx=idx: idx if j == 0 else word(j - 1)) == word(2 * e) | word(2 * e + 1) << 16
    with pytest.raises(ValueError, match="do not fill rows"):
        T.table_read(4, 1)


def test_a_read_has_its_boolean_form_up_to_max_words():
    """`table_read` makes `TableRead{IB}x{EW}_v2` with the read (`verity.circuits.boolean.table`, by which Flock lowers it) up
    to `BT.MAX_WORDS` table words, and `gelu_tanh_bf16`'s and `tanh_rn`'s reads, past it, have none."""
    r = T.table_read(6, 1)
    assert REGISTRY.defs["TableRead6x1_v2"] is BT.table_read(r, 6) and REGISTRY.defs["TableRead6x1_v2"].word is r
    for name in ("gelu_tanh_bf16", "tanh_rn"):
        p = T.table_read(*T.TABLES[name])
        assert f"{p.name}_v2" not in REGISTRY.defs


def test_tanh_rn_entries_are_tanh_f32_rn_at_the_region_words_low_27_bits():
    rng = np.random.default_rng(12)
    lo, hi = T.TANH_RN_LO, T.TANH_RN_HI
    region = [lo, lo + 1, 0x3F800000, 0x40000000, 0x3FFFFFFF, hi - 1, *rng.integers(lo, hi, 200).tolist()]
    for w in region:
        e = T.tanh_rn_entry(w & 0x7FFFFFF)
        assert e == D.tanh_f32_bits(w) and e < 1 << 31
    assert hi - lo < 1 << 27   # every region word has its own index
    assert T.tanh_rn_entry((lo - 1) & 0x7FFFFFF) == 0 == T.tanh_rn_entry(hi & 0x7FFFFFF)
