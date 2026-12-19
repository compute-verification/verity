"""The card as a spec's parameter: a spec lists the cards it runs on (`cards`, by their `short`), a run's card is the one
named (``SPEC@CARD``), else the spec's one, else the driver's, and a card the spec doesn't list is refused by name."""

from __future__ import annotations

from pathlib import Path


from verity_bench import jobs, served_table
from verity_bench.vllm.presets import split_card

ROOT = Path(__file__).resolve().parents[3]
POUW = "llama32-1b-1gpu-pouw-protocol-served"
H100, H200, RTX = "NVIDIA H100 80GB HBM3", "NVIDIA H200", "NVIDIA RTX PRO 6000 Blackwell Server Edition"
def test_a_spec_argument_names_its_card_after_an_at_by_id_or_recorded_path():
    assert split_card(POUW) == (POUW, None)
    assert split_card(f"{POUW}@h100") == (POUW, "h100")
    assert split_card(f"benchmarks/harness/specs/{POUW}@h100.toml") == (f"benchmarks/harness/specs/{POUW}.toml", "h100")
    assert jobs._relative_spec(f"{POUW}@h100", ROOT) == served_table.spec_path(f"{POUW}@h100")
