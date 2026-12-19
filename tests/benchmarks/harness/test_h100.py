from __future__ import annotations


import pytest

from verity_bench import kit

#: nvidia-smi's names for the H100s and the H200, and the card each is, by the node side's test (`kit.is_card`)
NAMES = {"NVIDIA H100 80GB HBM3": "h100", "NVIDIA H200": "h200", "NVIDIA H100 NVL": None, "NVIDIA H100 PCIe": None}


@pytest.mark.parametrize("name, card", NAMES.items())
def test_an_h100_spec_takes_the_h100_sxm_card_alone_and_an_h200_spec_no_h100(name, card):
    assert [gpu for gpu in ("h100", "h200") if kit.is_card(name, gpu)] == ([card] if card else [])
