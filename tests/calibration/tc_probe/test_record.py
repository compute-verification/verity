from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

TC_PROBE = Path(__file__).resolve().parents[3] / "calibration" / "tc_probe"
if str(TC_PROBE) not in sys.path:
    sys.path.insert(0, str(TC_PROBE))
spec = importlib.util.spec_from_file_location("tc_probe", TC_PROBE / "tc_probe.py")
tc_probe = importlib.util.module_from_spec(spec)
sys.modules["tc_probe"] = tc_probe
spec.loader.exec_module(tc_probe)


H200, H100, UNKNOWN = "NVIDIA H200", "NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB"


CANARY = {"canary": {"asserted_elements": 64, "total_mismatches_by_model": {"m": 0}}}


@pytest.mark.parametrize("card, member", [(H200, "mma_f16-h200"), (H100, "mma_f16-h100")])
def test_the_result_is_at_the_instruction_on_the_card_records_short(tmp_path, capsys, card, member) -> None:
    tc_probe.record(tmp_path, "mma_f16", card, CANARY, ["m"])
    doc = json.loads((tmp_path / tc_probe.RECORD / "result.json").read_text())
    assert doc["configuration"] == member and doc["guard"]["held"] and doc["parameters"]["words_compared"] == 64
    assert [(v["name"], v["value"]) for v in doc["numbers"]] == [(tc_probe.METRIC, 0)]


def test_a_card_no_record_names_writes_no_result_and_is_named(tmp_path) -> None:
    with pytest.raises(SystemExit, match=re.escape(repr(UNKNOWN))):
        tc_probe.record(tmp_path, "mma_f16", UNKNOWN, CANARY, ["m"])
    assert not (tmp_path / tc_probe.RECORD).exists()
