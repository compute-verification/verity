import sys
from pathlib import Path

import pytest

# the probe's modules import each other by name, as `python calibration/tc_probe/tc_probe.py` runs them
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "calibration" / "tc_probe"))


@pytest.fixture(autouse=True)
def _no_run_result(monkeypatch):
    """No test writes into a research run's result (`tests/test_tests_write_no_measurement.py`)."""
    for name in ("RESEARCH_RUN_DIR", "OUT"):
        monkeypatch.delenv(name, raising=False)
