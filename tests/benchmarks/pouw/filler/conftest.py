"""Read the report and scorer from the filler package beside the PoUW harness."""
import pytest

from filler_checkout import use_checkout

use_checkout()


@pytest.fixture(autouse=True)
def _no_run_result(monkeypatch):
    """No test writes into a research run's result (`tests/test_tests_write_no_measurement.py`)."""
    for name in ("RESEARCH_RUN_DIR", "OUT"):
        monkeypatch.delenv(name, raising=False)
