"""The tests' shared stand-ins are modules beside them, whose asserts pytest rewrites as it rewrites a test's."""

from __future__ import annotations

import pytest

pytest.register_assert_rewrite("kit_standins")


@pytest.fixture(autouse=True)
def _no_run_result(monkeypatch):
    """No test writes into a research run's result: under `research run` a test inherits `RESEARCH_RUN_DIR` and `OUT`,
    where a command a test starts writes the run's measurements whatever directory its caller names, so each test starts
    with both unset, and a test that writes as a run sets its own (`tests/test_tests_write_no_measurement.py`)."""
    for name in ("RESEARCH_RUN_DIR", "OUT"):
        monkeypatch.delenv(name, raising=False)

