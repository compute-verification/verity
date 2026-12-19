"""The suite's autouse fixture: no test writes a measurement into a research run's result."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_run_result(monkeypatch):
    """No test writes into a research run's result: under `research run` a test inherits `RESEARCH_RUN_DIR` and `OUT`,
    where a command a test starts writes the run's measurements whatever directory its caller names, so each test
    starts with both unset, and a test that writes as a run sets its own."""
    for name in ("RESEARCH_RUN_DIR", "OUT"):
        monkeypatch.delenv(name, raising=False)
