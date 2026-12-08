"""A pytest plugin under which every hosted party's moves are checked against the walk of the whole log
(`loop.CHECK_ALL`): ``pytest -p loop_check``, with this directory on the path."""
from __future__ import annotations

from verity.runtime import loop


def pytest_configure(config) -> None:
    loop.CHECK_ALL = True
