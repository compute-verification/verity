"""An epoch's logs as a reader takes them while the engine core appends (`Log`)."""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

__all__ = ["Log"]


class Log:
    """An append-only log of JSON records, a line each, read while another process appends to it."""

    def __init__(self, path: Path) -> None:
        self.path, self._at = Path(path), 0

    def more(self) -> list[dict[str, Any]]:
        """The whole records appended since the last call."""
        if not self.path.is_file():
            return []
        with self.path.open("rb") as f:
            f.seek(self._at)
            data = f.read()
        whole = data[:data.rfind(b"\n") + 1]
        self._at += len(whole)
        return [json.loads(line) for line in whole.splitlines()]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Every whole record, from the first."""
        if self.path.is_file():
            with self.path.open("rb") as f:
                for line in f:
                    if line.endswith(b"\n"):
                        yield json.loads(line)
