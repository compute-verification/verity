"""circuit-check's bindings of `operations.moe.ffn`: none. Its smallest binding (two experts, depth and width 128) needs more
than 6.5 GB to lower, so it is bound in the tests alone; its pieces are bound in their own modules' sidecars."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    return []
