"""The vLLM adapter; `Adapter` and `Epoch` load on first use, so the recorder runs inside vLLM on the standard library."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapter import Adapter, Epoch

__all__ = ["Adapter", "Epoch"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import adapter

        return getattr(adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
