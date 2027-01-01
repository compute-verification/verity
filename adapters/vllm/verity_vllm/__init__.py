"""vLLM with its program (`VerityVLLM`), and the older adapter it is replacing (`Adapter`, `Epoch`). Each loads on first use, so the
older recorder runs inside vLLM on the standard library."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapter import Adapter, Epoch
    from .integration import Request, Room, VerityVLLM

__all__ = ["Adapter", "Epoch", "Request", "Room", "VerityVLLM"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from importlib import import_module

        return getattr(import_module(f"{__name__}.{'adapter' if name in ('Adapter', 'Epoch') else 'integration'}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
