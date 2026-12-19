"""Every module of `operations`, imported, so each registers its Definitions."""
from __future__ import annotations

import importlib
import pkgutil

import operations


def load() -> list[str]:
    """The modules imported, by name."""
    names = [m.name for m in pkgutil.walk_packages(operations.__path__, "operations.") if m.name != __name__]
    for name in names:
        importlib.import_module(name)
    return names
