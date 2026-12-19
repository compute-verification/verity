"""Every module of `operations`, imported, so each registers its Definitions."""
from __future__ import annotations

import importlib
import pkgutil

import operations


def load() -> list[str]:
    """Imports every module; the ones that failed, each with its error."""
    errors = []
    for m in pkgutil.walk_packages(operations.__path__, "operations."):
        if m.name == __name__:
            continue
        try:
            importlib.import_module(m.name)
        except Exception as e:  # noqa: BLE001  (named, so a lookup that misses a Definition says which module didn't load)
            errors.append(f"{m.name}: {type(e).__name__}: {e}")
    return errors
