"""operations: one Definition per operation a model asks for, its statics the hardware's choices (`catalog` loads them)."""
from verity.circuits.defs import catalog_package
from verity.circuits.ops.boolean.versions import catalog_loader

__all__: list[str] = []

catalog_package(__name__)


def _load() -> list[str]:
    from operations import catalog

    return catalog.load()


def _families() -> tuple:
    from operations.math.words import boolean_families

    return boolean_families()


catalog_loader(_load, _families)
