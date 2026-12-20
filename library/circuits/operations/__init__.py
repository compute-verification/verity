"""operations: one Definition per operation a model asks for, its statics the hardware's choices (`catalog` loads them)."""
from verity.circuits.defs import catalog_package
from verity.circuits.ops.boolean.versions import catalog_loader

__all__: list[str] = []

catalog_package(__name__)


def _load() -> list[str]:
    from operations import catalog

    return catalog.load()


def _families() -> tuple:
    import re

    from operations.math.words import boolean_families
    from operations.on_bits import families
    from operations.reference import gather_on_bits

    return (*families(), *boolean_families(),
            (re.compile(r"^ReferenceGather(Bf16|F32)x(\d+)_v1$"), lambda m: gather_on_bits(m[1].lower(), int(m[2]))))


catalog_loader(_load, _families)
