"""operations: one Definition per operation a model asks for, its statics the hardware's choices (`catalog` loads them)."""
from verity.circuits.defs import catalog_package

__all__: list[str] = []

catalog_package(__name__)
