"""What circuit-check reads of the catalog (`circuit_check.targets.HOOKS`), handed by the module that loads it, so circuit-check
names no module of the catalog's. circuit-check reads these before it imports any module with a sidecar, so this file imports
nothing at its top level: each function imports what it hands."""
from __future__ import annotations

from typing import Any


def enumerators() -> set[tuple[str, str]]:
    """The functions (module, qualified name) that list a package only to import each module listed (`cache.enumerators`)."""
    return {("operations.catalog", "load"), ("verity.circuits.ops.boolean.versions", "_load")}


def handed_packages() -> tuple[str, ...]:
    """The packages and modules whose circuits circuit-check is handed and names none of: the library and PoUW's four Pearl-C
    tile modules, whose sidecars hand their circuits as the catalog's do."""
    pouw = "verity.protocols.accounting.compute.pouw.prover.circuit"
    return ("operations", *(f"{pouw}.pearl_c_{m}" for m in ("call", "forming", "noise", "tile")))


def load_catalog() -> None:
    """Import every module of the library, the row kernels among them, which register with core."""
    from operations import catalog

    if errors := catalog.load():
        raise ImportError("; ".join(errors))


def preload() -> dict[str, Any]:
    """The library compiles no model: its fast evaluators are numpy."""
    return {}


def kernels() -> list[Any]:
    """The library's row kernels are each operation's numpy reference, held to the gate reference by its own tests: none
    brings check targets."""
    return []


def lazy_operands() -> dict[str, tuple[str, ...]]:
    """The parameters over the input budget that are operands, not a registered table, by the id of their Definition without
    statics: a matmul's weight rows, every expert's, the vocabulary's rows and the rows a gather routes."""
    return {
        "ExpertMatmul_v1": ("weight",),
        "GatherRows_v1": ("x", "x_pad"),
        "Matmul_v1": ("weight",),
        "ScaledLinear_v1": ("weight",),
        "ScaledMatmul_v1": ("weight",),
        "TokenEmbedding_v1": ("table",),
    }


def operand_probes() -> dict[str, Any]:
    """The first and last rows a lazy operand's Definition reads, as its index parameters at a function of its statics: a
    shard's first and last token, an expert count's last expert."""
    return {
        "ExpertMatmul_v1": lambda S: [{"expert": S["experts"] - 1}] if S["experts"] else [],
        "TokenEmbedding_v1": lambda S: [{"token": S["start"] or 0}, {"token": (S["start"] or 0) + S["rows"] - 1}],
    }


def row_families() -> set[str]:
    """No word Call family beyond the Definitions the package's sidecar binds."""
    return set()


def boolean_table() -> tuple[dict[str, list], dict[str, list], list[str]]:
    from verity.circuits.ops.boolean.versions import _load

    import operations  # noqa: F401  (registers the library with the Boolean-versions lookup)

    return _load()


def made_on_demand(fid: str) -> Any:
    from verity.circuits.ops.boolean.versions import made_on_demand

    import operations  # noqa: F401  (registers the library with the Boolean-versions lookup)

    return made_on_demand(fid)


def boolean_version() -> tuple[Any, type[Exception]]:
    from verity.circuits.ops.boolean.versions import NoBooleanVersion, boolean_version

    import operations  # noqa: F401  (registers the library with the Boolean-versions lookup)

    return boolean_version, NoBooleanVersion
