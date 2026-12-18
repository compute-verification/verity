"""The package's layout: imports point one way, the engine is imported only at the edge, no part of a configuration has
a default, and no code but the data modules spells a model, card, architecture or build."""

from __future__ import annotations

import ast
import dataclasses
import sys
import tomllib
import typing
from pathlib import Path

import pytest

import verity_vllm2
from verity_vllm2 import configuration as C
from verity_vllm2.model.architectures import ARCHITECTURES

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = Path(verity_vllm2.__file__).resolve().parent
NAME = "verity_vllm2"

# Each module's place in the import order: a module imports only modules of its own place or an earlier one.
ORDER = (
    ("errors",),
    ("configuration",),
    ("advice",),
    ("store",),
    ("model",),
    ("kernels",),
    ("compiler",),
    ("replay.align", "replay.values"),
    ("recorder", "replay.engine", "replay.observe"),
    ("adapter", ""),
)
EDGE = ("recorder", "replay.engine", "replay.observe")
RECORDER_LOADS = ("errors", "configuration", "advice", "store", "recorder")
ENGINE = {"vllm", "torch"}
OTHERS = {"verity", "op_circuits", "numpy"}
DATA = {"model/architectures.py", "kernels/dispatch.py", "kernels/single.py", "recorder/hooks.py"}


def modules() -> dict[str, Path]:
    out = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        out[".".join(parts)] = path
    return out


def within(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(p + ".") or (p == "" and module == "") for p in prefixes)


def place(module: str) -> int:
    best = None
    for i, row in enumerate(ORDER):
        for p in row:
            if within(module, (p,)) and (best is None or len(p) > len(best[1])):
                best = (i, p)
    assert best is not None, f"{module or NAME} has no place in test_layout.ORDER"
    return best[0]


def imports(module: str, path: Path) -> list[str]:
    """Every module ``path`` imports, at load, in a function or for type checking, absolute."""
    package = module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    package = [p for p in package if p]
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                out.append(node.module or "")
                continue
            base = [NAME, *package[:len(package) - node.level + 1]]
            target = ".".join(base + ([node.module] if node.module else []))
            out += [target] if node.module else [f"{target}.{a.name}" for a in node.names]
    return out


def internal(target: str) -> str | None:
    """The package module ``target`` names, or None for a module outside the package."""
    if target != NAME and not target.startswith(NAME + "."):
        return None
    names = modules()
    parts = target.split(".")[1:]
    while parts and ".".join(parts) not in names:
        parts.pop()
    return ".".join(parts)


@pytest.mark.parametrize("module", sorted(modules()))
def test_imports_point_one_way(module: str) -> None:
    path = modules()[module]
    for target in imports(module, path):
        inner = internal(target)
        top = target.split(".")[0]
        if inner is not None:
            assert place(inner) <= place(module), f"{path.relative_to(ROOT)} imports {target}, later in the order"
            if within(module, ("recorder",)):
                assert within(inner, RECORDER_LOADS), f"{path.relative_to(ROOT)} imports {target}: the recorder runs in " \
                                                      "every vLLM process and imports only errors, configuration and advice"
        elif top in sys.stdlib_module_names:
            continue
        elif top in ENGINE:
            assert within(module, EDGE), f"{path.relative_to(ROOT)} imports {top}: only the recorder, replay.engine and " \
                                         "replay.observe touch an engine"
        else:
            assert top in OTHERS and not within(module, ("recorder",)), \
                f"{path.relative_to(ROOT)} imports {target}: outside the standard library the package imports only " \
                f"{', '.join(sorted(OTHERS | ENGINE))}, and the recorder only the engine's"


def test_no_old_package_or_benchmarks() -> None:
    for module, path in modules().items():
        for target in imports(module, path):
            assert target.split(".")[0] not in {"verity_vllm", "verity_torch", "benchmarks"}, \
                f"{path.relative_to(ROOT)} imports {target}"


def parts_of(cls: type) -> list[type]:
    """``cls`` and every dataclass its fields hold, through unions."""
    out, todo = [], [cls]
    while todo:
        c = todo.pop()
        if c in out:
            continue
        out.append(c)
        for hint in typing.get_type_hints(c).values():
            todo += [a for a in (typing.get_args(hint) or (hint,)) if dataclasses.is_dataclass(a)]
    return out


def test_no_part_of_a_configuration_has_a_default() -> None:
    held = parts_of(C.Configuration)
    assert {C.Configuration, C.Card, C.Checkpoint, C.Build, C.Drafting} <= set(held)
    for cls in held:
        for f in dataclasses.fields(cls):
            assert f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING, \
                f"{cls.__name__}.{f.name} has a default"


def names() -> set[str]:
    """What no code but the data modules may spell: every card's SKU, short name, architecture and driver names, each
    supported configuration's checkpoint and build, and every architecture's model type and vLLM class."""
    out: set[str] = set()
    for sheet in (ROOT / "calibration/hardware/cards").glob("*.toml"):
        card = tomllib.loads(sheet.read_text())
        if card.get("kind") == "gpu":
            out |= {card["sku"], card["short"], card["arch"], *(d["value"] for d in card["driver"])}
    for entry in tomllib.loads(C.SUPPORTED.read_text()).values():
        out |= {entry["checkpoint"]["repo"], entry["build"]["vllm"], entry["build"]["vllm"][:9]}
    for arch in ARCHITECTURES.values():
        out |= {arch.model_type, arch.vllm_class}
    return out


def literals(tree: ast.AST) -> list[str]:
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docstrings]


def test_no_names_outside_the_data_modules() -> None:
    spelled = names()
    assert spelled
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.relative_to(PACKAGE).as_posix() in DATA:
            continue
        for text in literals(ast.parse(path.read_text())):
            found = sorted(n for n in spelled if n in text)
            assert not found, f"{path.relative_to(ROOT)} spells {', '.join(found)}: such names are data " \
                              f"({', '.join(sorted(DATA))})"
