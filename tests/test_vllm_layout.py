"""The vLLM adapter's layout: each piece of `verity_vllm` imports only the pieces at or below it, in the order `ORDER`
(replay and check share a level; `adapter.py` and the other modules at the package's root are the top), and of the
workspace's other distributions only `ALLOWED`. Every import counts, a function's own included (AST only). The tracer
(`tracing/`, `TRACER`) is none of the pieces: it may import them all, and nothing of the package outside it imports it,
so importing `adapter.py` loads none of it."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "adapters" / "vllm" / "verity_vllm"
ORDER = (("base",), ("models",), ("dispatch",), ("recorder",), ("compiler",), ("replay", "check"))
LEVEL = {piece: i for i, pieces in enumerate(ORDER) for piece in pieces}
TOP = len(ORDER)
TRACER = "tracing"
LEVEL[TRACER] = TOP + 1
#: the workspace's distributions a piece may import: the one at the root (`serves`) reads the input datasets too
ALLOWED = {"verity", "verity_torch", "op_circuits"}
ALLOWED_AT_TOP = ALLOWED | {"input_datasets"}


def workspace() -> set[str]:
    sources = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["sources"]
    return {name.replace("-", "_") for name, s in sources.items() if s.get("workspace")} - {"verity_vllm"}


def module_of(f: Path) -> list[str]:
    parts = list(f.relative_to(PACKAGE.parent).with_suffix("").parts)
    return parts[:-1] if parts[-1] == "__init__" else parts


def level(parts: list[str]) -> int:
    return LEVEL.get(parts[1], TOP) if len(parts) > 1 else TOP


def imports(f: Path) -> list[tuple[int, str]]:
    me = module_of(f)
    out = []
    for node in ast.walk(ast.parse(f.read_bytes(), filename=str(f))):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level:
            base = me if f.name == "__init__.py" else me[:-1]
            base = base[:len(base) - node.level + 1]
            out.append((node.lineno, ".".join([*base, *([node.module] if node.module else [])])))
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append((node.lineno, node.module))
    return out


def test_each_piece_imports_only_the_pieces_at_or_below_it():
    others = workspace()
    bad = []
    for f in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        me = module_of(f)
        mine = level(me)
        for line, name in imports(f):
            parts = name.split(".")
            where = f"{f.relative_to(ROOT)}:{line} imports {name}"
            if parts[0] == "verity_vllm" and parts[1:2] == [TRACER] and mine != LEVEL[TRACER]:
                bad.append(f"{where}, the tracer: the served road reads no tracer; move what it needs to dispatch/ or models/")
            elif parts[0] == "verity_vllm" and level(parts) > mine:
                bad.append(f"{where}, a piece above its own: move the code it needs down to "
                           f"{'/'.join(ORDER[mine])} or below, or move this file up")
            elif parts[0] in others and parts[0] not in (ALLOWED_AT_TOP if mine == TOP else ALLOWED):
                bad.append(f"{where}: a piece imports only {sorted(ALLOWED)} of the workspace's distributions; "
                           f"take what it needs as an argument from the caller that holds it")
    assert not bad, "\n".join(bad)
