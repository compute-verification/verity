"""Every refusal the package raises names one of the closed list of reasons."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args

import pytest

import verity_vllm
from verity_vllm.errors import REASONS, Reason, Refused

PACKAGE = Path(verity_vllm.__file__).resolve().parent


def raised() -> list[tuple[Path, int, ast.expr | None]]:
    """Each construction of `Refused` in the package, with its reason argument."""
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and (getattr(node.func, "id", None) == "Refused"
                                               or getattr(node.func, "attr", None) == "Refused"):
                reason = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "reason"), None)
                out.append((path, node.lineno, reason))
    return out


def test_the_reasons_are_one_list() -> None:
    assert list(get_args(Reason)) == list(REASONS)
    assert all(isinstance(m, str) and m for m in REASONS.values())


def test_every_refusal_names_a_listed_reason() -> None:
    found = raised()
    assert found
    for path, line, reason in found:
        where = f"{path.relative_to(PACKAGE.parents[2])}:{line}"
        assert isinstance(reason, ast.Constant) and isinstance(reason.value, str), f"{where}: a reason spelled as a literal"
        assert reason.value in REASONS, f"{where}: {reason.value!r} is not in errors.REASONS"


def test_an_unlisted_reason_is_no_refusal() -> None:
    with pytest.raises(ValueError):
        Refused("not-a-reason", "x")  # type: ignore[arg-type]
    e = Refused("kernel-missing", "linear at fp8")
    assert (e.reason, e.detail, str(e)) == ("kernel-missing", "linear at fp8", "kernel-missing: linear at fp8")
