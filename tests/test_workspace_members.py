"""The uv workspace resolves: no member sits below another project's pyproject.toml, and every workspace source names a member."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: non-root pyproject.toml files above a member, which hold only members that name no workspace source: uv takes the
#: nearest pyproject.toml above a member as its project, so a member below one of these can't resolve `{ workspace = true }`.
#: This list only shrinks.
ALLOWED = {
    "tests/verity",
    "tests/verity/circuits",
    "tests/verity/commitments",
    "tests/verity/protocols",
    "tests/verity/protocols/accounting/compute/pouw/verifier",
    "tests/verity/protocols/accounting/memory/pous",
    "tests/verity/protocols/accounting/memory/pous/verifier",
    "tests/verity/protocols/proof/spot/verifier",
}


def _pyproject(path: str) -> dict:
    return tomllib.loads((ROOT / path / "pyproject.toml").read_text())


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _members() -> list[str]:
    return [m.strip("/") for m in _pyproject(".")["tool"]["uv"]["workspace"]["members"]]


def _workspace_sources(data: dict) -> list[str]:
    sources = data.get("tool", {}).get("uv", {}).get("sources", {})
    return sorted(n for n, s in sources.items() if isinstance(s, dict) and s.get("workspace") is True)


def _above(member: str) -> list[str]:
    return [p.as_posix() for p in Path(member).parents if p != Path(".") and (ROOT / p / "pyproject.toml").is_file()]


def test_no_member_has_a_project_above_it_but_the_root():
    found = {(a, m) for m in _members() for a in _above(m)}
    new = sorted((a, m) for a, m in found if a not in ALLOWED)
    assert not new, ("uv takes the nearest pyproject.toml above a workspace member as its project, so the member's "
                     "`{ workspace = true }` sources stop resolving and `uv sync` fails to build it. Move each suite below "
                     "to a sibling directory of the member, never its ancestor:\n"
                     + "\n".join(f"    {a}/pyproject.toml is above the member {m}" for a, m in new))
    held = sorted((a, m, s) for a, m in found for s in _workspace_sources(_pyproject(m)))
    assert not held, ("a member below a non-root pyproject.toml can't name a workspace source: drop the source (the root's "
                      "[tool.uv.sources] already names every member) or move the pyproject.toml above it:\n"
                      + "\n".join(f"    {m} names {s}, below {a}/pyproject.toml" for a, m, s in held))
    stale = sorted(ALLOWED - {a for a, _ in found})
    assert not stale, f"ALLOWED in tests/test_workspace_members.py lists what is above no member; delete: {stale}"


def test_every_workspace_source_names_a_member():
    provided = {_pyproject(m).get("project", {}).get("name") for m in [".", *_members()]}
    norm = {_norm(n) for n in provided if n}
    missing = sorted((m, s) for m in [".", *_members()] for s in _workspace_sources(_pyproject(m))
                     if _norm(s) not in norm)
    assert not missing, ("a `{ workspace = true }` source names a package no workspace member provides: add its directory to "
                         "the root's [tool.uv.workspace] members, or drop the source:\n"
                         + "\n".join(f"    {m}/pyproject.toml: {s}" for m, s in missing))
