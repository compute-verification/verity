"""The workloads table: the row workloads ``workloads/`` holds (``WORKLOADS``), each stored file a fixture in the evidence store
that the tree keeps by its name, its digest (``workloads/SHA256SUMS``) and its art id (``artifacts.json``).  Every reader takes a
workload through :func:`workload_file`, which fetches it by that id and checks the digest; a row id finds its file through
:func:`row_file`, which also reads the directories ``$VERITY_WORKLOADS`` names."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from verity_vllm.base import settings
from verity_vllm.models.engine_pin import ROOT
from verity_vllm.base.options import UsageError

WORKLOADS = ROOT / "workloads"
#: The repository root: its ``artifacts.json`` registers each stored workload file by its art id.
REPO = ROOT.parent.parent
#: A workload directory's digests, ``<sha256>  <name>`` a line (``sha256sum``'s format): each file it lists is a fixture in the
#: evidence store, gitignored here, and every reader takes it through :func:`workload_file`.
DIGESTS = "SHA256SUMS"


def stored_workloads(d: Path = WORKLOADS) -> dict[str, str]:
    """{file name: SHA-256} of the workloads the directory ``d`` keeps in the store (its ``SHA256SUMS``); {} without one."""
    p = Path(d) / DIGESTS
    if not p.is_file():
        return {}
    pairs = [line.split(None, 1) for line in p.read_text().splitlines() if line.strip()]
    return {name.strip().lstrip("*"): h for h, name in pairs}


def _fetch(paths: list[Path]) -> None:
    """Fetch ``paths`` with ``research data fetch-fixtures`` in the repository holding each (the nearest ancestor with a registry),
    by that tree's own ``research``."""
    by_repo: dict[Path, list[Path]] = {}
    for p in paths:
        repo = next((d for d in p.resolve().parents if (d / "artifacts.json").is_file()), REPO)
        by_repo.setdefault(repo, []).append(p)
    for repo, ps in by_repo.items():
        rels = [os.path.relpath(p.resolve(), repo) for p in ps]
        env = settings.environ()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo / "tools" / "research" / "src"), env.get("PYTHONPATH")]))
        # absolute: fetch-fixtures reads a relative PATH from its working directory, not from --repo
        r = subprocess.run([sys.executable, "-m", "research", "data", "fetch-fixtures", "--repo", str(repo), "--json",
                            *(str(p.resolve()) for p in ps)], capture_output=True, text=True, env=env)
        if missing := [rel for p, rel in zip(ps, rels) if not p.is_file()]:
            raise RuntimeError(f"{', '.join(missing)}: stored workloads, not here, and `research data fetch-fixtures` could not fetch "
                               f"them (rc {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}); fetch them where the evidence store "
                               "is reachable, or name the store's public half with $RESEARCH_PUBLIC_URL")


def workload_file(path: str | Path) -> Path:
    """``path``, made present and checked when its directory's ``SHA256SUMS`` lists it: an absent file is fetched by the art id
    ``artifacts.json`` gives its path (``research data fetch-fixtures``), and a file whose SHA-256 is not the listed one is
    refused.  A file its directory doesn't list is returned as it is."""
    p = Path(path)
    want = stored_workloads(p.parent).get(p.name)
    if want is None:
        return p
    if not p.is_file():
        _fetch([p])
    if (got := hashlib.sha256(p.read_bytes()).hexdigest()) != want:
        raise RuntimeError(f"{p}: SHA-256 {got} is not the {want} its {DIGESTS} lists: a changed workload is a new fixture "
                           "(`research data put --kind fixture/v1 --file PATH --preserve`, its id in artifacts.json, "
                           f"its digest in {DIGESTS}); `research data fetch-fixtures PATH` restores the stored one")
    return p


def workload_arg(s: str) -> str:
    """The ``type`` of an option naming a workload file: ``s`` as given, its file made present and checked (:func:`workload_file`;
    its refusal a :class:`UsageError`)."""
    try:
        workload_file(s)
    except RuntimeError as e:
        raise UsageError(str(e)) from e
    return s


def workload_files(d: Path = WORKLOADS) -> list[Path]:
    """Every workload of the directory ``d``, its stored ones (``SHA256SUMS``) and any other ``*.json`` in it, each through
    :func:`workload_file`; the absent stored ones are fetched in one call."""
    names = sorted({*stored_workloads(d), *(p.name for p in Path(d).glob("*.json"))})
    if absent := [p for n in names if not (p := Path(d) / n).is_file()]:
        _fetch(absent)
    return [workload_file(Path(d) / n) for n in names]


def row_file(row: str) -> Path:
    """Row id ``row``'s file: ``<dir>/<row>.json`` in ``WORKLOADS`` or in a directory ``$VERITY_WORKLOADS`` names (rows that live
    outside the integration, which it finds only there), else ``WORKLOADS/<row>.json``; a stored one is fetched and checked
    (:func:`workload_file`).  A row id with a file in two is refused."""
    dirs = (WORKLOADS, *map(Path, settings.VERITY_WORKLOADS))
    found = list(dict.fromkeys(p.resolve() for d in dirs if (p := d / f"{row}.json").is_file() or p.name in stored_workloads(d)))
    if len(found) > 1:
        raise UsageError(f"row {row} has a file in more than one of workloads/ and $VERITY_WORKLOADS: {', '.join(map(str, found))}")
    return workload_file(found[0]) if found else WORKLOADS / f"{row}.json"


def row_path(row: str) -> str:
    """:func:`row_file` from ``ROOT``, where a row's Build, Match and Commit run: ``workloads/<row>.json`` for a row of the
    integration's own."""
    return os.path.relpath(row_file(row), ROOT)
