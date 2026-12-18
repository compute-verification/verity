"""The one module through which the tests reach the evidence store (the `research data` CLI, `research.store`).

    fetch(artifact_id) -> Path    materialise an artifact's payload (tree dir or file) and return its local path
    reachable() -> bool           the CLI answers here and a remote is configured; the store-backed tests skip on False

Transport: the CLI (`python -m research.cli data ...`) in a subprocess, with the installed `research` package's directory (or
`$RESEARCH_SRC`) on PYTHONPATH.  Inside a `research run --custody-r2` job on a machine with no store config of its own (a pod), the
CLI subprocess's environment gets the run's custody key (`<root>/requests/<run id>/custody/` store.toml + cred.json); the key goes
into that environment only, never onto disk or into a log.  `tools/check/check.py` drops `RESEARCH_*` from its steps, so a recorded
check passes the custody dir as `$CHECK_STORE_CUSTODY` instead, and sets VERITY_STORE_REQUIRED=1, under which the tests fail on the
store's real error instead of skipping.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ART_RE = re.compile(r"\bart:[0-9a-f]{64}\b")
SNAPSHOT_KIND = "dataset-snapshot/v1"


class StoreUnavailable(RuntimeError):
    """The store cannot be reached from here (package missing, no store root, CLI failure)."""


def _research_src() -> Path | None:
    """`$RESEARCH_SRC` when it holds `research.store`, else where the installed `research` distribution's package lives (a
    workspace sync installs it; a checkout without it has none and the store tests skip)."""
    cand = os.environ.get("RESEARCH_SRC")
    if cand and (Path(cand) / "research" / "store").is_dir():
        return Path(cand)
    spec = importlib.util.find_spec("research")
    for loc in (spec.submodule_search_locations or []) if spec else []:
        if (Path(loc) / "store").is_dir():
            return Path(loc).parent
    return None


def _custody_dir() -> Path | None:
    """The custody dir of the `research run` job this process runs in (`<root>/requests/<run id>/custody/`, beside `<root>/runs/<run id>/`)
    when it holds a key and no store config is set here; else None.  Inside `check.py`'s steps, `$CHECK_STORE_CUSTODY` names it."""
    if os.environ.get("RESEARCH_STORE_CONFIG") or (Path.home() / ".research" / "store.toml").is_file():
        return None
    run_dir, run_id = os.environ.get("RESEARCH_RUN_DIR"), os.environ.get("RESEARCH_RUN_ID")
    if os.environ.get("CHECK_STORE_CUSTODY"):
        d = Path(os.environ["CHECK_STORE_CUSTODY"])
    elif run_dir and run_id:
        d = Path(run_dir).resolve().parent.parent / "requests" / run_id / "custody"
    else:
        return None
    return d if (d / "store.toml").is_file() and (d / "cred.json").is_file() else None


def _env() -> dict[str, str]:
    env = dict(os.environ)
    src = _research_src()
    if src is not None:
        env["PYTHONPATH"] = str(src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    custody = _custody_dir()
    if custody is not None:
        cred = json.loads((custody / "cred.json").read_text())
        env["RESEARCH_STORE_CONFIG"] = str(custody / "store.toml")
        env.update({k: cred[k] for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN") if cred.get(k)})
    return env


def _cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """`python -m research.cli data <args>`, with the `research` package `_research_src` finds."""
    if _research_src() is None:
        raise StoreUnavailable("no `research` package with `research.store` here: sync the workspace or set $RESEARCH_SRC")
    argv = [sys.executable, "-m", "research.cli", "data", *args]
    p = subprocess.run(argv, env=_env(), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise StoreUnavailable(f"{' '.join(argv[-len(args) - 1:])} failed rc={p.returncode}: {p.stderr.strip()[-2000:]}")
    return p


#: an id no artifact has: `where` on it names the remote it looked on, or says none is configured
_NO_ART = "art:" + "0" * 64
NO_REMOTE = "no remote configured"
#: `select`'s refusal on a store with no index and an empty catalog: the CLI answered, there is just nothing to select from
NO_INDEX = "no index to select from"


def reachable(*, need_remote: bool = True) -> bool:
    """True iff the store CLI answers here and (with `need_remote`) a remote is configured; always True under VERITY_STORE_REQUIRED=1
    (a recorded check: the store-backed tests fail on the real error rather than skip).  Never raises."""
    if os.environ.get("VERITY_STORE_REQUIRED") == "1":
        return True
    try:
        p = _cli("select", "--kind", SNAPSHOT_KIND, "--ids", check=False)
        if p.returncode != 0 and NO_INDEX not in p.stderr:
            return False
        return not need_remote or NO_REMOTE not in _cli("where", _NO_ART, check=False).stderr
    except StoreUnavailable:
        return False


def fetch(artifact_id: str, to: Path | None = None, *, paths: Sequence[str] = ()) -> Path:
    """Materialise `artifact_id`'s payload (tree -> a directory, file -> the file) and return its path (the store's cache unless `to`).
    With `paths`, only the files of a tree artifact that match one of these globs (the CLI's `--path`), in the artifact's own layout."""
    if not ART_RE.fullmatch(artifact_id):
        raise ValueError(f"not an artifact id: {artifact_id!r}")
    args = ["fetch", artifact_id] + (["--to", str(to)] if to else [])
    for glob in paths:
        args += ["--path", glob]
    p = _cli(*args)
    path = p.stdout.strip().splitlines()[-1].strip() if p.stdout.strip() else ""
    if not path or not Path(path).exists():
        raise StoreUnavailable(f"fetch {artifact_id}: no path printed (stdout={p.stdout!r}, stderr={p.stderr.strip()[-500:]!r})")
    return Path(path)
