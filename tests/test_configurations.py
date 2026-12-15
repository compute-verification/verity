"""Check the pinned configuration hashes using the CLI host fixture for list parties and entries."""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from verity import build as K
from verity_cli import run as R

ROOT = Path(__file__).resolve().parents[1]
HASHES = ROOT / "tools" / "verity" / "cli" / "verity_cli" / "configurations.toml"


def test_each_run_configuration_has_its_hash_and_nothing_else_does(monkeypatch):
    host = ROOT / "tests/tools/verity/cli/list_host.py"
    monkeypatch.setattr(R, "list_host", lambda: (sys.executable, str(host)))
    listed = tomllib.loads(HASHES.read_text())
    found = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("benchmarks/runs/*.toml") if p.name != "metrics.toml")
    assert sorted(listed) == found, f"{HASHES.relative_to(ROOT)} lists {sorted(listed)}, the configurations are {found}"
    reg = R.registry()
    got = {p: K.digest(R.load(ROOT / p, reg)) for p in found}
    wrong = {p: h for p, h in got.items() if h != listed[p]}
    assert not wrong, (f"set each line of {HASHES.relative_to(ROOT)} to what `verity config hash PATH` prints: "
                       + ", ".join(f'"{p}" = "{h}"' for p, h in wrong.items()))
