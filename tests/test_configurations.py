"""The committed configurations' hashes (`tools/verity/cli/verity_cli/configurations.toml`): a line for each `.toml` file of
`benchmarks/runs/` but its `metrics.toml` (a configuration `verity run PATH` runs), and none for another file, each the hash `verity config hash`
prints of it. A spec's configuration (`verity/config/v1`) is checked against its spec's parties and entries as pinned
here (a spec that is no list has no entry), so no Lean is built."""
from __future__ import annotations

import tomllib
from pathlib import Path

from verity import build as K
from verity_cli import run as R

ROOT = Path(__file__).resolve().parents[1]
HASHES = ROOT / "tools" / "verity" / "cli" / "verity_cli" / "configurations.toml"
LISTS = {"verity/remote/v1": {"verifier": "auditor", "prover": "developer"},
         "verity/onsite/v1": {"verifier": "auditor", "prover": "developer", "network": "auditor", "memory": "auditor"},
         "verity/pous/p2/v4/setup": {"prover": "developer", "verifier": "auditor"},
         "adaptive(verity/pouw/pearl-plus/v1)": {"prover": "developer", "verifier": "auditor"},
         "adaptive(verity/registration/log/v1)": {"prover": "developer", "verifier": "auditor"}}
ENTRIES = {"verity/remote/v1": ("verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"),
           "verity/onsite/v1": ("verity/certifier/v0", "verity/inference-only/v0", "verity/pous/p2/v4/run",
                                "verity/pouw/pearl-plus/v1", "verity/remote-bandwidth/p2/v0", "verity/sampled-proofs/v1",
                                "verity/wipe/v0"),
           "verity/pous/p2/v4/setup": (), "adaptive(verity/pouw/pearl-plus/v1)": (),
           "adaptive(verity/registration/log/v1)": ()}


def test_each_run_configuration_has_its_hash_and_nothing_else_does(monkeypatch):
    monkeypatch.setattr(R, "list_parties", LISTS.__getitem__)
    monkeypatch.setattr(R, "list_entries", ENTRIES.__getitem__)
    listed = tomllib.loads(HASHES.read_text())
    found = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("benchmarks/runs/*.toml") if p.name != "metrics.toml")
    assert sorted(listed) == found, f"{HASHES.relative_to(ROOT)} lists {sorted(listed)}, the configurations are {found}"
    reg = R.registry()
    got = {p: K.digest(R.load(ROOT / p, reg)) for p in found}
    wrong = {p: h for p, h in got.items() if h != listed[p]}
    assert not wrong, (f"set each line of {HASHES.relative_to(ROOT)} to what `verity config hash PATH` prints: "
                       + ", ".join(f'"{p}" = "{h}"' for p, h in wrong.items()))
