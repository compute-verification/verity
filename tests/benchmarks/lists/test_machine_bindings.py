"""The lists benchmark's split of a run's bindings by machine (`benchmarks/lists/run.py`'s `machine_bindings`), from
hand-written bindings of each list that run every machine here: each machine's dry run binds all it needs, every
machine states the same configuration, and none names a file of a party placed elsewhere. No Lean is built and no
party runs: a stand-in answers the lists' parties and entries."""
from __future__ import annotations

import importlib.util
import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from verity import build as K
from verity.runtime import deployment as deploy
from verity_cli import run as R

ROOT = Path(__file__).resolve().parents[3]


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


L = _module("lists_run", ROOT / "benchmarks" / "lists" / "run.py")
PARTIES = {L.REMOTE: {"verifier": "auditor", "prover": "developer"},
           L.ONSITE: {"verifier": "auditor", "prover": "developer", "network": "auditor", "memory": "auditor"}}
ENTRIES = {L.REMOTE: ["verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"],
           L.ONSITE: ["verity/certifier/v0", "verity/inference-only/v0", "verity/pous/p2/v4/run",
                      "verity/pouw/pearl-plus/v1", "verity/remote-bandwidth/p2/v0", "verity/sampled-proofs/v1",
                      "verity/wipe/v0"]}

REMOTE_HERE = """params = "params.json"
path = ["lists"]

[party.verifier]
device = "run:capabilities"
data = "device-verifier.json"
state = "verifier"

[party.prover]
device = "run:capabilities"
data = "device-prover.json"

[party.prover.subparties.prover-work]
address = "127.0.0.1:0"
runs = [[1, 1]]
device = "verity_cli.pearl_plus:capabilities"
data = "pearl_device.json"

[party.prover.subparties.prover-spot]
address = "127.0.0.1:0"
runs = [[1, 2]]
"""

ONSITE_HERE = """params = "params.json"
path = ["lists"]

[party.verifier]
device = "run:capabilities"
data = "device-verifier.json"
state = "verifier"

[party.prover]
device = "run:capabilities"
data = "device-prover.json"

[party.prover.subparties.prover-work]
address = "127.0.0.1:0"
runs = [[2, 3]]
device = "verity_cli.pearl_plus:capabilities"
data = "pearl_device.json"

[party.prover.subparties.prover-space]
address = "127.0.0.1:0"
runs = [[2, 2]]
device = "period_device:device"
data = "memory/prover-space.json"

[party.network]
device = "run:capabilities"
data = "device-network.json"

[party.memory]
device = "loop_device:device"
data = "memory/memory/device.toml"

[party.memory.subparties.memory-space]
address = "127.0.0.1:0"
runs = [[2, 2]]
device = "loop_device:device"
data = "memory/memory-space/device.toml"
"""


@pytest.fixture(autouse=True)
def stand_in_spec(monkeypatch):
    monkeypatch.setattr(R, "list_parties", lambda id: PARTIES[id])
    monkeypatch.setattr(R, "list_entries", lambda id: ENTRIES[id])


def files(bound: dict) -> dict[Path, str]:
    """Each file a list's bindings name for a party or its subparty, but its keys, with that party."""
    out = {}
    for p, t in bound["party"].items():
        for f in [t[k] for k in ("data", "state") if k in t] + [s["data"] for s in t.get("subparties", {}).values()
                                                                 if "data" in s]:
            out[Path(f).resolve()] = p
    return out


@pytest.mark.parametrize(("id", "here"), [(L.REMOTE, REMOTE_HERE), (L.ONSITE, ONSITE_HERE)])
def test_each_machine_binds_its_own_parties_alone_and_every_machine_states_one_configuration(id, here, tmp_path,
                                                                                             capsys):
    (tmp_path / "params.json").write_text(json.dumps({"params": [{}] * len(ENTRIES[id])}))
    (f := tmp_path / "bindings.toml").write_text(here)
    at = deploy.placed(K.parse(L.CONFIGS[id].read_text()))
    owner = {g: at[p] for g, p in files(deploy.bindings(f, K.parse(L.CONFIGS[id].read_text()))).items()}
    each = L.machine_bindings(L.CONFIGS[id], f, tmp_path / "machines")
    assert sorted(each) == sorted(set(at.values()))
    stated = {}
    for m, (config, bindings) in each.items():
        capsys.readouterr()
        assert R.run_main([str(config), "--dry-run", "--on", m, "--bindings", str(bindings)]) == 0
        dry = [json.loads(x[4:]) for x in capsys.readouterr().out.splitlines() if x.startswith("DRY ")]
        assert [d["unbound"] for d in dry] == [[]]
        cfg = K.parse(config.read_text())
        bound = deploy.bindings(bindings, cfg)
        roles = deploy.roles(cfg, bound)
        keys = {r: deploy.key(bound, r, x["party"]) for r, x in roles.items()}
        stated[m] = R.list_config(cfg, bound, roles, keys)
        assert all(owner[g] == m for g in files(bound))
        for p, t in bound["party"].items():
            if at[p] != m:
                assert not {"device", "data", "state"} & set(t)
                assert all(set(s) == {"address", "runs", "key"} for s in t.get("subparties", {}).values())
        for r, x in roles.items():
            assert Path(keys[r]).resolve().is_relative_to(config.parent.resolve())
            assert (R.RunKey(Path(keys[r])).key is None) == (x["machine"] != m)
    first = next(iter(stated.values()))
    assert all(s == first for s in stated.values())
    ports = [int(p["address"].rpartition(":")[2]) for p in first["party"]]
    assert 0 not in ports and len(set(ports)) == len(ports)


def test_a_file_bound_for_parties_on_two_machines_is_refused(tmp_path):
    (f := tmp_path / "bindings.toml").write_text(REMOTE_HERE.replace("device-prover.json", "device-verifier.json"))
    with pytest.raises(RuntimeError, match="device-verifier.json for parties on auditor-remote and prover-node"):
        L.machine_bindings(L.CONFIGS[L.REMOTE], f, tmp_path / "machines")


def test_once_a_machines_run_fails_the_others_are_stopped():
    children = {"failed": subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"], start_new_session=True),
                "dialing": subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                            stdin=subprocess.PIPE, start_new_session=True)}
    assert L.waited(children) == {"failed": 3, "dialing": -signal.SIGTERM}
    children["dialing"].stdin.close()


def test_every_machines_exit_code_is_reported_where_none_fails():
    children = {m: subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True) for m in ("a", "b", "c")}
    assert L.waited(children) == dict.fromkeys(("a", "b", "c"), 0)
