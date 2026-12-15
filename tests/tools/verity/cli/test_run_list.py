"""`verity config` and `verity run` on a list's configuration (`verity/config/v1`, `verity.build.check_list`): the
committed files check and hash, their parties read from the list's spec through a stand-in for `product spec`
(`list_host.py`), each refusal by name, `config new` of a list, the dry run's plan, the bindings' refusals, and a run
refused before any party starts; and on the configuration of a spec that is no list (PoUS's setup, Pearl+'s run
before serving, registration), whose parameters are its own. No Lean is built and no party runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from verity import build as K
from verity.channel import Refused
from verity.runtime import deployment as deploy
from verity.runtime.transcript import PartyLog
from verity_cli import run as R

ROOT = Path(__file__).resolve().parents[4]
REMOTE = ROOT / "benchmarks" / "runs" / "remote_list.toml"
ONSITE = ROOT / "benchmarks" / "runs" / "onsite_list.toml"
SETUP = ROOT / "benchmarks" / "runs" / "pous_setup.toml"
BEFORE = ROOT / "benchmarks" / "runs" / "pearl_plus_before.toml"
REGISTRATION = ROOT / "benchmarks" / "runs" / "registration.toml"
REG = R.registry((Path(__file__).parent, "step0"))
#: remote's configuration of the format the table's parties run
V0 = ROOT / "benchmarks" / "runs" / "remote.toml"


@pytest.fixture(autouse=True)
def stand_in_host(monkeypatch):
    monkeypatch.setattr(R, "list_host", lambda: (sys.executable, str(Path(__file__).parent / "list_host.py")))


def remote() -> dict:
    return K.parse(REMOTE.read_text())


def refused(cfg) -> str:
    with pytest.raises(Refused) as e:
        K.check_list(cfg, R.list_parties, R.list_entries)
    return e.value.name


def test_the_lists_parties_are_their_specs():
    assert R.list_parties("verity/remote/v1") == {"verifier": "auditor", "prover": "developer"}
    assert R.list_parties("verity/onsite/v1") == {"verifier": "auditor", "prover": "developer", "network": "auditor",
                                                  "memory": "auditor"}


@pytest.mark.parametrize("path", [REMOTE, ONSITE, SETUP, BEFORE, REGISTRATION])
def test_a_lists_configuration_checks_and_hashes_without_its_addresses(path, capsys, tmp_path):
    assert R.config_main(["check", str(path)], REG) == 0
    digest = K.digest(R.load(path, REG))
    assert capsys.readouterr().out == f"ok {digest}\n"
    assert R.config_main(["hash", str(path)], REG) == 0
    assert capsys.readouterr().out == f"{digest}\n"
    moved = K.parse(path.read_text())
    moved["party"][0]["address"] = "10.0.0.9:9000"
    (f := tmp_path / "moved.toml").write_text(K.render(moved))
    assert K.digest(R.load(f, REG)) == digest


REFUSALS = {
    "unknown-key": lambda c: c.update(channel=[]),
    "missing-key": lambda c: c.pop("party"),
    "unknown-version": lambda c: c.update(format="verity/config/v9"),
    "unknown-format": lambda c: c.update(format="other/v1"),
    "type": lambda c: c.update(protocol=["verity/remote/v1"]),
    "unknown-protocol": lambda c: c.update(protocol="verity/remote/v9"),
    "unknown-party": lambda c: c["party"].append({"name": "challenger", "machine": "local", "principal": "auditor"}),
    "missing-party": lambda c: c["party"].pop(),
    "repeated-party": lambda c: c["party"].append(dict(c["party"][0])),
    "principal": lambda c: c["party"][0].update(principal="developer"),
    "address": lambda c: c["party"][0].update(address="nowhere"),
    "unknown-entry": lambda c: c.update(params={"verity/pouw/v1": {"epoch": 1}}),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_a_lists_configuration_is_refused_by_name(name):
    cfg = remote()
    REFUSALS[name](cfg)
    assert refused(cfg) == name


def test_a_lists_parameters_are_checked_in_its_order_and_hashed(tmp_path):
    cfg = remote()
    bare = K.digest(K.check_list(cfg, R.list_parties, R.list_entries))
    cfg["params"] = {"verity/sampled-proofs/v1": {"delta": 3}, "verity/inference-only/v0": {"gamma": 7},
                     "verity/pouw/pearl-plus/v1": {}}
    got = K.check_list(cfg, R.list_parties, R.list_entries)
    assert list(got["params"]) == ["verity/inference-only/v0", "verity/sampled-proofs/v1"]
    assert K.digest(got) != bare
    (f := tmp_path / "params.toml").write_text(K.render(got))
    assert K.check_list(K.parse(f.read_text()), R.list_parties, R.list_entries) == got
    cfg["params"]["verity/inference-only/v0"] = {"gamma": 8}
    assert K.digest(K.check_list(cfg, R.list_parties, R.list_entries)) != K.digest(got)


def run_params(tmp_path: Path, each: object, **more: object) -> str:
    (f := tmp_path / "params.json").write_text(json.dumps({"params": each, **more}))
    return str(f)


def test_the_runs_parameters_are_the_configurations_and_the_bindings_for_each_entry(tmp_path):
    cfg = {**remote(), "params": {"verity/inference-only/v0": {"alpha": "1/2", "gamma": 7},
                                  "verity/sampled-proofs/v1": {"delta": 3}}}
    got = R.list_params(cfg, run_params(tmp_path, [{"log": []}, {"coins": "c"}, {"setup": "s"}]))
    assert got == {"params": [{"alpha": "1/2", "gamma": 7, "log": []}, {"coins": "c"}, {"delta": 3, "setup": "s"}]}


@pytest.mark.parametrize(("each", "name"), [
    ([{"gamma": 9}, {}, {}], "restated"),
    ([{}, {}], "entries"),
    ({"verity/inference-only/v0": {}}, "entries"),
    (["text", {}, {}], "binding")])
def test_the_runs_parameters_are_refused_by_name(each, name, tmp_path):
    cfg = {**remote(), "params": {"verity/inference-only/v0": {"gamma": 7}}}
    with pytest.raises(Refused) as e:
        R.list_params(cfg, run_params(tmp_path, each))
    assert e.value.name == name


def test_a_spec_that_is_no_list_states_its_own_parameters_inside_its_hash(tmp_path):
    cfg = K.parse(SETUP.read_text())
    got = K.check_list(cfg, R.list_parties, R.list_entries)
    assert got["params"] == cfg["params"] and got["params"]["segments"] == 3
    (f := tmp_path / "setup.toml").write_text(K.render(got))
    assert K.check_list(K.parse(f.read_text()), R.list_parties, R.list_entries) == got
    cfg["params"]["segments"] = 4
    assert K.digest(K.check_list(cfg, R.list_parties, R.list_entries)) != K.digest(got)


def test_the_run_of_a_spec_that_is_no_list_takes_the_configurations_parameters_and_the_bindings(tmp_path):
    before = K.check_list(K.parse(BEFORE.read_text()), R.list_parties, R.list_entries)
    assert R.list_params(before, run_params(tmp_path, {})) == {"params": {"before": {"epoch": 0, "pass_index": 0}}}
    registration = K.check_list(K.parse(REGISTRATION.read_text()), R.list_parties, R.list_entries)
    assert R.list_params(registration, run_params(tmp_path, {"auditor": {"keys": []}})) == \
        {"params": {"auditor": {"keys": []}, "composite": "remote"}}
    cfg = K.parse(SETUP.read_text())
    assert R.list_params(cfg, run_params(tmp_path, {})) == {"params": cfg["params"]}
    cfg["params"].pop("segments")
    assert R.list_params(cfg, run_params(tmp_path, {"segments": 3})) == {"params": {**cfg["params"], "segments": 3}}


@pytest.mark.parametrize(("own", "name"), [([{}], "binding"), (None, "binding"), ({"segments": 3}, "restated")])
def test_the_parameters_of_a_spec_that_is_no_list_are_refused_by_name(own, name, tmp_path):
    with pytest.raises(Refused) as e:
        R.list_params(K.parse(SETUP.read_text()), run_params(tmp_path, own))
    assert e.value.name == name


def test_a_bindings_file_stating_a_statement_is_refused_by_name(tmp_path):
    with pytest.raises(Refused) as e:
        R.list_params(remote(), run_params(tmp_path, [{}, {}, {}], statement=None))
    assert e.value.name == "statement"


def test_each_check_refuses_the_others_format():
    with pytest.raises(Refused) as e:
        K.check(remote(), REG.components, REG.workloads)
    assert e.value.name == "unknown-version"
    with pytest.raises(Refused) as e:
        K.check_list(K.parse(V0.read_text()), R.list_parties)
    assert e.value.name == "unknown-version"


def test_a_lists_configuration_reads_no_table(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(R, "REGISTRY", None)
    assert R.config_main(["check", str(REMOTE)]) == 0
    assert capsys.readouterr().out == f"ok {K.digest(R.load(REMOTE))}\n"
    assert R.run_main([str(REMOTE), "--dry-run"]) == 0
    assert R.config_main(["new", "--list", "verity/remote/v1", "--out", str(tmp_path / "new.toml")]) == 0
    capsys.readouterr()
    assert R.config_main(["check", str(V0)]) == 2
    assert capsys.readouterr().out.startswith("refused no-table: ")


def test_config_new_writes_a_lists_configuration(tmp_path):
    out = tmp_path / "new.toml"
    assert R.config_main(["new", "--list", "verity/remote/v1", "--on", "box", "--out", str(out)], REG) == 0
    cfg = R.load(out, REG)
    assert cfg == {"format": K.LIST_FORMAT, "protocol": "verity/remote/v1",
                   "party": [{"name": "verifier", "machine": "box", "principal": "auditor"},
                             {"name": "prover", "machine": "box", "principal": "developer"}]}


def lines(out: str, what: str) -> list[dict]:
    return [json.loads(x[len(what) + 1:]) for x in out.splitlines() if x.startswith(what + " ")]


def bindings(tmp_path: Path, text: str) -> Path:
    (f := tmp_path / "bindings.toml").write_text(text)
    return f


FULL = """params = "params.json"
path = ["lists"]

[party.verifier]
device = "run:capabilities"
data = "device.json"

[party.prover]
device = "run:capabilities"
data = "device.json"

[party.prover.subparties.prover-work]
address = "127.0.0.1:7403"
runs = [[1, 1]]
"""


def test_the_dry_run_plans_each_party_and_names_what_is_unbound(capsys):
    assert R.run_main([str(REMOTE), "--dry-run"], REG) == 0
    out = capsys.readouterr().out
    assert lines(out, "PLAN") == [
        {"party": "verifier", "machine": "auditor-remote", "address": "127.0.0.1:7401", "device": None, "subparties": {}},
        {"party": "prover", "machine": "prover-node", "address": "127.0.0.1:7402", "device": None, "subparties": {}}]
    assert lines(out, "DRY") == [{"configuration": K.digest(R.load(REMOTE, REG)), "parties": 2,
                                  "unbound": ["params", "verifier.device", "prover.device"]}]


def test_the_dry_run_with_the_bindings_plans_each_device_and_subparty(capsys, tmp_path):
    f = bindings(tmp_path, FULL)
    assert R.run_main([str(REMOTE), "--dry-run", "--on", "prover-node", "--bindings", str(f)], REG) == 2
    out = capsys.readouterr().out
    assert lines(out, "PLAN") == [{"party": "prover", "machine": "prover-node", "address": "127.0.0.1:7402",
                                   "device": {"device": "run:capabilities", "data": str(tmp_path / "device.json")},
                                   "subparties": {"prover-work": "127.0.0.1:7403"}}]
    # a role elsewhere makes every role's key the bindings', and the bindings leave them unbound
    assert lines(out, "DRY")[0]["unbound"] == ["verifier.key", "prover.key", "prover-work.key"]


def test_the_dry_run_refuses_what_the_bindings_leave_unbound(capsys, tmp_path):
    f = bindings(tmp_path, FULL.replace('params = "params.json"\n', ""))
    assert R.run_main([str(REMOTE), "--dry-run", "--bindings", str(f)], REG) == 2
    assert "refused unbound" in capsys.readouterr().err


BAD_BINDINGS = {
    "a party the configuration lacks": "[party.challenger]\ndevice = \"m:f\"\n",
    "an unknown key": "[party.prover]\nhost = \"box\"\n",
    "a device that is no module:attr": "[party.prover]\ndevice = \"capabilities\"\n",
    "a subparty named as a party": "[party.prover.subparties.verifier]\naddress = \"127.0.0.1:1\"\nruns = [[1]]\n",
    "a subparty with no address": "[party.prover.subparties.prover-work]\nruns = [[1, 1]]\n",
    "a subparty whose runs are no places": "[party.prover.subparties.prover-work]\naddress = \"127.0.0.1:1\"\n"
                                           "runs = [1]\n",
    "a subparty's device that is no module:attr": "[party.prover.subparties.prover-work]\naddress = \"127.0.0.1:1\"\n"
                                                  "runs = [[1, 1]]\ndevice = \"capabilities\"\n",
}


@pytest.mark.parametrize("why", sorted(BAD_BINDINGS))
def test_bindings_are_refused_by_name(why, tmp_path):
    with pytest.raises(Refused) as e:
        deploy.bindings(bindings(tmp_path, BAD_BINDINGS[why]), R.load(REMOTE, REG))
    assert e.value.name == "binding"


def test_a_partys_state_binding_is_the_state_directory_of_the_role_named_after_it(tmp_path):
    f = bindings(tmp_path, FULL.replace('data = "device.json"\n', 'data = "device.json"\nstate = "kept"\n', 1))
    bound, state = deploy.bindings(f, R.load(REMOTE, REG)), tmp_path / "s"
    assert deploy.state_dir(state, bound, "verifier", "verifier") == tmp_path / "kept"
    assert deploy.state_dir(state, bound, "prover", "prover") == state / "roles" / "prover"
    assert deploy.state_dir(state, bound, "prover-work", "prover") == state / "roles" / "prover-work"


def test_a_subpartys_own_device_is_the_one_its_role_reads_and_the_others_read_their_partys(tmp_path):
    f = bindings(tmp_path, FULL + 'device = "verity_cli.pearl_plus:capabilities"\ndata = "work.json"\n')
    bound = deploy.bindings(f, R.load(REMOTE, REG))
    assert deploy.device(bound, "prover-work", "prover") == {
        "address": "127.0.0.1:7403", "runs": [[1, 1]], "data": str(tmp_path / "work.json"),
        "device": "verity_cli.pearl_plus:capabilities"}
    assert deploy.device(bound, "prover", "prover")["device"] == "run:capabilities"
    assert deploy.device(deploy.bindings(bindings(tmp_path, FULL), R.load(REMOTE, REG)), "prover-work", "prover")[
        "data"] == str(tmp_path / "device.json")


def test_a_run_with_a_party_unbound_is_refused_before_any_party_starts(capsys, tmp_path):
    f = bindings(tmp_path, FULL)
    assert R.run_main([str(REMOTE), "--on", "prover-node", "--bindings", str(f), "--state", str(tmp_path / "s")],
                      REG) == 2
    assert "refused unbound: the bindings don't bind verifier.key, prover.key, prover-work.key" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_a_list_is_one_run(capsys, tmp_path):
    f = bindings(tmp_path, FULL)
    assert R.run_main([str(REMOTE), "--here", "--periods", "2", "--bindings", str(f), "--state", str(tmp_path / "s")],
                      REG) == 2
    assert "refused periods" in capsys.readouterr().err


@pytest.mark.parametrize(("outcome", "refused", "verdict", "reason"), [
    ({"bit": True}, None, "accept", None),
    ({"run": [2, 6], "place": 6, "reason": "message 6: it is past its deadline"}, "abort", "reject",
     "message 6: it is past its deadline"),
    ({"left": ["prover"]}, "abort", "reject", "left: prover"),
    (None, "absent", "error", "absent")])
def test_the_verdict_is_the_verifiers_outcome_and_an_abort_rejects(outcome, refused, verdict, reason, tmp_path):
    summary = {"outcomes": {"verifier": {"outcome": outcome, "refused": refused}}, "run": None}
    line = R.list_verdict(R.load(REMOTE, REG), {"configuration": "c", "run": "local"}, summary, tmp_path, [])
    assert (line["verdict"], line["reason"]) == (verdict, reason)


def test_the_verdicts_components_are_each_entrys_by_its_id(tmp_path):
    log = PartyLog(R.VERIFIER, tmp_path / "roles" / R.VERIFIER / "runs" / "1" / f"{R.VERIFIER}.transcript")
    for run, bit in (([1, 0], True), ([1, 2], False), ([1, 1], True), ([], True)):
        log.append("record", "", "output", json.dumps({"run": run, "bit": bit, "reason": None}).encode())
    log.close()
    summary = {"outcomes": {"verifier": {"outcome": {"bit": True}, "refused": None}}, "run": 1}
    entries = R.list_entries("verity/remote/v1")
    line = R.list_verdict(R.load(REMOTE, REG), {"configuration": "c", "run": "local"}, summary, tmp_path, [], entries)
    assert line["components"] == {"verity/inference-only/v0": "accept", "verity/pouw/pearl-plus/v1": "accept",
                                  "verity/sampled-proofs/v1": "reject"}


def test_a_rejected_lists_reason_is_the_first_rejected_runs_after_its_entrys_id(tmp_path):
    log = PartyLog(R.VERIFIER, tmp_path / "roles" / R.VERIFIER / "runs" / "1" / f"{R.VERIFIER}.transcript")
    for run, bit, reason in (([1, 0], True, None), ([1, 2, 0], False, "inside"), ([1, 2], False, "its entry's"),
                             ([1], False, "all"), ([], False, "adaptive")):
        log.append("record", "", "output", json.dumps({"run": run, "bit": bit, "reason": reason}).encode())
    log.close()
    summary = {"outcomes": {"verifier": {"outcome": {"bit": False, "reason": "adaptive"}, "refused": "rejected"}}, "run": 1}
    entries = R.list_entries("verity/remote/v1")
    line = R.list_verdict(R.load(REMOTE, REG), {"configuration": "c", "run": "local"}, summary, tmp_path, [], entries)
    assert (line["verdict"], line["reason"]) == ("reject", "verity/sampled-proofs/v1: inside")


def test_the_commands_run_key_signs_for_the_handshake(tmp_path):
    R.run_keys(tmp_path, ["prover"])
    key = R.party_key("prover", str(tmp_path / "parties" / "prover" / "key.json"))
    public = R.RunKey(tmp_path / "public" / "prover" / "key.json")
    assert public.public_key == key.public_key
    assert R.verify_key(public.public_key, b"hello", key.sign(b"hello"))
    with pytest.raises(Refused) as e:
        public.sign(b"hello")
    assert e.value.name == "key"



def test_each_role_here_is_handed_a_socket_bound_at_its_address_and_port_0_only_where_every_role_runs_here(tmp_path):
    cfg = R.load(REMOTE, REG)
    for p in cfg["party"]:
        p["address"] = "127.0.0.1:0"
    (tmp_path / "params.json").write_text('{"params": [{}, {}, {}]}')
    bound = {"params": str(tmp_path / "params.json"), "party": {}, "path": []}
    roles = deploy.roles(cfg, bound)
    R.run_keys(tmp_path, list(roles))
    listening = R.list_listen(roles, list(roles))
    config = R.list_config(cfg, bound, roles, {r: str(tmp_path / "parties" / r / "key.json") for r in roles}, listening)
    at = {r: "{}:{}".format(*s.getsockname()[:2]) for r, s in listening.items()}
    assert {p["name"]: p["address"] for p in config["party"]} == at and len(set(at.values())) == 2
    for s in listening.values():
        s.close()
    with pytest.raises(Refused) as e:
        R.list_listen(roles, ["prover"])
    assert e.value.name == "address"
