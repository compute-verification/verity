"""One honest run of remote's list and one of onsite's that its Lean verifier accepts, each the lists benchmark's run
(`benchmarks/lists/run.py`: its epoch, its list built from its subprotocols' names, every party on the
runtime, on a CPU). The verifier's bit is accept, and each entry's.

About half an hour on four cores, so they run only with `VERITY_SLOW=1`. Each entry's run is accepted alone in its own
suite, and the composition difftest's list never accepts; only here do a list's entries, tied on real cases, run as
one list among its parties."""
from __future__ import annotations

import functools
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import verity_difftest as D
from verity_difftest import settings as opt

from verity.commitments.domains import POUS_P2_SETUP as SETUP
from verity.runtime import loop
from verity.runtime.runner import run

ROOT = Path(__file__).resolve().parents[3]
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]
OPT_IN = pytest.mark.skipif(opt.get("VERITY_SLOW") != "1", reason="about half an hour on four cores: VERITY_SLOW=1")


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


L = _module("lists_run", ROOT / "benchmarks" / "lists" / "run.py")
FLOCK_RUN = ROOT / "verity" / "protocols" / "proof" / "spot_flock" / "verifier" / "lean"


@pytest.fixture(scope="module")
def phase(tmp_path_factory) -> tuple:
    d = tmp_path_factory.mktemp("phase")
    try:
        return L.phase(d, d / L.VERIFIER_STATE)
    except L.TM.Missing as e:
        pytest.skip(str(e))


def _accepted(id: str, phase: tuple) -> None:
    args = L.arguments(id, phase)
    r = L.run_list(id, L.built(id), args)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    assert L.accepted(r)
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    # the entries' runs are inside the run on the statement, and an entry's own runs (Pearl+'s run of forEach(matmul) and
    # its members) record below the entry's place
    at = L.place(id)
    assert sorted((b["run"], b["bit"]) for b in bits if len(b["run"]) <= 2) == \
        [([], True), ([at], True)] + [([at, k], True) for k in range(len(args[0]))]
    assert all(b["bit"] for b in bits), bits


def test_the_run_reads_the_configuration_it_is_given_and_refuses_another_lists(tmp_path):
    cfg = L.K.parse(L.CONFIGS[L.REMOTE].read_text())
    gamma = cfg["params"][L.SC.INFERENCE_ONLY]["gamma"]
    cfg["params"][L.SC.INFERENCE_ONLY]["gamma"] = gamma + 1
    (given := tmp_path / "given.toml").write_text(L.K.render(cfg))
    assert L.configuration(L.REMOTE)[0] == L.CONFIGS[L.REMOTE]
    assert L.auditor(L.REMOTE, given)[L.SC.INFERENCE_ONLY]["gamma"] == gamma + 1
    (other := tmp_path / "other.toml").write_text(L.K.render({**cfg, "protocol": L.ONSITE}))
    with pytest.raises(RuntimeError, match="not the list 'verity/remote/v1'"):
        L.auditor(L.REMOTE, other)


def test_a_configuration_at_an_epochs_division_states_the_policys_parameters_its_case_is_made_at(tmp_path):
    made = {"alpha": [3, 7], "gamma": 12345}
    given = L.at_division(L.REMOTE, (None, None, ({"params": made},), None), tmp_path)
    assert L.auditor(L.REMOTE, given)[L.SC.INFERENCE_ONLY] == made
    assert {k: v for k, v in L.auditor(L.REMOTE, given).items() if k != L.SC.INFERENCE_ONLY} == \
        {k: v for k, v in L.auditor(L.REMOTE).items() if k != L.SC.INFERENCE_ONLY}


@pytest.mark.parametrize("argv", [["remote", "--from-division"],
                                  ["remote", "--served", "d", "--out", "o", "--from-division", "--config", "c.toml"]])
def test_the_policys_parameters_come_off_the_division_only_for_a_window_the_run_does_not_size(argv, capsys):
    with pytest.raises(SystemExit):
        L.main(argv)
    assert "--from-division" in capsys.readouterr().err


def test_spots_parameters_that_name_no_outputs_state_none_and_any_other_key_left_out_is_refused():
    """A window chained after a record it takes no value of leaves `outputs` out of SPOT's parameters, and the list
    takes it from the statement all the same."""
    takes = L.hosted(L.REMOTE).ask("takes")[L.SC.SAMPLED]
    params = {key: key for key in takes if key != "outputs"} | {"delta": "1/2"}
    (own,), said = L.taken(L.REMOTE, [L.SC.SAMPLED], [params])
    assert own == {"delta": "1/2"} and said[takes["outputs"]] == {}
    assert said == {name: key for key, name in takes.items() if key != "outputs"} | {takes["outputs"]: {}}
    with pytest.raises(RuntimeError, match="its parameters state no program, which the list takes as program"):
        L.taken(L.REMOTE, [L.SC.SAMPLED], [{k: v for k, v in params.items() if k != "program"}])


def test_spots_parameters_that_name_no_outputs_state_none_and_any_other_key_left_out_is_refused():
    """A window chained after a record it takes no value of leaves `outputs` out of SPOT's parameters, and the list
    takes it from the statement all the same."""
    takes = L.hosted(L.REMOTE).ask("takes")[L.SC.SAMPLED]
    params = {key: key for key in takes if key != "outputs"} | {"delta": "1/2"}
    (own,), said = L.taken(L.REMOTE, [L.SC.SAMPLED], [params])
    assert own == {"delta": "1/2"} and said[takes["outputs"]] == {}
    assert said == {name: key for key, name in takes.items() if key != "outputs"} | {takes["outputs"]: {}}
    with pytest.raises(RuntimeError, match="its parameters state no program, which the list takes as program"):
        L.taken(L.REMOTE, [L.SC.SAMPLED], [{k: v for k, v in params.items() if k != "program"}])


@OPT_IN
def test_remotes_list_accepts_one_honest_run(phase):
    _accepted(L.REMOTE, phase)


@OPT_IN
def test_remotes_list_accepts_the_epoch_read_back_from_its_serve_directory(phase):
    """`served` on the directory the phase wrote, in the served layout, with the verifier's kept store read from the
    state directory the run before serving left (`--served`): the store is the one the phase kept, and remote's list
    accepts."""
    d = phase[0].tmp.parents[1]
    again = L.served(d, L.kept_of(d / L.VERIFIER_STATE))
    assert again[1] == phase[1]
    _accepted(L.REMOTE, again)


@OPT_IN
def test_remotes_list_accepts_spots_entry_on_an_interleaved_window(tmp_path):
    """SPOT's entry on `two_members`' interleaved window, a template of two ranges of C's root. The policy's one
    inference block holds the window's three units, and remote's Γ is sized for the two-member window's two, so Γ here
    is remote's scaled by three over two."""
    policy = dict(L.auditor(L.REMOTE)[L.SC.INFERENCE_ONLY])
    policy["gamma"] = policy["gamma"] * 3 // 2
    try:
        epoch = L.phase(tmp_path, tmp_path / L.VERIFIER_STATE, policy, interleaved=True)
    except L.TM.Missing as e:
        pytest.skip(str(e))
    assert epoch[3][1]["public"]["proved"] == [0, 1, 2], epoch[3][1]
    _accepted(L.REMOTE, epoch)


@OPT_IN
def test_onsites_list_accepts_one_honest_run(phase):
    _accepted(L.ONSITE, phase)


@OPT_IN
def test_onsites_list_accepts_one_honest_run_by_machine(phase):
    """Only here does a role run from its own machine's bindings and state alone, dialing roles that may not listen yet,
    and only here is space's and bandwidth's ``setup`` read back from what the verifier of the setup's run, `verity
    run`'s before the list's, kept in its state."""
    d = phase[0].tmp.parents[1]
    args = L.arguments(L.ONSITE, phase, d / L.DEVICES, state=d / L.VERIFIER_STATE,
                       set_up=functools.partial(L.setup_run, d / L.SETUP, d / L.VERIFIER_STATE))
    kept = L.kept_of(d / L.VERIFIER_STATE)
    assert all(json.loads(bytes.fromhex(kept[SETUP])) == args[0][k]["setup"] for k in (2, 4))
    codes, each = L.run_by_machine(L.ONSITE, args, phase, d, devices=d / L.DEVICES)
    assert codes == dict.fromkeys(("auditor-host", "prover-node", "gate-host"), 0)
    assert each["verifier"]["outcomes"]["verifier"] == L.ACCEPT


@OPT_IN
def test_onsites_devices_store_is_the_one_pous_setups_spec_leaves_and_its_verifier_keeps_what_it_published(tmp_path):
    ML, _ = L._neighbours()
    (kept := tmp_path / L.VERIFIER_STATE / "verifier" / loop.KEPT).parent.mkdir(parents=True)
    kept.write_text(json.dumps({"an earlier run's": "00"}))
    params, _, root = ML.on_devices(tmp_path / L.DEVICES, L.auditor(L.ONSITE), tmp_path / L.VERIFIER_STATE)
    held = L.kept_of(tmp_path / L.VERIFIER_STATE)
    assert sorted(held) == sorted(["an earlier run's", SETUP])
    published = json.loads(bytes.fromhex(held[SETUP]))
    assert published == params[0]["setup"] == params[1]["setup"] and published["root"] == root


def test_verity_run_runs_pous_setups_spec_and_the_prover_leaves_the_store_its_verifier_published(tmp_path):
    """Only here does `verity run` run a spec that is no list, from its configuration and bindings, each party in a
    process of its own: a build of `product` and a few seconds."""
    from verity import build as K

    ML, _ = L._neighbours()
    d, state = tmp_path / L.SETUP, tmp_path / L.VERIFIER_STATE
    store = ML.spec_store(L.auditor(L.ONSITE)[ML.pous.PROTOCOL]["point"], set_up=functools.partial(L.setup_run, d, state))
    assert K.parse((d / L.SETUP_CONFIG.name).read_text())["params"] == K.parse(L.SETUP_CONFIG.read_text())["params"]
    assert json.loads(bytes.fromhex(L.kept_of(state)[SETUP])) == store.published().to_json()
    verdict = json.loads((d / "state" / "record" / "verdicts.jsonl").read_text())
    assert (verdict["verdict"], verdict["product"], verdict["components"]) == ("accept", SETUP, {})


def test_verity_run_runs_pearl_plus_s_run_before_serving_and_the_epoch_served_under_its_coin_is_accepted(tmp_path):
    """Only here does `verity run` run Pearl+'s spec before an epoch is served, from its configuration and bindings,
    each party in a process of its own, and the run after serving accept the pass served under the coin it opened, its
    verifier reading the commitment from the state directory the command's verifier kept it in."""
    state, device = tmp_path / L.VERIFIER_STATE, L.SD.Device(tmp_path / L.PEARL / L.WINDOW, L.loop.frame, L.canonical)
    coins, opening, kept = L.before_run(tmp_path / L.BEFORE, state, L.RS.fixed_root(tmp_path / "root"))
    assert kept == L.kept_of(state) and {i: json.loads(bytes.fromhex(k)) for i, k in kept.items()} == {L.SD.PROTOCOL: coins}
    verdict = json.loads((tmp_path / L.BEFORE / "state" / "record" / "verdicts.jsonl").read_text())
    assert (verdict["verdict"], verdict["product"], verdict["components"]) == ("accept", L.SD.ADAPTIVE, {})
    L.RS.serve(device, coins, opening)
    r = L.RS.after(str(L.D.build(L.PEARL_PLUS_PACKAGE, "pouw-pearlplus")), device, b"lists/after", state=state)
    assert (r.status, r.outcomes["verifier"]) == ("completed", {"outcome": {"bit": True, "reason": None}, "refused": None})


def test_verity_run_runs_registrations_spec_on_the_log_of_one_node_read_from_its_data_sheets(tmp_path):
    """Only here does `verity run` run registration's spec, from its configuration and bindings, each party in a
    process of its own: the log is one node's site entry, and the auditor's figures for it are the bindings'."""
    said = L.registration_run(tmp_path / L.REGISTRATION, tmp_path / L.VERIFIER_STATE)
    auditor, log = L.node_log("remote", L.NODE)
    assert said["profile"] == {"entries": 1} and said["public"]["head"] == said["public"]["heads"][-1]["head"]
    written = L.K.parse((tmp_path / L.REGISTRATION / L.REGISTRATION_CONFIG.name).read_text())
    assert written["params"] == L.K.parse(L.REGISTRATION_CONFIG.read_text())["params"] == {"composite": "remote"}
    assert json.loads((tmp_path / L.REGISTRATION / "params.json").read_text()) == {"params": {"auditor": auditor}}
    assert (tmp_path / L.REGISTRATION / "log.json").read_bytes() == log
    verdict = json.loads((tmp_path / L.REGISTRATION / "state" / "record" / "verdicts.jsonl").read_text())
    assert (verdict["verdict"], verdict["product"], verdict["components"]) == \
        ("accept", "adaptive(verity/registration/log/v1)", {})


@OPT_IN
def test_spots_run_accepts_one_honest_run(phase):
    """SPOT's run by its own rounds (`VStar.Recursive.SampledRun`, its statement said first) on the phase's case alone:
    the auditor's device
    answers the challenger's record of the coins released after the registration record, and the last round, SPOT's
    check, accepts."""
    sampled, answer, given = phase[3]
    spec = loop.Hosted.of((str(D.build(FLOCK_RUN, "flock-run")), "spec"), f"adaptive({L.SC.SAMPLED})")
    config = {"protocol": spec.id, "params": {"params": sampled["params"]},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"spot's run",
            authenticate=False, capabilities={"prover": {"given": loop.adaptive(loop.outputs(answer), given)},
                                              "verifier": {"programs": L.verifier_programs(L.coins_record(phase))}})
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == L.ACCEPT
