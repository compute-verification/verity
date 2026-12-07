"""One honest run of remote's list and one of onsite's that its Lean verifier accepts (`Core.Remote.V1.list` and
`Core.Onsite.list`, which `product spec` hosts), each built from its subprotocols' names (`verity.build.build`) and run
on the runtime, on a CPU.

Both are on one execution phase (`phase`, which each xdist worker makes for itself). It opens with one run of Pearl+'s
salt spec. The prover's device serves a pass under the coin that run opens (`test_run_spec`'s `Device`: k = 1,024 in
64 x 64 tiles), and W is Pearl+'s window record over it. The window is `test_audit_two_members`' two members tied to W
(its K = 128 block reads its ``sw`` from a table W registers), its docket R chained right after W, both members sampled
and proved on a local challenger's coins (`records_audit.py audit --tie W`), and the policy's and SPOT's cases are
`served_cases.py`'s of that audit.

A list's run closes the phase, on a statement that states R's digest and W's once, and what each entry's check
publishes. The policy's entry and SPOT's are each its check on its case, which the prover is given; SPOT's blobs, the
two sampled blocks' circuit files among them, are one message. Pearl+'s entry is its run's own rounds on the salt
session, its commitment naming R and W. Onsite's list has four entries more, among the prover, the network attester,
the memory attester and the verifier: communication's is network attestation's run over `period_case`'s smallest
accepted monitoring period, with `test_network_run_spec`'s programs, and space's, bandwidth's and the wipe's are
`test_memory_list`'s on its committed store, whose root the statement states too. The verifier's bit is accept, and
each entry's.

About half an hour on four cores, so they run only with `VERITY_SLOW=1`. Each entry's run is accepted alone in its own
suite, and the composition difftest's list never accepts; only here do a list's entries, tied on real cases, run as
one list among its parties."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import verity_difftest as D
from verity import build as K
from verity.commitments import docket_digest as DD
from verity.protocol import ProtocolDef
from verity.runtime import loop
from verity.runtime.runner import run
from verity_difftest import settings as opt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PEARL_PLUS_PACKAGE = ROOT / "verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus"
ONSITE_PACKAGE = ROOT / "verity/protocols/run/verifier/onsite"
REMOTE, ONSITE = "verity/remote/v1", "verity/onsite/v1"
NETWORK, MEMORY = "network", "memory"
LISTS = ROOT / "tests/verity/protocols/run/verifier/lean"
PERIOD = ROOT / "tests/verity/protocols/accounting/network/verifier/network"
TABLE = "tied-table/0"
#: the rate that samples both members: a template is a stratum, and the table's reader is sampled like any proof block
RATE = "stratified-rate:1/1"
#: the most bytes of a message: SPOT's blobs are one
MAX_BODY = 1 << 28
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]
OPT_IN = pytest.mark.skipif(opt.get("VERITY_SLOW") != "1", reason="about half an hour on four cores: VERITY_SLOW=1")


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


A = _module("test_audit_two_members", HERE / "test_audit_two_members.py")
RS = _module("test_run_spec", ROOT / "tests" / "benchmarks" / "pouw" / "pearlplus_lean" / "test_run_spec.py")
import served_cases as SC  # noqa: E402  (beside a5, on the path `test_audit_two_members` put there)

binaries = A.binaries


def _case(d: Path) -> tuple[dict, dict, bytes]:
    """A case directory of `served_cases`: the case, its Lean answer, and the prover's input in its check's spec."""
    case, answer = json.loads((d / "case.json").read_text()), json.loads((d / "answer.json").read_text())
    blobs = [Path(b).read_bytes() for b in case.get("blobs", ())]
    return case, answer, loop.checked(bytes.fromhex(case["commitment"]), bytes.fromhex(case["evidence"]), blobs)


@pytest.fixture(scope="module")
def phase(tmp_path_factory, binaries) -> tuple:
    """One execution phase up to a list's run (module docstring) -> the prover's device, which holds W and the digest
    of R; the salt session's commitment; and the policy's and SPOT's cases (`_case`)."""
    tmp = tmp_path_factory.mktemp("phase")
    device = RS.Device(tmp / "pearl")
    coins, opening = RS.salted(str(D.build(PEARL_PLUS_PACKAGE, "pouw-pearlplus")), RS.fixed_root(tmp / "root"),
                               b"the execution phase's salt")
    w = device.serve(coins, opening)

    window = A._window(tmp / "window", own=TABLE, tie=w)
    (wfile := tmp / "w.json").write_text(json.dumps(w))
    assert json.loads((window / "registration.json").read_text())["previous"] == DD.digest(w)
    rc, row, audit, said = A._audit(tmp, window, binaries, "--deployed-key", "--tie", str(wfile), design=RATE)
    assert rc == 0 and row.get("ok") is True and row["draw"] == [0, 1], said

    (log := tmp / "log.json").write_text(json.dumps([w]))
    cases = tmp / "cases"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert SC.main(["--audit", str(audit), "--private", str(cases), "--from-division", "--log", str(log)]) == 0
    made = [json.loads(x[5:]) for x in out.getvalue().splitlines() if x.startswith("CASE ")]
    assert {c["protocol"]: c["verdict"] for c in made} == dict.fromkeys((SC.V1, SC.SAMPLED, SC.INFERENCE_ONLY), "accept")
    policy, sampled = _case(cases / SC.DIRS[SC.INFERENCE_ONLY]), _case(cases / SC.DIRS[SC.SAMPLED])
    device.record = policy[1]["commitment"]
    assert sampled[1]["commitment"] == device.record
    return device, coins, policy, sampled


def remote(phase: tuple) -> tuple[list, dict, dict, list[bytes], dict]:
    """Remote's three entries on `phase` -> each one's parameters; what each one's check publishes, by id; the values
    the statement states; each one's input; and the prover's programs, by id."""
    device, coins, (policy, policy_answer, policy_given), (sampled, sampled_answer, sampled_given) = phase
    work = {"coins": coins, "epoch": RS.EPOCH, "samples": RS.SAMPLES}
    outputs = {SC.INFERENCE_ONLY: loop.outputs(policy_answer), RS.PROTOCOL: device.statement(),
               SC.SAMPLED: loop.outputs(sampled_answer)}
    return ([policy["params"], work, sampled["params"]], outputs,
            {"record": device.record, "window": DD.digest(device.w)}, [policy_given, b"", sampled_given],
            device.programs())


def built(id: str) -> ProtocolDef:
    """The list `id`, as a configuration that lists its subprotocols builds it."""
    names = K.COMPOSITES[id]
    return K.build({"protocols": list(names)}, {n: K.Component(n, n, ()) for n in names},
                   (str(D.build(ONSITE_PACKAGE, "product")), "spec"), max_body=MAX_BODY)


def accepted(id: str, parties: tuple, params: list, outputs: dict, values: dict, capabilities: dict,
             seed: bytes) -> None:
    """One run of the list `id`, whose parties are `parties`, on the statement that states `values` and `outputs`: the
    verifier's bit is accept, and so is each entry's and each run's inside one."""
    protocol = built(id)
    assert tuple(protocol.parties) == parties
    config = {"protocol": id, "params": {"params": params, "statement": {"outputs": outputs, "values": values}},
              "party": [{"name": p, "machine": "local"} for p in parties]}
    r = run(config, parties, "simulated", None, protocols={id: protocol}, seed=seed, authenticate=False,
            capabilities=capabilities)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    assert all(b["bit"] for b in bits), bits
    assert sorted(b["run"] for b in bits if len(b["run"]) <= 1) == [[]] + [[k] for k in range(len(params))]


@OPT_IN
def test_remotes_list_accepts_one_honest_run(phase):
    params, outputs, values, given, programs = remote(phase)
    accepted(REMOTE, ("verifier", "prover"), params, outputs, values,
             {"prover": {"given": loop.frame(given), "programs": programs}}, b"remote's list")


@OPT_IN
def test_onsites_list_accepts_one_honest_run(phase):
    # the memory entries' and the network period's helpers import their neighbours by name
    sys.path[:0] = [str(LISTS), str(PERIOD)]
    ML = _module("test_memory_list", LISTS / "test_memory_list.py")
    NR = _module("test_network_run_spec", PERIOD / "test_network_run_spec.py")
    PC = NR.PC
    (policy, work, sampled), outputs, values, (policy_given, _, sampled_given), programs = remote(phase)
    period = PC.build("rows-honest", 0, small=True)
    communication = PC.reference(period)
    assert communication["verdict"] == PC.ACCEPT, communication
    evidence = json.loads(bytes.fromhex(period["evidence"]))
    (space, bandwidth, wiped), memory, store, memory_prover, memory_attester = ML.entries()

    given = loop.frame([b"", policy_given, b"", b"", b"", sampled_given, b""])
    prover = {PC.ID: NR.prover_programs(bytes.fromhex(period["commitment"]), evidence), **programs, **memory_prover}
    accepted(ONSITE, ("verifier", "prover", NETWORK, MEMORY),
             [period["params"], policy, space, work, bandwidth, sampled, wiped],
             {PC.ID: loop.outputs(communication), **outputs, **memory}, {**values, "store": store},
             {"prover": {"given": given, "programs": prover},
              NETWORK: {"programs": {PC.ID: NR.attester_programs(evidence)}}, MEMORY: {"programs": memory_attester}},
             b"onsite's list")
