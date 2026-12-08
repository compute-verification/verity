#!/usr/bin/env python3
"""One run of remote's list or onsite's (`Core.Remote.V1.list`, `Core.Onsite.list`, which `product spec` hosts), built
from its subprotocols' names (`verity.build.build`), every party on the runtime's one loop, on a CPU at cheap public
parameters; prints one JSON line (the list's id, each party's outcome, the seconds of each stage) and exits 0 where the
verifier's bit is accept.

    verity bench lists remote|onsite [--out DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import verity_difftest as D
from verity import build as K
from verity.commitments import docket_digest as DD
from verity.protocol import ProtocolDef
from verity.runtime import loop
from verity.runtime.runner import RunResult, run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ONE_STAGE = ROOT / "benchmarks" / "one_stage"
sys.path[:0] = [str(ONE_STAGE), str(ROOT / "benchmarks" / "prove_path")]
import served_cases as SC  # noqa: E402
import two_members as TM  # noqa: E402

PEARL_PLUS_PACKAGE = ROOT / "verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus"
ONSITE_PACKAGE = ROOT / "verity/protocols/run/verifier/onsite"
LISTS = ROOT / "tests/verity/protocols/run/verifier/lean"
PERIOD = ROOT / "tests/verity/protocols/accounting/network/verifier/network"
REMOTE, ONSITE = "verity/remote/v1", "verity/onsite/v1"
NAMES = {"remote": REMOTE, "onsite": ONSITE}
NETWORK, MEMORY = "network", "memory"
PARTIES = {REMOTE: ("verifier", "prover"), ONSITE: ("verifier", "prover", NETWORK, MEMORY)}
SEEDS = {REMOTE: b"remote's list", ONSITE: b"onsite's list"}
SALT_SEED = b"the execution phase's salt"
TABLE = "tied-table/0"
#: the rate that samples both members: a template is a stratum, and the table's reader is sampled like any proof block
RATE = "stratified-rate:1/1"
#: the network attester's monitoring period: `period_case`'s smallest accepted one
PERIOD_CASE = ("rows-honest", 0)
#: the most bytes of a message: SPOT's blobs are one
MAX_BODY = 1 << 28
ACCEPT = {"outcome": {"bit": True, "reason": None}, "refused": None}
clock = time.monotonic


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


RS = _module("pearl_c_vllm_run_spec_device", ROOT / "benchmarks/pouw/pearl_c_vllm/run_spec_device.py")


def _need(ok: bool, said: object) -> None:
    if not ok:
        raise RuntimeError(said)


def recorded(record: dict):
    """The auditor's device's function `coins-record` (`VStar.Recursive.SampledRun.COINS`) over the challenger's record
    `record` of one sample's coins, as the audit's evidence carries it (`challenger_session.evidence`): of ``{after}``,
    that record in canonical JSON where its coins were released after ``after``; refused otherwise."""
    def answer(asked: bytes) -> bytes:
        after = json.loads(asked)["after"]
        _need(record["segment"]["after"] == after, f"the challenger released no coins after {after[:16]}…")
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return answer


def _case(d: Path) -> tuple[dict, dict, bytes]:
    """A case directory of `served_cases`: the case, its Lean answer, and the prover's input in its check's spec."""
    case, answer = json.loads((d / "case.json").read_text()), json.loads((d / "answer.json").read_text())
    blobs = [Path(b).read_bytes() for b in case.get("blobs", ())]
    return case, answer, loop.checked(bytes.fromhex(case["commitment"]), bytes.fromhex(case["evidence"]), blobs)


def phase(tmp: Path) -> tuple:
    """One epoch up to a list's run -> the prover's device, which holds W and the digest of R; the salt
    session's commitment; and the policy's and SPOT's cases (`_case`). It opens with one run of Pearl+'s salt spec, and
    the device serves one pass under the coin that run opens; W is Pearl+'s window record over it. The window is
    `two_members`' two members tied to W, its docket R chained right after W, both members sampled and proved on a local
    challenger's coins, and the policy's and SPOT's cases are `served_cases`' of that audit. Refuses with
    `two_members.Missing` where a binary the audit needs is not on this machine."""
    (built_here := tmp / "flock-circuit").mkdir(exist_ok=True)
    binaries = TM.binaries(built_here)
    device = RS.Device(tmp / "pearl")
    coins, opening = RS.salted(str(D.build(PEARL_PLUS_PACKAGE, "pouw-pearlplus")), RS.fixed_root(tmp / "root"),
                               SALT_SEED)
    w = device.serve(coins, opening)

    window = TM.window(tmp / "window", own=TABLE, tie=w)
    (wfile := tmp / "w.json").write_text(json.dumps(w))
    _need(json.loads((window / "registration.json").read_text())["previous"] == DD.digest(w), "R is not chained after W")
    rc, row, audit, said = TM.audit(tmp, window, binaries, "--deployed-key", "--tie", str(wfile), design=RATE)
    _need(rc == 0 and row.get("ok") is True and row["draw"] == [0, 1], said)

    (log := tmp / "log.json").write_text(json.dumps([w]))
    cases = tmp / "cases"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        _need(SC.main(["--audit", str(audit), "--private", str(cases), "--from-division", "--log", str(log)]) == 0,
              out.getvalue()[-4000:])
    made = [json.loads(x[5:]) for x in out.getvalue().splitlines() if x.startswith("CASE ")]
    verdicts = {c["protocol"]: c["verdict"] for c in made}
    _need(verdicts == dict.fromkeys((SC.V1, SC.SAMPLED, SC.INFERENCE_ONLY), "accept"), verdicts)
    policy, sampled = _case(cases / SC.DIRS[SC.INFERENCE_ONLY]), _case(cases / SC.DIRS[SC.SAMPLED])
    device.record = policy[1]["commitment"]
    _need(sampled[1]["commitment"] == device.record, "SPOT's case and the policy's name two records")
    return device, coins, policy, sampled


def verifier_programs(phase: tuple) -> dict:
    """The auditor's device's functions in a list's run on `phase`, by id: SPOT's run's coins (`recorded`)."""
    sampled = phase[3][0]
    return {SC.SAMPLED: {"coins-record": recorded(json.loads(bytes.fromhex(sampled["evidence"]))["coins"])}}


def remote(phase: tuple) -> tuple[list, dict, dict, list[bytes], dict]:
    """Remote's three entries on `phase` -> each one's parameters; what each one's check publishes, by id; the values
    the entries name alike; each one's input; and the prover's programs, by id."""
    device, coins, (policy, policy_answer, policy_given), (sampled, sampled_answer, sampled_given) = phase
    work = {"coins": coins, "epoch": RS.EPOCH, "samples": RS.SAMPLES}
    outputs = {SC.INFERENCE_ONLY: loop.outputs(policy_answer), RS.PROTOCOL: device.statement(),
               SC.SAMPLED: loop.outputs(sampled_answer)}
    return ([policy["params"], work, sampled["params"]], outputs,
            {"record": device.record, "window": DD.digest(device.w)}, [policy_given, b"", sampled_given],
            device.programs())


def arguments(id: str, phase: tuple) -> tuple[list, dict]:
    """The list `id`'s run on `phase` -> its entries' parameters and each party's capabilities. The prover's input
    opens with the statement it says as the run's first message (`loop.stated`): what each entry's check publishes, by
    id, and the values the entries name alike. Onsite's adds communication's entry, network attestation's run over
    `period_case`'s smallest accepted monitoring period, and space's, bandwidth's and the wipe's on the memory list's
    committed store. The auditor's device answers SPOT's run's coins (`verifier_programs`)."""
    params, outputs, values, given, programs = remote(phase)
    if id == REMOTE:
        said = loop.stated({"outputs": outputs, "values": values}, loop.frame(given))
        return params, {"prover": {"given": said, "programs": programs}, "verifier": {"programs": verifier_programs(phase)}}
    # the memory entries' and the network period's helpers import their neighbours by name
    sys.path[:0] = [str(LISTS), str(PERIOD)]
    ML = _module("test_memory_list", LISTS / "test_memory_list.py")
    NR = _module("test_network_run_spec", PERIOD / "test_network_run_spec.py")
    PC = NR.PC
    policy, work, sampled = params
    policy_given, _, sampled_given = given
    period = PC.build(*PERIOD_CASE, small=True)
    communication = PC.reference(period)
    _need(communication["verdict"] == PC.ACCEPT, communication)
    evidence = json.loads(bytes.fromhex(period["evidence"]))
    (space, bandwidth, wiped), memory, store, memory_prover, memory_attester = ML.entries()
    prover = {PC.ID: NR.prover_programs(bytes.fromhex(period["commitment"]), evidence), **programs, **memory_prover}
    said = loop.stated({"outputs": {PC.ID: loop.outputs(communication), **outputs, **memory},
                        "values": {**values, "store": store}},
                       loop.frame([b"", policy_given, b"", b"", b"", sampled_given, b""]))
    return ([period["params"], policy, space, work, bandwidth, sampled, wiped],
            {"prover": {"given": said, "programs": prover}, "verifier": {"programs": verifier_programs(phase)},
             NETWORK: {"programs": {PC.ID: NR.attester_programs(evidence)}}, MEMORY: {"programs": memory_attester}})


def built(id: str) -> ProtocolDef:
    """The list `id`, as a configuration that lists its subprotocols builds it."""
    names = K.COMPOSITES[id]
    return K.build({"protocols": list(names)}, {n: K.Component(n, n, ()) for n in names},
                   (str(D.build(ONSITE_PACKAGE, "product")), "spec"), max_body=MAX_BODY)


def place(id: str) -> int:
    """The place of the entries' runs in the list `id`'s order: after the statement, and after the verifier's copy of
    it where the run has an attester."""
    return 1 if len(PARTIES[id]) == 2 else 2


def run_list(id: str, protocol: ProtocolDef, args: tuple[list, dict]) -> RunResult:
    """One run of the list `id`, built as `protocol`, on `arguments`' `args`, every party in this process on the
    simulated transport."""
    params, capabilities = args
    parties = PARTIES[id]
    _need(tuple(protocol.parties) == parties, f"the list's parties are {tuple(protocol.parties)}")
    config = {"protocol": id, "params": {"params": params, "statement": None},
              "party": [{"name": p, "machine": "local"} for p in parties]}
    return run(config, parties, "simulated", None, protocols={id: protocol}, seed=SEEDS[id], authenticate=False,
               capabilities=capabilities)


def accepted(r: RunResult) -> bool:
    return r.status == "completed" and r.outcomes.get("verifier") == ACCEPT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("list", choices=sorted(NAMES))
    ap.add_argument("--out", type=Path, help="where the epoch's files are written (default: a temporary directory)")
    a = ap.parse_args(argv)
    id, seconds = NAMES[a.list], {}
    with contextlib.ExitStack() as stack:
        out = a.out or Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="lists-")))
        out.mkdir(parents=True, exist_ok=True)
        t = clock()
        try:
            args = arguments(id, phase(out))
        except TM.Missing as e:
            print(f"lists: {e}", file=sys.stderr)
            return 1
        seconds["phase"] = clock() - t
        t = clock()
        protocol = built(id)
        seconds["build"] = clock() - t
        t = clock()
        r = run_list(id, protocol, args)
        seconds["run"] = clock() - t
    print(json.dumps({"list": id, "outcomes": r.outcomes, "seconds": {k: round(v, 1) for k, v in seconds.items()}},
                     default=str))
    return 0 if accepted(r) else 1


if __name__ == "__main__":
    sys.exit(main())
