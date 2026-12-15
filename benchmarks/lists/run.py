#!/usr/bin/env python3
"""One run of remote's list or onsite's (`Core.Remote.V1.list`, `Core.Onsite.list`, which `product spec` hosts), built
from its id (`verity.build.build`), every party on the runtime's one loop, on a CPU at cheap public
parameters; prints one JSON line (the list's id, each party's outcome, the seconds of each stage) and exits 0 where the
verifier's bit is accept. With `--apart`, the run is `verity run`'s (`verity_cli.run.run_main`) of the list's
configuration in `benchmarks/runs/` with the bindings written here (`deployment`): each party, and each subparty, in a
process of its own, the processes meeting over loopback TCP, on real clocks and the operating system's coins. With
`--by-machine`, the same bindings split by machine (`machine_bindings`) run as one `verity run --on MACHINE` for each
machine, all on this host.

    verity bench lists remote|onsite [--out DIR] [--apart | --by-machine] [--config FILE | --from-division]
        [--served D [--audit REGISTERED RUN DESIGN [--tmpl-unit-bin FILE]] | --interleaved | --adapter FORM]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import functools
import importlib.util
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import verity_difftest as D
from verity import build as K
from verity.channel import canonical
from verity.commitments import docket_digest as DD
from verity.commitments import domains as DM
from verity.protocol import ProtocolDef
from verity.runtime import deployment as deploy
from verity.runtime import loop
from verity.runtime.runner import RunResult, run
from verity.runtime.transcript import PartyLog
from verity_cli import pearl_plus as PP
from verity_cli import run as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ONE_STAGE = ROOT / "benchmarks" / "one_stage"
sys.path[:0] = [str(ONE_STAGE), str(ROOT / "benchmarks" / "prove_path"),
                str(ROOT / "verity/protocols/accounting/compute/pouw/prover/clear")]
import served_cases as SC  # noqa: E402
import served_small as SM  # noqa: E402
import spec_device as SD  # noqa: E402
import two_members as TM  # noqa: E402

PEARL_PLUS_PACKAGE = ROOT / "verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus"
ONSITE_PACKAGE = ROOT / "verity/protocols/onsite/verifier/lean"
LISTS = ROOT / "tests/verity/protocols/run/verifier/lean"
PERIOD = ROOT / "tests/verity/protocols/accounting/network/verifier/network"
REMOTE, ONSITE = "verity/remote/v1", "verity/onsite/v1"
#: each list's configuration on the loop, which `verity run` reads
CONFIGS = {REMOTE: ROOT / "benchmarks/runs/remote_list.toml", ONSITE: ROOT / "benchmarks/runs/onsite_list.toml"}
NAMES = {"remote": REMOTE, "onsite": ONSITE}
#: PoUS's setup's configuration on the loop, which `verity run` reads before onsite's list's under `--apart`, and the
#: directory of that run's files, from the epoch's directory (`setup_run`)
SETUP_CONFIG, SETUP = ROOT / "benchmarks/runs/pous_setup.toml", "setup"
#: the configuration of Pearl+'s run before the epoch is served, which `verity run` reads before a list's under
#: `--apart`, and the directory of that run's files, from the epoch's directory (`before_run`)
BEFORE_CONFIG, BEFORE = ROOT / "benchmarks/runs/pearl_plus_before.toml", "before"
#: registration's configuration on the loop, which `verity run` reads before remote's list's under `--apart`, the
#: directory of that run's files, and the kind of node whose site entry is the log it runs on (`registration_run`)
REGISTRATION_CONFIG, REGISTRATION = ROOT / "benchmarks/runs/registration.toml", "registration"
NODE, HARDWARE = "h200-sxm-141gb-x1", ROOT / "calibration/hardware"
NETWORK, MEMORY = "network", "memory"
PARTIES = {REMOTE: ("verifier", "prover"), ONSITE: ("verifier", "prover", NETWORK, MEMORY)}
#: each list's entries, in its order
ENTRIES = {REMOTE: ("policy", "work", "spot"),
           ONSITE: ("communication", "policy", "space", "work", "bandwidth", "spot", "wipe")}
#: the parties that run as subparties, one for each entry they are a party of (None: every entry), so that a long move
#: in one entry delays no other's
SPLIT = {"prover": None, MEMORY: ("space", "bandwidth", "wipe")}
SEEDS = {REMOTE: b"remote's list", ONSITE: b"onsite's list"}
SALT_SEED = b"the epoch's salt"
#: the verifier's state directory under `--apart`, from the epoch's directory: the run before serving and the list's
VERIFIER_STATE = "verifier"
#: the served layout in a serve directory (`served`): Pearl+'s retained epochs and its window records, each window's
#: under ``wk``, and the window `phase` makes
PEARL, W_RECORDS, WINDOW = "pearl", "pearlplus", "w0"
#: the value the window registers afresh under its run root: the one value the audit takes registered so
STATE = DM.CERTIFIER_SCAN_STATE
#: the rate that samples both members: a template is a stratum, and the value's reader is sampled like any proof block
RATE = "stratified-rate:1/1"
#: the ports `audit_served` reserves, as the served path's audit does: at least the sessions a served window's rate runs
SERVED_PORTS = 16
#: the Lean checks `audit_served` runs at once beside its sessions, each admitted by the audit's own estimate of memory
SERVED_LEAN_WORKERS = 4
#: `served`'s policy that is no auditor's: α and Γ read off the window's own division (`served_cases`' ``--from-division``)
DIVISION = "division"
#: the network attester's monitoring period: `period_case`'s smallest accepted one
PERIOD_CASE = ("rows-honest", 0)
ACCEPT = {"outcome": {"bit": True, "reason": None}, "refused": None}
#: Pearl+'s entry's prover role, whose device is Pearl+'s prover's (`verity_cli.pearl_plus`), with its data file
PEARL_ROLE, PEARL_BINDING, PEARL_DEVICE = "prover-work", "verity_cli.pearl_plus:capabilities", "pearl_device.json"
#: every role's address in a run by `verity run`, which binds a port for each
LOOPBACK = "127.0.0.1:0"
#: under `--apart`, onsite's memory entries' devices, from the epoch's directory (`test_memory_list.on_devices`)
DEVICES = "memory"
#: under `--apart`, the device file `deployment` writes for each party (`capabilities`), by the party's name
DEVICE = "device-{}.json"
#: under `--by-machine`, the directory of each machine's files (`machine_bindings`), from the epoch's directory
MACHINES = "machines"
#: `verity` as a program, as its console script calls it (`verity_cli:main`)
VERITY = (sys.executable, "-c", "import sys; from verity_cli import main; sys.exit(main())")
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


def configuration(id: str, config: Path | None = None) -> tuple[Path, dict]:
    """The configuration of the list `id`'s run, `config` or else the list's own (`CONFIGS`), and its parsed tables.
    Refused where it names another list."""
    path = CONFIGS[id] if config is None else config
    cfg = K.parse(path.read_text())
    _need(cfg.get("protocol") == id, f"{path} configures {cfg.get('protocol')!r}, not the list {id!r}")
    return path, cfg


def auditor(id: str, config: Path | None = None) -> dict[str, dict]:
    """The auditor's parameters of the list `id`'s entries, by the entry's id: its configuration's tables
    (`configuration`), fixed before the epoch is made."""
    return configuration(id, config)[1].get("params", {})


def chained(d: Path, window: Path, binaries: dict[str, Path], wfile: Path, *flags: str, **how) -> tuple[dict, str]:
    """The records audit of `window` into `d`/audit on a local challenger's coins (`two_members.audit`, `how` its
    keywords), its docket chained right after the record in `wfile` (the audit's ``--after``), none of whose values it
    takes -> its summary and the end of its output. Refused where the audit fails or names another record."""
    rc, row, _, said = TM.audit(d, window, binaries, "--deployed-key", "--after", str(wfile), *flags, **how)
    _need(rc == 0 and row.get("ok") is True, said)
    w = json.loads(wfile.read_text())
    _need(row.get("tie") == {"record": DD.digest(w), "values": []}, f"the audit names {row.get('tie')}, not W with no value")
    return row, said


def audit_served(d: Path, built: Path, registered: Path, run: str, design: str, tmpl_unit: Path | None = None) -> None:
    """The records audit of the one window committed in the serve directory `d` (``v3c-w*/window``), written beside it
    where `served` reads it: chained right after Pearl+'s window record W of `d`, the weights it reads pinned by
    `registered`, held to its serve's run root `run`, under the sampling design `design` its record registers, the
    prover built into `built`, its members staged over as many workers as the machine's CPUs and memory hold and placed
    by `tmpl_unit` (`two_members.binaries`). Refuses with `two_members.Missing` as `phase` does."""
    windows = sorted(w for w in d.glob("v3c-w*/window") if w.is_dir())
    records = sorted(d.glob(f"{W_RECORDS}/w*/registration.json"))
    _need(len(windows) == 1 and len(records) == 1, f"{d} holds {len(windows)} committed windows (v3c-w*/window) and "
          f"{len(records)} of Pearl+'s window records ({W_RECORDS}/w*/registration.json), not one of each")
    built.mkdir(parents=True, exist_ok=True)
    cpus = str(os.cpu_count() or 1)
    row, said = chained(windows[0].parent, windows[0], TM.binaries(built, tmpl_unit), records[0], "--registered",
                        str(registered), "--stage-workers", cpus, "--lean-workers", str(SERVED_LEAN_WORKERS),
                        design=design, ports=SERVED_PORTS, run=run, more={"RAYON_NUM_THREADS": cpus})
    _need((row.get("audit") or {}).get("accepted") is True, said)


def phase(tmp: Path, state: Path | None = None, policy: dict | None = None, interleaved: bool = False,
          adapter: str | None = None, before=None) -> tuple:
    """One epoch up to a list's run, made on this machine in `tmp` in the served layout (`served`'s) and read back by
    `served`. It opens with one run of Pearl+'s spec before the epoch is served, the verifier's state directory `state`
    where it has one (`RS.salted`, in this process; with `before`, `before`'s, `before_run`'s by `verity run`, on the
    fixed operands' root), and the device serves one pass under the coin that run opens; W is Pearl+'s window
    record over it. The window is `two_members`' two members (with `interleaved`, its interleaved window's three),
    taking none of W's values, its docket R chained right after W (the audit's ``--after W``), every member sampled and
    proved on a local challenger's coins. With `adapter`, the window is instead the vLLM adapter's own served window
    (`served_small`'s, in its form of that name), chained after W alike, the weights it reads pinned, one proof block of
    each stratum sampled; its policy is then read off its division where `policy` is None (`served`). Refuses with
    `two_members.Missing` where a binary the audit needs is not on this machine."""
    (built_here := tmp / "flock-circuit").mkdir(exist_ok=True)
    binaries = TM.binaries(built_here, compiled=adapter is not None)
    device = SD.Device(tmp / PEARL / WINDOW, loop.frame, canonical)
    kept: dict = {}
    root = RS.fixed_root(tmp / "root")
    if before is None:
        coins, opening = RS.salted(str(D.build(PEARL_PLUS_PACKAGE, "pouw-pearlplus")), root, SALT_SEED, kept, state)
    else:
        coins, opening, kept = before(root)
    w = RS.serve(device, coins, opening)

    audited = tmp / f"v3c-{WINDOW}"
    (wfile := tmp / W_RECORDS / WINDOW / "registration.json").parent.mkdir(parents=True, exist_ok=True)
    wfile.write_text(json.dumps(w))
    if adapter is None:
        window = TM.window(audited / "window", own=STATE, after=w, interleaved=interleaved)
        members = 3 if interleaved else 2
        row, said = chained(audited, window, binaries, wfile, design=RATE, ports=4 if interleaved else 2)
        _need(row["draw"] == list(range(members)), said)
    else:
        audited.mkdir(parents=True, exist_ok=True)
        members = SM.write(audited, SM.build(), SM.FORMS[adapter], previous=DD.digest(w))
        row, said = chained(audited, audited / "window", binaries, wfile, "--registered",
                            str(audited / "registered.json"), "--stage-workers", str(SM.STAGE_WORKERS), "--lean-workers",
                            str(SM.LEAN_WORKERS), design=SM.RULE, ports=members,
                            more={"RAYON_NUM_THREADS": str(os.cpu_count() or 1)})
        _need((row.get("audit") or {}).get("accepted") is True, said)
    return served(tmp, kept, DIVISION if adapter is not None and policy is None else policy)


def served(d: Path, kept: dict, policy: dict | str | None = None) -> tuple:
    """One epoch up to a list's run, from the serve directory `d` in the served path's layout -> the prover's device,
    which holds W and the digest of R; the verifier's kept store `kept`, which holds the salt session's commitment; and
    the policy's and SPOT's cases (`_case`). `d` holds Pearl+'s one retained epoch of window k (``pearl/wk/``:
    ``served.json``, ``coins.json``, ``pass-NNNNN/``), its window record W (``pearlplus/wk/registration.json``), and the
    window's records audit, its docket chained after W, under ``v3c-w*/audit``; the cases are `served_cases`' of that audit
    (``--serve-dir``), the policy's at the auditor's α and Γ (`policy`, default remote's configuration's; `DIVISION`:
    the ones `served_cases` reads off the window's own division) on the log of records before R, walked back from R."""
    policy = auditor(REMOTE)[SC.INFERENCE_ONLY] if policy is None else policy
    budget = ["--from-division"] if policy == DIVISION else \
        ["--alpha", "/".join(map(str, policy["alpha"])), "--gamma", str(policy["gamma"])]
    epochs = sorted(d.glob(f"{PEARL}/w*"))
    _need(len(epochs) == 1, f"{d} holds {len(epochs)} of Pearl+'s retained epochs ({PEARL}/w*), not one")
    device = PP.device(epochs[0], json.loads((d / W_RECORDS / epochs[0].name / "registration.json").read_text()))
    w = device.w

    cases = d / "private" / "cases"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        _need(SC.main(["--serve-dir", str(d), "--private", str(cases), *budget]) == 0, out.getvalue()[-4000:])
    made = [json.loads(x[5:]) for x in out.getvalue().splitlines() if x.startswith("CASE ")]
    verdicts = {c["protocol"]: c["verdict"] for c in made}
    _need(all(verdicts.get(p) == "accept" for p in (SC.V1, SC.SAMPLED, SC.INFERENCE_ONLY)), verdicts)
    policy, sampled = _case(cases / SC.DIRS[SC.INFERENCE_ONLY]), _case(cases / SC.DIRS[SC.SAMPLED])
    _need(json.loads(bytes.fromhex(policy[0]["commitment"]))["previous"] == DD.digest(w), "R is not chained after W")
    device.record = policy[1]["commitment"]
    _need(sampled[1]["commitment"] == device.record, "SPOT's case and the policy's name two records")
    return device, kept, policy, sampled


def at_division(id: str, epoch: tuple, out: Path) -> Path:
    """The list `id`'s own configuration with the policy's α and Γ the ones `epoch`'s case is made at (`DIVISION`'s),
    written under `out`: the configuration a run of that epoch reads."""
    path, cfg = configuration(id)
    made = epoch[2][0]["params"]
    cfg["params"][SC.INFERENCE_ONLY] |= {"alpha": made["alpha"], "gamma": made["gamma"]}
    (given := out / f"division-{path.name}").write_text(K.render(cfg))
    return given


def kept_of(state: Path) -> dict:
    """The verifier's kept store, by spec id, as the run before serving left it in the state directory `state`."""
    return json.loads((state / "verifier" / loop.KEPT).read_text())


def coins_record(phase: tuple) -> dict:
    """The challenger's record of the sample's coins in `phase`'s audit, as SPOT's evidence carries it."""
    return json.loads(bytes.fromhex(phase[3][0]["evidence"]))["coins"]


def verifier_programs(record: dict) -> dict:
    """The auditor's device's functions in a list's run, by id: SPOT's run's coins (`recorded`) over the challenger's
    record `record` (`coins_record`)."""
    return {SC.SAMPLED: {"coins-record": recorded(record)}}


@functools.cache
def hosted(id: str) -> loop.Hosted:
    """The list `id` as `product spec` hosts it."""
    return loop.Hosted.of((str(D.build(ONSITE_PACKAGE, "product")), "spec"), id)


#: a key an entry's parameters leave out where serving made none of it, with the value that states none: the statement
#: states every name an entry takes (`Core.Composition.joined`), and SPOT's parameters name their `outputs` only where
#: the window takes a value of an earlier record
NONE_MADE = {"outputs": {}}


def taken(id: str, ids: list[str], params: list) -> tuple[list, dict]:
    """Each entry's parameters, by its id in `ids`, less what it takes from the list `id`'s statement, as the list
    answers it (`Core.Hosted.takes`), and what serving made, by its name there, each value once, a key the parameters
    leave out at its `NONE_MADE`; an entry made at another value of a name is refused."""
    out, said, listed = [], {}, hosted(id).ask("takes")
    for e, p in zip(ids, params, strict=True):
        takes = listed.get(e, {})
        for key, name in takes.items():
            _need(key in p or key in NONE_MADE, f"{e}: its parameters state no {key}, which the list takes as {name}")
            value = p[key] if key in p else NONE_MADE[key]
            _need(name not in said or said[name] == value, f"{e}: its {key} is not the {name} another entry states")
            said[name] = value
        out.append({k: v for k, v in p.items() if k not in takes})
    return out, said


def remote(id: str, phase: tuple) -> tuple[list, dict, dict, dict, list[bytes]]:
    """Remote's three entries on `phase`, in the list `id` -> each one's parameters less what serving made (`taken`);
    what each one's check publishes, by id; the values the entries name alike; what serving made, by its name in the
    statement; and each one's input."""
    device, _, (policy, policy_answer, policy_given), (sampled, sampled_answer, sampled_given) = phase
    work = SD.AFTER
    outputs = {SC.INFERENCE_ONLY: loop.outputs(policy_answer), SD.PROTOCOL: device.statement(RS.T.challenger_sample()),
               SC.SAMPLED: loop.outputs(sampled_answer)}
    params, said = taken(id, [SC.INFERENCE_ONLY, SD.PROTOCOL, SC.SAMPLED], [policy["params"], work, sampled["params"]])
    return (params, outputs, {"record": device.record, "window": DD.digest(device.w)}, said,
            [policy_given, b"", sampled_given])


def _neighbours():
    """The memory entries' and the network period's helpers, which import their neighbours by name."""
    sys.path[:0] = [str(d) for d in (LISTS, PERIOD) if str(d) not in sys.path]
    return (_module("test_memory_list", LISTS / "test_memory_list.py"),
            _module("test_network_run_spec", PERIOD / "test_network_run_spec.py"))


def programs(id: str, device: SD.Device | None, record: dict | None, devices: bool = False) -> dict[str, dict]:
    """Each party's programs on the list `id`, by the id of the spec that names them: the prover's device's (none where
    `device` is None), the auditor's device's over the challenger's record `record` (`verifier_programs`), and on site's
    the network period's (`period_case`'s smallest accepted one) and, unless the memory entries run on their `devices`,
    the memory list's store's (`test_memory_list.entries`)."""
    verifier = verifier_programs(record)
    mine = {} if device is None else device.programs()
    if id == REMOTE:
        return {"prover": mine, "verifier": verifier}
    ML, NR = _neighbours()
    period = NR.PC.build(*PERIOD_CASE, small=True)
    evidence = json.loads(bytes.fromhex(period["evidence"]))
    *_, memory_prover, memory_attester = ({}, {}) if devices else ML.entries()
    return {"prover": {NR.PC.ID: NR.prover_programs(bytes.fromhex(period["commitment"]), evidence),
                       **mine, **memory_prover},
            "verifier": verifier, NETWORK: {NR.PC.ID: NR.attester_programs(evidence)}, MEMORY: memory_attester}


def arguments(id: str, phase: tuple, devices: Path | None = None, config: Path | None = None,
              state: Path | None = None, set_up=None) -> tuple[list, dict]:
    """The list `id`'s run on `phase` -> its entries' parameters and each party's capabilities. The prover's input
    opens with the statement it says as the run's first message (`loop.adaptive`): what each entry's check publishes, by
    id, the values the entries name alike, and what serving made, by its name (`taken`). Onsite's adds communication's entry, network attestation's run over
    `period_case`'s smallest accepted monitoring period, and space's, bandwidth's and the wipe's on the adapter's store
    one run of PoUS's setup's spec leaves first: in this process (`test_memory_list.entries`), or on their devices in
    `devices` (`on_devices`, at the configuration `config`'s parameters), the verifier's device keeping what the setup
    published in its state directory `state`; with `set_up`, that run is `set_up`'s (`setup_run`'s, by `verity run`). The auditor's device answers SPOT's run's coins (`verifier_programs`), and the verifier's device keeps
    what it kept in the run before serving (`phase`)."""
    params, outputs, values, made, given = remote(id, phase)
    each = programs(id, phase[0], coins_record(phase), devices is not None)
    if id == REMOTE:
        said = loop.adaptive({"outputs": outputs, "values": values, "served": made}, loop.frame(given))
        return params, {"prover": {"given": said, "programs": each["prover"]},
                        "verifier": {"programs": each["verifier"], "kept": phase[1]}}
    ML, NR = _neighbours()
    PC = NR.PC
    policy, work, sampled = params
    policy_given, _, sampled_given = given
    period = PC.build(*PERIOD_CASE, small=True)
    communication = PC.reference(period)
    _need(communication["verdict"] == PC.ACCEPT, communication)
    if devices is None:
        (space, bandwidth, wiped), memory, store, stored, _, _ = ML.entries()
    else:
        (space, bandwidth, wiped), memory, store = ML.on_devices(devices, auditor(id, config), state, set_up)
        stored = {}
    (period_params,), heard = taken(id, [PC.ID], [period["params"]])
    said = loop.adaptive({"outputs": {PC.ID: loop.outputs(communication), **outputs, **memory},
                        "values": {**values, "store": store}, "served": {**made, **heard, **stored}},
                       loop.frame([b"", policy_given, b"", b"", b"", sampled_given, b""]))
    return ([period_params, policy, space, work, bandwidth, sampled, wiped],
            {"prover": {"given": said, "programs": each["prover"]},
             "verifier": {"programs": each["verifier"], "kept": phase[1]},
             NETWORK: {"programs": each[NETWORK]}, MEMORY: {"programs": each[MEMORY]}})


def subparties(id: str) -> dict[str, dict[str, list[list[int]]]]:
    """Each party of `SPLIT` as its subparties in the list `id`: one for each entry, named after the party and the
    entry, the entry's run its one run. The first, under the party's name, makes the list's own rounds."""
    return {p: {f"{p}-{e}": [[place(id), k]] for k, e in enumerate(ENTRIES[id]) if of is None or e in of}
            for p, of in SPLIT.items() if p in PARTIES[id]}


def roles(id: str) -> dict[str, str]:
    """Each role of the list `id`'s run (a party, or a subparty of it), and its party."""
    split = subparties(id)
    return {r: p for p in PARTIES[id] for r in (p, *split.get(p, {}))}


def built(id: str) -> ProtocolDef:
    """The list `id`, as a configuration that names it builds it, with the run's own `subparties`."""
    return K.build({"protocol": id}, (str(D.build(ONSITE_PACKAGE, "product")), "spec"), subparties=subparties(id))


def capabilities(role: str, device: str) -> dict:
    """What `role`'s device gives it, in a process of its own, from the file `device` that `deployment` writes for its
    party. The prover's device is rebuilt from its epoch's directory (`pearl_plus.device`), with its input; every other
    party's programs (`programs`), the verifier's the auditor's device's over the challenger's record its file holds."""
    d = json.loads(Path(device).read_text())
    party = roles(d["list"])[role]
    prover = PP.device(Path(d["device"]["epoch"]), d["device"]["w"], d["device"]["record"]) if "device" in d else None
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    return {"programs": programs(d["list"], prover, d.get("coins"), d["devices"]).get(party, {}), **given}


def _loop_devices():
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from tests.verity.protocols.accounting.memory import loop_devices
    return loop_devices


def setup_capabilities(role: str, device: str | None = None) -> dict:
    """What `role`'s device gives it in a run of PoUS's setup's spec by `verity run`. The prover's is the adapter's
    (`weight_store.Setup`) over the weights the file `device` names (`setup_run` writes it), given its commitment to
    them; it leaves its store at the file's ``store`` once C*'s last segment is encoded. The verifier's gives it
    nothing: it keeps what it publishes in its state directory."""
    if role != "prover":
        return {}
    import pickle

    d = json.loads(Path(device).read_text())
    tensors, store = pickle.loads(Path(d["weights"]).read_bytes()), Path(d["store"])
    setup, commitment = _loop_devices().setup_device(tensors, d["blocks_per_segment"],
                                                     leave=lambda s: store.write_bytes(pickle.dumps(s)))
    return {"programs": {DM.POUS_P2_SETUP: setup.programs()}, "given": commitment}


def run_before(config: Path, params: dict, out: Path, state: Path, device: str, prover: dict,
               rest: dict | None = None) -> Path:
    """`verity run` of `config`, the configuration of a spec that is no list and runs before the period, at its
    parameters `params`, with those its bindings give, `rest`: each party in a process of its own over loopback TCP,
    its files in `out`, the prover's device `device` (`run:ATTR`) on the data `prover`, the verifier's device keeping
    what it keeps in its state directory `state` -> the run's state. Refuses unless the verifier accepts."""
    D.build(ONSITE_PACKAGE, "product")  # `verity run` builds its host only where it is missing
    out.mkdir(parents=True, exist_ok=True)
    cfg = K.parse(config.read_text())
    cfg["params"] = params
    for p in cfg["party"]:
        p["address"] = LOOPBACK
    (config := out / config.name).write_text(K.render(cfg))
    (out / "params.json").write_text(json.dumps({"params": rest or {}}))
    (out / "prover.json").write_text(json.dumps(prover))
    (bindings := out / "bindings.toml").write_text("\n".join([
        'params = "params.json"', f"path = [{json.dumps(str(HERE))}]", "",
        "[party.prover]", f'device = "run:{device}"', 'data = "prover.json"', "",
        "[party.verifier]", f'device = "run:{device}"', f"state = {json.dumps(str(state))}"]) + "\n")
    rc = R.run_main([str(config), "--here", "--bindings", str(bindings), "--state", str(out / "state")])
    _need(rc == 0, f"`verity run {config}` exited {rc}: {summaries(out / 'state')}")
    return out / "state"


def setup_run(out: Path, state: Path, tensors: dict, blocks_per_segment: int):
    """The adapter's store one run of PoUS's setup's spec by `verity run` leaves (`run_before` of `SETUP_CONFIG` at the
    manifest of `tensors` at `blocks_per_segment`, the prover's device `setup_capabilities`): the prover's device's,
    held to the setup the verifier published and its device kept."""
    import pickle

    L = _loop_devices()
    out.mkdir(parents=True, exist_ok=True)
    (out / "weights.pickle").write_bytes(pickle.dumps(tensors))
    run_before(SETUP_CONFIG, L.setup_device(tensors, blocks_per_segment)[0].layout.params.manifest(), out, state,
               "setup_capabilities",
               {"weights": str(out / "weights.pickle"), "store": str(out / "store.pickle"),
                "blocks_per_segment": blocks_per_segment})
    kept = bytes.fromhex(kept_of(state)[DM.POUS_P2_SETUP])
    return L.left(out / "store.pickle", kept)


def before_capabilities(role: str, device: str | None = None) -> dict:
    """What `role`'s device gives it in Pearl+'s run before the epoch is served by `verity run`: the prover is given
    the fixed operands' root the file `device` holds (`before_run` writes it), after no statement; the verifier's gives
    it nothing, and keeps the salt session's commitment in its state directory."""
    if role != "prover":
        return {}
    return {"given": loop.adaptive(None, bytes.fromhex(json.loads(Path(device).read_text())["root"]))}


def before_run(out: Path, state: Path, root: bytes) -> tuple[dict, dict, dict]:
    """One run of Pearl+'s spec before the epoch is served by `verity run` (`run_before` of `BEFORE_CONFIG`), where the
    prover is given the fixed operands' root `root` -> the salt session's commitment and its coin's opening, as the
    prover's transcript holds them received, and the verifier's kept store, which holds that commitment."""
    params = K.parse(BEFORE_CONFIG.read_text())["params"]
    _need(params == {"before": {"epoch": SD.EPOCH, "pass_index": RS.PASS_INDEX}}, f"{BEFORE_CONFIG} states {params}")
    ran = run_before(BEFORE_CONFIG, params, out, state, "before_capabilities", {"root": root.hex()})
    (log,) = (ran / "roles" / "prover" / "runs").glob("*/prover.transcript")
    spec = loop.Hosted.of(R.list_host(), SD.ADAPTIVE)
    coins, opening = (json.loads(RS.received(spec, PartyLog.read(log, "prover"), place)) for place in (1, 3))
    return coins, opening, kept_of(state)


def node_log(composite: str, kind: str, host: str = "node0") -> tuple[dict, bytes]:
    """The auditor's figures for one node of kind `kind` registered as host `host`, read from its node file and its
    cards, and `composite`'s registration log of that node's site entry alone, as committed."""
    from verity.protocols.registration.verifier import registration as G
    from verity.protocols.registration.verifier.site_log import Registration
    from verity.hardware.device import Auditor, leaves, load_card, load_node, node_figures, ways_out

    cards = HARDWARE / "cards"
    node = load_node(kind, directory=HARDWARE / "nodes", cards_directory=cards)
    gpu, card = load_card(node["device"]["sku"], directory=cards), load_card(node["host"]["sku"], directory=cards)
    out, own = ways_out(node, host, card), leaves(node, host, card)
    entry = Registration(composite).node_entry(node, gpu, host, host_card=card, ways=out, leaves=own)
    memory, figures = node_figures(node, card, host, ways=out, leaves=own)
    auditor = Auditor.of_files([gpu], memory=memory, hosts=[(host, figures)])
    return auditor.to_json(), G.committed(composite, G.chain(composite, [entry]))


def registration_capabilities(role: str, device: str | None = None) -> dict:
    """What `role`'s device gives it in registration's run by `verity run`: the prover is given the statement and the
    log the file `device` names (`registration_run` writes it); the verifier's gives it nothing."""
    if role != "prover":
        return {}
    data = json.loads(Path(device).read_text())
    return {"given": loop.adaptive(data["statement"], loop.checked(Path(data["log"]).read_bytes(), b"{}"))}


def registration_run(out: Path, state: Path, kind: str = NODE) -> dict:
    """One run of registration's spec by `verity run` (`run_before` of `REGISTRATION_CONFIG`) on the log of one node of
    kind `kind` (`node_log`), under the auditor's figures for it, which the bindings give -> the statement the prover
    says, the log's view as the check publishes it. No entry of a list reads that view."""
    from verity.protocols.registration.verifier import registration as G

    params = K.parse(REGISTRATION_CONFIG.read_text())["params"]
    auditor, log = node_log(params["composite"], kind)
    answer = G.check_log(G.params_of({**params, "auditor": auditor}), G.log_of(json.loads(log)))
    _need(answer[0] == "accept", f"the log of one {kind} is refused: {answer}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.json").write_bytes(log)
    statement = {"profile": answer[2], "public": answer[1]}
    run_before(REGISTRATION_CONFIG, params, out, state, "registration_capabilities",
               {"log": str(out / "log.json"), "statement": statement}, {"auditor": auditor})
    return statement


def place(id: str) -> int:
    """The place of the entries' runs in the list `id`'s order: after the statement, and after the verifier's copy of
    it where the run has an attester."""
    return 1 if len(PARTIES[id]) == 2 else 2


def run_list(id: str, protocol: ProtocolDef, args: tuple[list, dict]) -> RunResult:
    """One run of the list `id`, built as `protocol`, on `arguments`' `args`, every party in this process on the
    simulated transport."""
    params, capabilities = args
    of = roles(id)
    _need(tuple(protocol.parties) == tuple(of), f"the list's roles are {tuple(protocol.parties)}")
    config = {"protocol": id, "params": {"params": params},
              "party": [{"name": r, "machine": "local"} for r in of]}
    return run(config, tuple(of), "simulated", None, protocols={id: protocol}, seed=SEEDS[id], authenticate=False,
               capabilities={r: capabilities[p] for r, p in of.items() if p in capabilities})


def entries(id: str) -> tuple[str, ...]:
    """The ids of the list `id`'s entries, in its order, as `product spec` answers them."""
    return hosted(id).entries


def bound(id: str, params: list, config: Path | None = None) -> list:
    """Each entry's parameters of the list `id`'s run (`arguments`) less the keys its configuration `config` states
    (`auditor`), which `verity run` adds back: the bindings' parameters. An entry whose epoch was made at another value
    of such a key is refused, naming both."""
    tables = auditor(id, config)
    out = []
    for e, p in zip(entries(id), params, strict=True):
        table = tables.get(e, {})
        differ = {k: (p.get(k), v) for k, v in table.items() if p.get(k) != v}
        _need(not differ, f"{e}: the epoch is made at {differ} (its value, the configuration's)")
        out.append({k: v for k, v in p.items() if k not in table} if table else p)
    return out


def deployment(id: str, args: tuple[list, dict], phase: tuple, out: Path, config: Path | None = None,
               devices: Path | None = None) -> tuple[Path, Path]:
    """The list `id`'s run on `arguments`' `args` as `verity run` takes it -> its configuration, the file `config`
    (`configuration`) with each party at loopback's port 0 (an address is out of its hash; `verity run` binds each and
    hands it to the party's process), and its bindings: the run's parameters less the configuration's (`bound`), each party's device
    (`capabilities`, from the file `DEVICE` written here for the party alone; Pearl+'s entry's prover role's,
    `PEARL_BINDING`, from `PEARL_DEVICE`), the verifier's state directory (`VERIFIER_STATE`, where
    the run before serving left what its device keeps), and the prover's and the memory attester's subparties
    (`subparties`), each at loopback's port 0. With `devices`, each memory role is bound to its device there
    (`test_memory_list.on_devices`), a prover role's given the prover's input. No file is bound for two parties."""
    params, given = args
    device = phase[0]
    for p in PARTIES[id]:
        (out / DEVICE.format(p)).write_text(json.dumps({
            "list": id, "devices": devices is not None,
            **({"given": given["prover"]["given"].hex(),
                "device": {"epoch": str(device.tmp), "w": device.w, "record": device.record}} if p == "prover" else {}),
            **({"coins": coins_record(phase)} if p == "verifier" else {})}))
    (out / PEARL_DEVICE).write_text(json.dumps({"epoch": str(device.tmp), "w": device.w, "record": device.record,
                                                "given": given["prover"]["given"].hex()}))
    (out / "params.json").write_text(json.dumps({"params": bound(id, params, config)}))
    path, cfg = configuration(id, config)
    for p in cfg["party"]:
        p["address"] = LOOPBACK
    (config := out / path.name).write_text(K.render(cfg))
    lines = ['params = "params.json"', f"path = [{json.dumps(str(HERE))}]"]
    on = json.loads((devices / "bindings.json").read_text()) if devices is not None else {}

    def binding(role: str) -> list[str]:
        if role not in on:
            return []
        attr, data = on[role]
        if role.startswith("prover-"):
            mine = json.loads(Path(data).read_text())
            Path(data).write_text(json.dumps({**mine, "given": given["prover"]["given"].hex()}))
        return [f'device = "{attr}"', f'data = "{Path(data).relative_to(out)}"']

    for p in PARTIES[id]:
        lines += ["", f"[party.{p}]", *(binding(p) or ['device = "run:capabilities"', f'data = "{DEVICE.format(p)}"'])]
        if p == "verifier":
            lines.append(f'state = "{VERIFIER_STATE}"')
        for sub, runs in subparties(id).get(p, {}).items():
            lines += ["", f"[party.{p}.subparties.{sub}]", f'address = "{LOOPBACK}"', f"runs = {json.dumps(runs)}"]
            if sub == PEARL_ROLE:
                lines += [f'device = "{PEARL_BINDING}"', f'data = "{PEARL_DEVICE}"']
            lines += binding(sub)
    (bindings := out / "bindings.toml").write_text("\n".join(lines) + "\n")
    return config, bindings


def run_apart(id: str, args: tuple[list, dict], phase: tuple, out: Path, config: Path | None = None,
              devices: Path | None = None) -> tuple[int, dict]:
    """One run of the list `id` on `arguments`' `args` by `verity run` (`deployment`, of the configuration `config`),
    every role in a process of its own meeting the others over loopback TCP -> its exit code, and each role's run
    summary (`RunResult.summary`)."""
    config, bindings = deployment(id, args, phase, out, config, devices)
    state = out / "state"
    rc = R.run_main([str(config), "--here", "--bindings", str(bindings), "--state", str(state)])
    return rc, summaries(state)


def summaries(state: Path) -> dict[str, dict]:
    """Each role's run summary (`RunResult.summary`), the last line of its log in `verity run`'s state `state`."""
    out = {}
    for f in sorted((state / "logs").glob("*.out")):
        if lines := f.read_text().strip().splitlines():
            out[f.stem] = json.loads(lines[-1])
    return out


def free_ports(n: int) -> list[int]:
    """`n` loopback ports free now, each bound at once and closed."""
    held = [socket.create_server(("127.0.0.1", 0)) for _ in range(n)]
    ports = [s.getsockname()[1] for s in held]
    for s in held:
        s.close()
    return ports


def machine_bindings(config: Path, bindings: Path, out: Path) -> dict[str, tuple[Path, Path]]:
    """`deployment`'s configuration `config` and bindings `bindings`, every machine on this host, split by machine into
    a directory of its own under `out` -> each machine's configuration and bindings. Each role is at a free loopback port
    and has a key made here, bound on its machine by the key and elsewhere by its public half; a machine's bindings
    name no file bound for a party elsewhere. A file `bindings` binds for parties on two machines is refused."""
    cfg = K.parse(config.read_text())
    bound, at = deploy.bindings(bindings, cfg), deploy.placed(cfg)
    owner: dict[str, str] = {}
    for p, t in bound["party"].items():
        for f in [t[k] for k in ("data", "state") if k in t] + [s["data"] for s in t.get("subparties", {}).values()
                                                                 if "data" in s]:
            _need(owner.setdefault(f, at[p]) == at[p], f"{bindings} binds {f} for parties on {owner[f]} and {at[p]}")
    roles = deploy.roles(cfg, bound)
    address = {r: f"127.0.0.1:{port}" for r, port in zip(roles, free_ports(len(roles)), strict=True)}
    for p in cfg["party"]:
        p["address"] = address[p["name"]]
    machines = {m: out / m for m in dict.fromkeys(at.values())}
    for m, d in machines.items():
        R.run_keys(d, [r for r, x in roles.items() if x["machine"] == m])
    made = {}
    for m, d in machines.items():
        def rel(f: str) -> str:
            return os.path.relpath(f, d)

        def key(r: str) -> str:
            if roles[r]["machine"] == m:
                return f"parties/{r}/key.json"
            (half := d / "public" / r / "key.json").parent.mkdir(parents=True, exist_ok=True)
            half.write_bytes((machines[roles[r]["machine"]] / "public" / r / "key.json").read_bytes())
            return f"public/{r}/key.json"

        def own(t: dict) -> list[str]:
            return ([f'device = "{t["device"]}"'] if "device" in t else []) + \
                [f"{k} = {json.dumps(rel(t[k]))}" for k in ("data", "state") if k in t]

        (d / "params.json").write_bytes(Path(bound["params"]).read_bytes())
        lines = ['params = "params.json"', f"path = {json.dumps([rel(p) for p in bound['path']])}"]
        for p in at:
            t, here = bound["party"].get(p, {}), at[p] == m
            lines += ["", f"[party.{p}]", *(own(t) if here else []), f'key = "{key(p)}"']
            for sub, s in t.get("subparties", {}).items():
                lines += ["", f"[party.{p}.subparties.{sub}]", f'address = "{address[sub]}"',
                          f"runs = {json.dumps(s['runs'])}", f'key = "{key(sub)}"', *(own(s) if here else [])]
        (mine := d / config.name).write_text(K.render(cfg))
        (d / "bindings.toml").write_text("\n".join(lines) + "\n")
        made[m] = (mine, d / "bindings.toml")
    return made


def waited(children: dict[str, subprocess.Popen]) -> dict[str, int]:
    """Each child's exit code. Each child leads a process group of its own; once one fails the rest are stopped, since
    a role dials a peer that never listens without end."""
    codes: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(len(children)) as pool:
        ends = {pool.submit(c.wait): m for m, c in children.items()}
        for end in concurrent.futures.as_completed(ends):
            codes[ends[end]] = end.result()
            if end.result():
                for m, c in children.items():
                    if m not in codes and c.poll() is None:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(c.pid, signal.SIGTERM)
    return {m: codes[m] for m in children}


def run_by_machine(id: str, args: tuple[list, dict], phase: tuple, out: Path, config: Path | None = None,
                   devices: Path | None = None) -> tuple[dict[str, int], dict]:
    """One run of the list `id` on `arguments`' `args` as one `verity run --on MACHINE` for each machine its
    configuration names (`machine_bindings` over `deployment`'s files), all started at once on this host, each with its
    own state, the roles meeting over loopback TCP -> each machine's exit code, and each role's run summary."""
    each = machine_bindings(*deployment(id, args, phase, out, config, devices), out / MACHINES)
    children = {m: subprocess.Popen([*VERITY, "run", str(c), "--on", m, "--bindings", str(b), "--state",
                                     str(c.parent / "state")], cwd=ROOT, start_new_session=True)
                for m, (c, b) in each.items()}
    codes = waited(children)
    return codes, {r: s for c, _ in each.values() for r, s in summaries(c.parent / "state").items()}


def accepted(r: RunResult) -> bool:
    return r.status == "completed" and r.outcomes.get("verifier") == ACCEPT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("list", choices=sorted(NAMES))
    ap.add_argument("--out", type=Path, help="where the epoch's files are written (default: a temporary directory)")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--apart", action="store_true", help="each party in a process of its own, over loopback TCP")
    how.add_argument("--by-machine", action="store_true", help="as --apart, by one `verity run --on MACHINE` for each "
                     "machine the configuration names, each with its own bindings and state")
    ap.add_argument("--served", type=Path, metavar="D", help="the epoch served in the serve directory D, in the served "
                    "layout (`served`), whose run before serving left the verifier's state in OUT/verifier (with --out)")
    ap.add_argument("--audit", nargs=3, metavar=("REGISTERED", "RUN", "DESIGN"), help="with --served: first audit the "
                    "one window D holds committed (v3c-w*/window), chained after Pearl+'s window record of D: "
                    "REGISTERED pins the weights it reads, RUN is its serve's run root and DESIGN the sampling design "
                    "its record registers")
    ap.add_argument("--tmpl-unit-bin", type=Path, metavar="FILE", help="with --audit: a built flock-tmpl-unit, which "
                    "places each member's unit; without it the audit interprets that program, too slow at a served "
                    "model's size")
    ap.add_argument("--config", type=Path, metavar="FILE", help="the list's configuration, whose auditor's parameters "
                    "the epoch is held to and which --apart runs (default: the list's in benchmarks/runs/)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--interleaved", action="store_true", help="SPOT's window is two_members' interleaved one, whose "
                       "one inference block holds three units: give a --config whose Γ covers them")
    which.add_argument("--adapter", choices=sorted(SM.FORMS), metavar="FORM", help="SPOT's window is the vLLM adapter's "
                       f"own served window (served_small's) in the form FORM, one of {', '.join(sorted(SM.FORMS))}; "
                       "without --config the policy's α and Γ are read off its division, and the run reads the list's "
                       "configuration at them")
    ap.add_argument("--from-division", action="store_true", help="the policy's α and Γ are read off the window's own "
                    "division, and the run reads the list's configuration at them: a size of the run, no security "
                    "setting; not with --config")
    a = ap.parse_args(argv)
    if a.served and (a.interleaved or a.adapter):
        ap.error("--served reads the window the serve directory holds: not with --interleaved or --adapter")
    if a.from_division and a.config is not None:
        ap.error("--from-division reads the policy's α and Γ off the window: not with --config, which states them")
    if a.from_division and not (a.served or a.adapter):
        ap.error("--from-division is for a window the run doesn't size: give --served or --adapter")
    if a.audit and not a.served:
        ap.error("--audit audits the window a serve directory holds: give --served")
    if a.tmpl_unit_bin and not a.audit:
        ap.error("--tmpl-unit-bin is the audit's placement program: give --audit")
    if a.served and not a.out:
        ap.error("--served reads the verifier's state the run before serving left in OUT/verifier: give --out")
    id, seconds, apart, codes = NAMES[a.list], {}, a.apart or a.by_machine, None
    with contextlib.ExitStack() as stack:
        out = a.out or Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="lists-")))
        out.mkdir(parents=True, exist_ok=True)
        t = clock()
        try:
            if apart and id == REMOTE:
                registration_run(out / REGISTRATION, out / VERIFIER_STATE)
            at_window = a.from_division or (a.adapter is not None and a.config is None)
            policy = None if at_window else auditor(id, a.config)[SC.INFERENCE_ONLY]
            if a.audit:
                audit_served(a.served, out / "flock-circuit", Path(a.audit[0]), *a.audit[1:], tmpl_unit=a.tmpl_unit_bin)
            epoch = (served(a.served, kept_of(out / VERIFIER_STATE), DIVISION if at_window else policy) if a.served else
                     phase(out, out / VERIFIER_STATE if apart else None, policy, a.interleaved, a.adapter,
                           functools.partial(before_run, out / BEFORE, out / VERIFIER_STATE) if apart else None))
            if policy is None:
                a.config = at_division(id, epoch, out)
            devices = out / DEVICES if apart and id == ONSITE else None
            args = arguments(id, epoch, devices, a.config, out / VERIFIER_STATE if apart else None,
                             functools.partial(setup_run, out / SETUP, out / VERIFIER_STATE) if apart else None)
        except TM.Missing as e:
            print(f"lists: {e}", file=sys.stderr)
            return 1
        seconds["phase"] = clock() - t
        t = clock()
        protocol = built(id)
        seconds["build"] = clock() - t
        t = clock()
        if apart:
            if a.by_machine:
                codes, each = run_by_machine(id, args, epoch, out, a.config, devices)
                rc = next((c for c in codes.values() if c), 0)
            else:
                rc, each = run_apart(id, args, epoch, out, a.config, devices)
            outcomes = {p: s["outcomes"][p] for p, s in each.items()}
            ok = rc == 0 and outcomes.get("verifier") == ACCEPT
        else:
            r = run_list(id, protocol, args)
            outcomes, ok = r.outcomes, accepted(r)
        seconds["run"] = clock() - t
    print(json.dumps({"list": id, "outcomes": outcomes, **({"machines": codes} if codes is not None else {}),
                      "seconds": {k: round(v, 1) for k, v in seconds.items()}}, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
