#!/usr/bin/env python3
"""One run of remote's list or onsite's (`Core.Remote.V1.list`, `Core.Onsite.list`, which `product spec` hosts), built
from its id (`verity.build.build`), every party on the runtime's one loop, on a CPU at cheap public
parameters; prints one JSON line (the list's id, each party's outcome, the seconds of each stage) and exits 0 where the
verifier's bit is accept. With `--apart`, the run is `verity run`'s (`verity_cli.run.run_main`) of the list's
configuration in `benchmarks/runs/` with the bindings written here (`deployment`): each party, and each subparty, in a
process of its own, the processes meeting over loopback TCP, on real clocks and the operating system's coins.

    verity bench lists remote|onsite [--out DIR] [--apart] [--served D] [--config FILE]
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import verity_difftest as D
from verity import build as K
from verity.channel import canonical
from verity.commitments import docket_digest as DD
from verity.protocol import ProtocolDef
from verity.runtime import loop
from verity.runtime.runner import RunResult, run
from verity_cli import pearl_plus as PP
from verity_cli import run as R

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ONE_STAGE = ROOT / "benchmarks" / "one_stage"
sys.path[:0] = [str(ONE_STAGE), str(ROOT / "benchmarks" / "prove_path"),
                str(ROOT / "verity/protocols/accounting/compute/pouw/prover/clear")]
import served_cases as SC  # noqa: E402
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
TABLE = "tied-table/0"
#: the rate that samples both members: a template is a stratum, and the table's reader is sampled like any proof block
RATE = "stratified-rate:1/1"
#: the network attester's monitoring period: `period_case`'s smallest accepted one
PERIOD_CASE = ("rows-honest", 0)
ACCEPT = {"outcome": {"bit": True, "reason": None}, "refused": None}
#: Pearl+'s entry's prover role, whose device is Pearl+'s prover's (`verity_cli.pearl_plus`), with its data file
PEARL_ROLE, PEARL_BINDING, PEARL_DEVICE = "prover-work", "verity_cli.pearl_plus:capabilities", "pearl_device.json"
#: every role's address in a run by `verity run`, which binds a port for each
LOOPBACK = "127.0.0.1:0"
#: under `--apart`, onsite's memory entries' devices, from the epoch's directory: the adapter's store, and each memory
#: role's device data and the memory attester's device directories
DEVICES = "memory"
#: the memory entries' prover roles' device, and the memory attester's
MEMORY_BINDING = "verity_cli.memory:capabilities"
ATTESTER_BINDING = "verity.protocols.accounting.memory.pous.attester.loop_device:device"
#: each memory entry by its name in `ENTRIES`, and its kind in `verity_cli.memory`
KINDS = {"space": "pous", "bandwidth": "p2", "wipe": "wipe"}
#: the adapter's store: its scheme, the node it is registered under, and the auditor's coin its salt is drawn from
SCHEME, NODE, STORE_COIN = "p2-16448/v4", b"lists/node", bytes([0xA5]) * 32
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


def phase(tmp: Path, state: Path | None = None, policy: dict | None = None) -> tuple:
    """One epoch up to a list's run, made on this machine in `tmp` in the served layout (`served`'s) and read back by
    `served`. It opens with one run of Pearl+'s spec before the epoch is served, the verifier's state directory `state`
    where it has one (`RS.salted`), and the device serves one pass under the coin that run opens; W is Pearl+'s window
    record over it. The window is `two_members`' two members tied to W, its docket R chained right after W, both members
    sampled and proved on a local challenger's coins. Refuses with `two_members.Missing` where a binary the audit needs
    is not on this machine."""
    (built_here := tmp / "flock-circuit").mkdir(exist_ok=True)
    binaries = TM.binaries(built_here)
    device = SD.Device(tmp / PEARL / WINDOW, loop.frame, canonical)
    kept: dict = {}
    coins, opening = RS.salted(str(D.build(PEARL_PLUS_PACKAGE, "pouw-pearlplus")), RS.fixed_root(tmp / "root"),
                               SALT_SEED, kept, state)
    w = RS.serve(device, coins, opening)

    audited = tmp / f"v3c-{WINDOW}"
    window = TM.window(audited / "window", own=TABLE, tie=w)
    (wfile := tmp / W_RECORDS / WINDOW / "registration.json").parent.mkdir(parents=True, exist_ok=True)
    wfile.write_text(json.dumps(w))
    rc, row, _, said = TM.audit(audited, window, binaries, "--deployed-key", "--tie", str(wfile), design=RATE)
    _need(rc == 0 and row.get("ok") is True and row["draw"] == [0, 1], said)
    return served(tmp, kept, policy)


def served(d: Path, kept: dict, policy: dict | None = None) -> tuple:
    """One epoch up to a list's run, from the serve directory `d` in the served path's layout -> the prover's device,
    which holds W and the digest of R; the verifier's kept store `kept`, which holds the salt session's commitment; and
    the policy's and SPOT's cases (`_case`). `d` holds Pearl+'s one retained epoch of window k (``pearl/wk/``:
    ``served.json``, ``coins.json``, ``pass-NNNNN/``), its window record W (``pearlplus/wk/registration.json``), and the
    window's records audit, tied to W, under ``v3c-w*/audit``; the cases are `served_cases`' of that audit
    (``--serve-dir``), the policy's at the auditor's α and Γ (`policy`, default remote's configuration's) on the log of
    records before R, walked back from R."""
    policy = auditor(REMOTE)[SC.INFERENCE_ONLY] if policy is None else policy
    epochs = sorted(d.glob(f"{PEARL}/w*"))
    _need(len(epochs) == 1, f"{d} holds {len(epochs)} of Pearl+'s retained epochs ({PEARL}/w*), not one")
    device = PP.device(epochs[0], json.loads((d / W_RECORDS / epochs[0].name / "registration.json").read_text()))
    w = device.w

    cases = d / "private" / "cases"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        _need(SC.main(["--serve-dir", str(d), "--private", str(cases), "--alpha", "/".join(map(str, policy["alpha"])),
                       "--gamma", str(policy["gamma"])]) == 0, out.getvalue()[-4000:])
    made = [json.loads(x[5:]) for x in out.getvalue().splitlines() if x.startswith("CASE ")]
    verdicts = {c["protocol"]: c["verdict"] for c in made}
    _need(all(verdicts.get(p) == "accept" for p in (SC.V1, SC.SAMPLED, SC.INFERENCE_ONLY)), verdicts)
    policy, sampled = _case(cases / SC.DIRS[SC.INFERENCE_ONLY]), _case(cases / SC.DIRS[SC.SAMPLED])
    _need(json.loads(bytes.fromhex(policy[0]["commitment"]))["previous"] == DD.digest(w), "R is not chained after W")
    device.record = policy[1]["commitment"]
    _need(sampled[1]["commitment"] == device.record, "SPOT's case and the policy's name two records")
    return device, kept, policy, sampled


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


def taken(id: str, ids: list[str], params: list) -> tuple[list, dict]:
    """Each entry's parameters, by its id in `ids`, less what it takes from the list `id`'s statement, as the list
    answers it (`Core.Hosted.takes`), and what serving made, by its name there, each value once; an entry made at
    another value of a name is refused."""
    out, said, listed = [], {}, hosted(id).ask("takes")
    for e, p in zip(ids, params, strict=True):
        takes = listed.get(e, {})
        for key, name in takes.items():
            _need(name not in said or said[name] == p[key], f"{e}: its {key} is not the {name} another entry states")
            said[name] = p[key]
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


def programs(id: str, device: SD.Device, record: dict, devices: bool = False) -> dict[str, dict]:
    """Each party's programs on the list `id`, by the id of the spec that names them: the prover's device's, the
    auditor's device's over the challenger's record `record` (`verifier_programs`), and on site's the network period's
    (`period_case`'s smallest accepted one) and, unless the memory entries run on their `devices`, the memory list's
    committed store's, which are the same in every process that builds them."""
    verifier = verifier_programs(record)
    if id == REMOTE:
        return {"prover": device.programs(), "verifier": verifier}
    ML, NR = _neighbours()
    period = NR.PC.build(*PERIOD_CASE, small=True)
    evidence = json.loads(bytes.fromhex(period["evidence"]))
    *_, memory_prover, memory_attester = ({}, {}) if devices else ML.entries()
    return {"prover": {NR.PC.ID: NR.prover_programs(bytes.fromhex(period["commitment"]), evidence),
                       **device.programs(), **memory_prover},
            "verifier": verifier, NETWORK: {NR.PC.ID: NR.attester_programs(evidence)}, MEMORY: memory_attester}


def adapter_store(point: dict, path: Path) -> object:
    """The adapter's store (`weight_store.Store`) of one int8 tensor that fills every block of `point`, a PoUS point
    as a configuration states it, encoded on the CPU (`weight_store.geometry` so narrowed while it encodes) and pickled
    at `path`."""
    import dataclasses
    import pickle

    import torch

    from verity.protocols.accounting.memory.pous.prover import weight_store
    from verity.protocols.accounting.memory.pous.verifier import period as pous

    q = point["params"]
    geometry = weight_store.geometry
    narrow = dataclasses.replace(geometry(SCHEME), blocks_per_segment=q["blocks_per_segment"])
    _need((narrow.w, narrow.c0) == (q["w"], q["c0"]), f"{SCHEME} is not at the point {q}")
    n = (q["blocks_per_segment"] * q["segments"] - 1) * narrow.payload_bytes + 1
    w = {"w": torch.randint(-128, 128, (n,), dtype=torch.int8, generator=torch.Generator().manual_seed(7))}
    weight_store.geometry = lambda _scheme: narrow
    try:
        layout, commitment = weight_store.commit(SCHEME, w)
        store = weight_store.encode(layout, w, commitment, weight_store.salt(STORE_COIN, commitment), "lists", None)
    finally:
        weight_store.geometry = geometry
    store.point = dataclasses.replace(store.point, k=point["k"], limit_ns=point["limit_ns"])
    _need(pous.point_json(store.point) == point, f"the store is at {pous.point_json(store.point)}, not {point}")
    path.write_bytes(pickle.dumps(store))
    return store


def memory_devices(d: Path, config: Path | None = None) -> tuple[list[dict], dict[str, dict], str]:
    """Space's, bandwidth's and the wipe's entries of onsite's list on their devices in `d` -> each one's parameters, in
    that order; what each one's check publishes, by id; and the store's root, hex. The store is the adapter's
    (`adapter_store`) at the configuration's point, and each memory role's device data is `d`'s ``ROLE.json`` (a prover
    role's, `verity_cli.memory`'s) or ``ROLE/device.toml`` (the memory attester's, `loop_device`'s): each attester role
    has a device directory of its own (`device_dir`), its key pinned for it in its entry's spec, since such a key signs
    at its one leaf."""
    from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth
    from verity.protocols.accounting.memory.poub.verifier import p2_parties
    from verity.protocols.accounting.memory.pous.verifier import period as pous
    from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
    from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP

    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from tests.verity.protocols.accounting.memory.pous.attester import device_dir as DV

    ML, _ = _neighbours()
    P2 = ML.R.module("p2_run_spec", ML.POUB_TESTS / "test_p2_run_spec.py")
    d.mkdir(parents=True, exist_ok=True)
    tables, ids = auditor(ONSITE, config), {"space": pous.PROTOCOL, "bandwidth": p2_parties.ID, "wipe": WP.PROTOCOL}
    store = adapter_store(tables[pous.PROTOCOL]["point"], d / "store.pickle")
    reg = bandwidth.Held(store, NODE).registration
    keys = {}
    for e, id in ids.items():
        role = f"{MEMORY}-{e}"
        keys[e] = DV.made(d / role / "device", role.encode()).hex()
        DV.data(d / role / "device.toml", "device", [id], bytes.fromhex(keys[e]), party=role)
    DV.data(d / MEMORY / "device.toml", "device", list(ids.values()), DV.made(d / MEMORY / "device", b"memory"))
    w = tables[WP.PROTOCOL]
    wipe = sw.WipeParams(w["labels"], w["k"], 1, w["limit_ns"], tuple((t, b) for t, b in w["tiers"]))
    point, setup, audit = pous.point_json(store.point), store.published().to_json(), ML.AUDIT.hex()
    params = [{"audit": audit, "point": point, "setup": setup, "trusted": [keys["space"]],
               "warmups": tables[pous.PROTOCOL]["warmups"]},
              {"audit": audit, "auditor": tables[p2_parties.ID]["auditor"], "node": NODE.hex(), "not_before_ns": 0,
               "point": point, "setup": setup, "trusted": [keys["bandwidth"]]},
              {"audit": audit, **w, "trusted": [keys["wipe"]]}]
    outputs = {pous.PROTOCOL: {"profile": pous.profile(store.point), "public": pous.certify(store.point)},
               p2_parties.ID: P2.statement(reg, tables[p2_parties.ID]["auditor"]),
               WP.PROTOCOL: {"profile": WP.profile(wipe, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(wipe)}}
    for e, kind in KINDS.items():
        mine = {"kind": kind, "id": ids[e], "store": str(d / "store.pickle"), "node": NODE.hex(),
                "wipe": {k: w[k] for k in ("labels", "k", "limit_ns", "tiers")}}
        (d / f"prover-{e}.json").write_text(json.dumps(mine))
    return params, outputs, store.root.hex()


def arguments(id: str, phase: tuple, devices: Path | None = None, config: Path | None = None) -> tuple[list, dict]:
    """The list `id`'s run on `phase` -> its entries' parameters and each party's capabilities. The prover's input
    opens with the statement it says as the run's first message (`loop.adaptive`): what each entry's check publishes, by
    id, the values the entries name alike, and what serving made, by its name (`taken`). Onsite's adds communication's entry, network attestation's run over
    `period_case`'s smallest accepted monitoring period, and space's, bandwidth's and the wipe's on the memory list's
    committed store, or on their devices in `devices` (`memory_devices`, at the configuration `config`'s point). The
    auditor's device answers SPOT's run's coins (`verifier_programs`), and the verifier's device keeps what it kept in
    the run before serving (`phase`)."""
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
        (space, bandwidth, wiped), memory, store = memory_devices(devices, config)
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
    """What `role`'s device gives it, in a process of its own, from the file `device` that `deployment` writes: its
    party's. The prover's device is rebuilt from its epoch's directory (`pearl_plus.device`), with its input; every other
    party's programs (`programs`), the auditor's device's over the challenger's record the file holds."""
    d = json.loads(Path(device).read_text())
    party = roles(d["list"])[role]
    prover = PP.device(Path(d["device"]["epoch"]), d["device"]["w"], d["device"]["record"])
    given = {"given": bytes.fromhex(d["given"])} if party == "prover" else {}
    return {"programs": programs(d["list"], prover, d["coins"], d.get("devices", False)).get(party, {}), **given}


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
    (`capabilities`, from the file `device.json` written here; Pearl+'s entry's prover role's, `PEARL_BINDING`, from
    `PEARL_DEVICE`), the verifier's state directory (`VERIFIER_STATE`, where
    the run before serving left what its device keeps), and the prover's and the memory attester's subparties
    (`subparties`), each at loopback's port 0. With `devices`, each memory entry's roles are bound to its devices there
    (`memory_devices`): the prover's to `MEMORY_BINDING`, the memory attester's to `ATTESTER_BINDING`."""
    params, given = args
    device = phase[0]
    (out / "device.json").write_text(json.dumps({
        "list": id, "given": given["prover"]["given"].hex(), "coins": coins_record(phase),
        "device": {"epoch": str(device.tmp), "w": device.w, "record": device.record}, "devices": devices is not None}))
    (out / PEARL_DEVICE).write_text(json.dumps({"epoch": str(device.tmp), "w": device.w, "record": device.record,
                                                "given": given["prover"]["given"].hex()}))
    (out / "params.json").write_text(json.dumps({"params": bound(id, params, config)}))
    path, cfg = configuration(id, config)
    for p in cfg["party"]:
        p["address"] = LOOPBACK
    (config := out / path.name).write_text(K.render(cfg))
    lines = ['params = "params.json"', f"path = [{json.dumps(str(HERE))}]"]
    def binding(role: str) -> list[str]:
        entry = role.split("-", 1)[-1]
        if devices is None or (role != MEMORY and entry not in KINDS):
            return []
        if role.startswith("prover-"):
            mine = json.loads((devices / f"{role}.json").read_text())
            (devices / f"{role}.json").write_text(json.dumps({**mine, "given": given["prover"]["given"].hex()}))
            return [f'device = "{MEMORY_BINDING}"', f'data = "{(devices / f"{role}.json").relative_to(out)}"']
        return [f'device = "{ATTESTER_BINDING}"', f'data = "{(devices / role / "device.toml").relative_to(out)}"']

    for p in PARTIES[id]:
        lines += ["", f"[party.{p}]", *(binding(p) or ['device = "run:capabilities"', 'data = "device.json"'])]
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
    summaries = {}
    for f in sorted((state / "logs").glob("*.out")):
        if lines := f.read_text().strip().splitlines():
            summaries[f.stem] = json.loads(lines[-1])
    return rc, summaries


def accepted(r: RunResult) -> bool:
    return r.status == "completed" and r.outcomes.get("verifier") == ACCEPT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("list", choices=sorted(NAMES))
    ap.add_argument("--out", type=Path, help="where the epoch's files are written (default: a temporary directory)")
    ap.add_argument("--apart", action="store_true", help="each party in a process of its own, over loopback TCP")
    ap.add_argument("--served", type=Path, metavar="D", help="the epoch served in the serve directory D, in the served "
                    "layout (`served`), whose run before serving left the verifier's state in OUT/verifier (with --out)")
    ap.add_argument("--config", type=Path, metavar="FILE", help="the list's configuration, whose auditor's parameters "
                    "the epoch is held to and which --apart runs (default: the list's in benchmarks/runs/)")
    a = ap.parse_args(argv)
    if a.served and not a.out:
        ap.error("--served reads the verifier's state the run before serving left in OUT/verifier: give --out")
    id, seconds = NAMES[a.list], {}
    with contextlib.ExitStack() as stack:
        out = a.out or Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="lists-")))
        out.mkdir(parents=True, exist_ok=True)
        t = clock()
        try:
            policy = auditor(id, a.config)[SC.INFERENCE_ONLY]
            epoch = (served(a.served, kept_of(out / VERIFIER_STATE), policy) if a.served else
                     phase(out, out / VERIFIER_STATE if a.apart else None, policy))
            devices = out / DEVICES if a.apart and id == ONSITE else None
            args = arguments(id, epoch, devices, a.config)
        except TM.Missing as e:
            print(f"lists: {e}", file=sys.stderr)
            return 1
        seconds["phase"] = clock() - t
        t = clock()
        protocol = built(id)
        seconds["build"] = clock() - t
        t = clock()
        if a.apart:
            rc, summaries = run_apart(id, args, epoch, out, a.config, devices)
            outcomes = {p: s["outcomes"][p] for p, s in summaries.items()}
            ok = rc == 0 and outcomes.get("verifier") == ACCEPT
        else:
            r = run_list(id, protocol, args)
            outcomes, ok = r.outcomes, accepted(r)
        seconds["run"] = clock() - t
    print(json.dumps({"list": id, "outcomes": outcomes, "seconds": {k: round(v, 1) for k, v in seconds.items()}},
                     default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
