"""The memory specs' runs the loop's benchmark (`benchmarks/loop/run.py`) makes, each a `Run` of `RUNS` with its sizes,
the spec, the run's configuration, its statement and what each party's machine gives it: PoUS's run (`PousVerifier.RunSpec`), the
wipe's (`MemoryAttester.WipeSpec`) and PoUB's P2 run (`Poub.P2RunSpec`), under the test signers' schemes, the wipe's on
its device over host memory (`wipe-devices`: `wipe_device` over a `wipe_store.StoreProver`, its served fill 1 GiB in
messages of the spec's largest chunk, and as many reads as the runtime's largest coins message
(`verity.runtime.sources.COINS`) holds the coins of), and P2's run on the devices a deployment binds (`p2-devices`: `p2_device` over
the adapter's store, `loop_device`). The benchmark
loads it by file; the prover's process (`verity.runtime.process`) imports it by name and reads the run it is in from
`ENV`, whose protocol is the module's `PROTOCOL`. Each spec is served with its statement said in the run
(`adaptive`)."""

from __future__ import annotations

import functools
import importlib.util
import json
import pickle
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import verity_difftest as D
from verity_config.settings import of

from verity.runtime import loop

ROOT = Path(__file__).resolve().parents[3]
MEMORY = ROOT / "tests/verity/protocols/accounting/memory"
#: the test modules whose signers, stores and statements the runs take, and the directories they import beside them
TESTS = [MEMORY / "pous/verifier/check", MEMORY / "pous/verifier", MEMORY / "pous/attester/lean",
         MEMORY / "poub/verifier/lean"]
ENV = "VERITY_LOOP_RUN"
"""What the prover's process reads of its run: JSON ``{"kind", "size", "out"}``."""
ATTESTER = "memory"
SECRET = b"the verifier's secret"


def _paths() -> None:
    for d in TESTS:
        if str(d) not in sys.path:
            sys.path.append(str(d))


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


@functools.cache
def _signers():
    """`mc_cases`, its test signer's session logs in a directory of this process's own."""
    _paths()
    import mc_cases as M
    if M.ts.DIR is None:
        M.ts.DIR = Path(tempfile.mkdtemp(prefix="verity-loop-signer-"))
    return M


@dataclass(frozen=True)
class Case:
    """One run: its spec, its configuration, its statement, and what each party's machine gives it (`capabilities`),
    the prover the statement and then its input (`loop.adaptive`). `id` is the spec's own id, which its devices'
    functions are under."""

    run: Run
    size: dict
    spec: loop.Hosted
    config: dict
    out: Path
    statement: Any
    id: str

    def capabilities(self, party: str) -> dict[str, Any]:
        machine = self.run.capabilities(self, party)
        if party != loop.PROVER:
            return machine
        return {**machine, "given": loop.adaptive(self.statement, machine.get("given", b""))}

    @property
    def protocol(self):
        return loop.protocol(self.spec)


def adaptive(id: str) -> str:
    """The id of the spec `id` with its statement said in the run."""
    return f"adaptive({id})"


def _config(spec: loop.Hosted, params: Any) -> dict:
    return {"protocol": spec.id, "params": {"params": params},
            "party": [{"name": p, "machine": "local"} for p in spec.parties]}


#: the audit's binding each run's session id is derived from
AUDIT = bytes(range(64))


def _session_log():
    """A memory attester's session log of its own, with no id used."""
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    path = Path(tempfile.mkdtemp()) / "sessions"
    mc.SessionLog.create(path)
    return mc.SessionLog(path)


def _pous_point(size: dict):
    from verity.protocols.accounting.memory.pous.verifier import period
    return period.point_for(size["store"], period.W, period.C0, k=size["challenges"], limit_ns=size["limit_ns"])


@functools.cache
def _pous_store(store: int, challenges: int, limit_ns: int):
    from verity.protocols.accounting.memory.pous.prover import period_prover
    point = _pous_point({"store": store, "challenges": challenges, "limit_ns": limit_ns})
    return point, period_prover.setup_store(bytes(i % 256 for i in range(store)), SECRET, point)


def pous(run: Run, size: dict, out: Path) -> Case:
    """PoUS's run at the small point (`period.W`, 128-byte blocks), a store of `size["store"]` bytes,
    `size["challenges"]` timed rounds within `size["limit_ns"]` after `size["warmups"]` warm-ups."""
    _paths()
    from test_run import LEAN

    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.verifier import period
    M = _signers()
    id = mc.TEST_PREFIX + period.PROTOCOL
    spec = loop.Hosted.of((str(D.build(LEAN, "pous-run-protocol")), "--test", "spec"), adaptive(id))
    point, held = _pous_store(size["store"], size["challenges"], size["limit_ns"])
    signer = M.test_signer(M.SECRETS[0], 2, 1)
    params = {"audit": AUDIT.hex(), "point": period.point_json(point), "setup": held.published.to_json(),
              "trusted": [signer.public_key.hex()], "warmups": size["warmups"]}
    statement = {"profile": period.profile(point), "public": period.certify(point)}
    return Case(run, size, spec, _config(spec, params), out, statement, id)


def _pous_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.prover import period_prover
    if party == ATTESTER:
        M = _signers()
        return {"programs": {case.id: mc.programs(M.test_signer(M.SECRETS[0], 2, 1), _session_log())}}
    if party != "prover":
        return {}
    _, held = _pous_store(case.size["store"], case.size["challenges"], case.size["limit_ns"])
    programs = period_prover.programs(held)

    def evidence(session: bytes) -> bytes:
        made = programs["evidence"](session)
        (case.out / "evidence.json").write_bytes(made)
        return made

    return {"programs": {case.id: {**programs, "evidence": evidence}}}


def rounds(case: Case) -> list[int]:
    """The attester's time of each timed answer of a PoUS run, `receipt_ns - send_ns` of each signed round, from the
    evidence the prover's device gave; none where it gave none."""
    path = case.out / "evidence.json"
    if not path.exists():
        return []
    return [e["receipt_ns"] - e["send_ns"] for e in json.loads(path.read_bytes())["session"]["signed"]["rounds"]]


def _wipe_params(size: dict):
    from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
    labels = size["labels"]
    return sw.WipeParams(labels, size["reads"], 1, size["limit_ns"], (("gpu", labels * sw.LABEL_BYTES),))


def wipe(run: Run, size: dict, out: Path) -> Case:
    """The wipe's run: a fill of `size["labels"]` labels in messages of `size["chunk"]`, `size["reads"]` reads, each
    within `size["limit_ns"]`."""
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
    from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
    M = _signers()
    id = mc.TEST_PREFIX + WP.PROTOCOL
    spec = loop.Hosted.of((str(D.build(M.PACKAGE, "wipe-protocol-test")), "spec"), adaptive(id), max_body=1 << 28)
    p = _wipe_params(size)
    signer = M.test_signer(M.SECRETS[0], 2, 1)
    params = {"audit": AUDIT.hex(), "chunk": size["chunk"], "fill": p.labels * sw.LABEL_BYTES, "k": p.k, "labels": p.labels,
              "limit_ns": p.limit_ns,
              "server": b"n0".hex(),
              "tiers": [[t, b] for t, b in p.tiers], "trusted": [signer.public_key.hex()]}
    statement = {"profile": WP.profile(p, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(p)}
    return Case(run, size, spec, _config(spec, params), out, statement, id)


def _wipe_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.prover import wipe_prover
    if party == ATTESTER:
        M = _signers()
        return {"programs": {case.id: mc.programs(M.test_signer(M.SECRETS[0], 2, 1), _session_log())}}
    if party != "prover":
        return {}
    programs = wipe_prover.programs(_wipe_params(case.size))
    ack = programs["ack"]

    def acked(fill: bytes) -> bytes:
        done = ack(fill)
        (case.out / "acked").write_text(str(len(fill)))
        return done

    return {"programs": {case.id: {**programs, "ack": acked}}}


def _wipe_devices_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.pous.prover import wipe_device, wipe_store
    if party != "prover":
        return _wipe_capabilities(case, party)
    store = wipe_store.StoreProver(_wipe_params(case.size), wipe_store.HostMemory())
    return {"programs": {case.id: wipe_device.programs(store)}}


def _p2():
    _paths()
    return _module("loop_p2_run_spec", MEMORY / "poub/verifier/lean/test_p2_run_spec.py")


@functools.cache
def _p2_store():
    """`test_p2_party`'s store: its fixtures' 9-unit `C*` and registration."""
    T = sys.modules.get("test_p2_party") or _module("test_p2_party", MEMORY / "poub/verifier/lean/test_p2_party.py")
    return T.store.__wrapped__()


def p2(run: Run, size: dict, out: Path) -> Case:
    """PoUB's P2 run at the auditor's session `size["session"]` (`p2_parties.SESSION` where it names none)."""
    from verity.protocols.accounting.memory.poub.verifier import p2_case, p2_parties
    S = _p2()
    package = S.PACKAGE
    spec = loop.Hosted.of((str(D.build(package, p2_case.EXE)), "spec"), adaptive(p2_parties.ID))
    store = _p2_store()
    reg, auditor = store.registration, size.get("session") or p2_parties.SESSION
    params = {"audit": AUDIT.hex(), "auditor": auditor, "not_before_ns": 0, **S.setup_params(reg),
              "trusted": [S.signer().public_key.hex()]}
    return Case(run, size, spec, _config(spec, params), out, S.statement(reg, auditor), p2_parties.ID)


def _p2_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.poub.prover import p2_party_prover
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    S = _p2()
    if party == ATTESTER:
        return {"programs": {case.id: mc.programs(S.signer(), _session_log())}}
    if party != "prover":
        return {}
    return {"programs": {case.id: p2_party_prover.programs(S.Prover(_p2_store(), S.Clock()))}}


#: the node the adapter's store is registered under in `p2-devices`
DEVICES_NODE = b"loop-devices/node"


def _devices():
    """The memory device tests' helpers (`loop_devices`, `device_dir`), by name from the repository's root."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from tests.verity.protocols.accounting.memory import loop_devices
    from tests.verity.protocols.accounting.memory.pous.attester import device_dir
    return loop_devices, device_dir


def _adapter_store(out: Path):
    """The adapter's store of 4 blocks (`loop_devices.store`), encoded by the run's process and pickled in `out`, which
    the prover's process loads."""
    path = out / "adapter-store.pickle"
    if not path.exists():
        path.write_bytes(pickle.dumps(_devices()[0].store(4)))
    return pickle.loads(path.read_bytes())


@functools.cache
def _attester() -> tuple[bytes, Path]:
    """The memory attester's public key and its device's data: a device directory of this process's own, the key
    pinned for P2's run."""
    from verity.protocols.accounting.memory.poub.verifier import p2_parties
    _, DD = _devices()
    d = Path(tempfile.mkdtemp(prefix="verity-loop-attester-"))
    public = DD.made(d / "device")
    return public, DD.data(d / "device.toml", "device", [p2_parties.ID], public)


def p2_devices(run: Run, size: dict, out: Path) -> Case:
    """P2's run at the auditor's session on the devices a deployment binds: the prover's `p2_device.programs` over the
    adapter's store, the memory attester's `loop_device.device`, its key at S1's deployed parameters under its pin."""
    from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth
    from verity.protocols.accounting.memory.poub.verifier import p2_parties
    L, _ = _devices()
    spec = L.hosted("p2")
    reg = bandwidth.Held(_adapter_store(out), DEVICES_NODE).registration
    auditor = size.get("session") or p2_parties.SESSION
    S = _p2()
    params = {"audit": AUDIT.hex(), "auditor": auditor, "not_before_ns": 0, **S.setup_params(reg),
              "trusted": [_attester()[0].hex()]}
    return Case(run, size, spec, _config(spec, params), out, S.statement(reg, auditor), p2_parties.ID)


def _p2_devices_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.poub.prover import p2_device
    from verity.protocols.accounting.memory.pous.attester import loop_device
    if party == ATTESTER:
        return loop_device.device(ATTESTER, str(_attester()[1]))
    if party != "prover":
        return {}
    return {"programs": {case.id: p2_device.programs(_adapter_store(case.out), DEVICES_NODE)}}


def _pous_served() -> dict:
    from verity.protocols.accounting.memory.pous.verifier import period
    return {"store": 128 * 126, "challenges": 320, "warmups": 8, "limit_ns": period.LIMIT_NS}


def _p2_session() -> dict:
    from verity.protocols.accounting.memory.poub.verifier import p2_parties
    return {"session": p2_parties.SESSION}


@dataclass(frozen=True)
class Run:
    """One of the benchmark's runs: its name in the output and `--only`, its served and smallest sizes (each link takes
    1 ms on the simulated clock at the smallest), its builder and each party's machine; `answers`: it reports each timed
    answer's time over repeated runs (`rounds`), with `shown` beside them; `fill`: it reports its fill's bytes a second,
    the fill being `size["labels"]` labels of 64 bytes."""

    name: str
    served: Callable[[], dict]
    small: Callable[[], dict]
    build: Callable[[Run, dict, Path], Case]
    capabilities: Callable[[Case, str], dict[str, Any]]
    answers: bool = False
    fill: bool = False
    shown: Callable[[dict], dict] = field(default=lambda size: {})

    def case(self, size: dict, out: Path) -> Case:
        return self.build(self, size, out)


def _pous_shown(size: dict) -> dict:
    from verity.protocols.accounting.memory.pous.verifier import period
    return {"block_bytes": period.W // 8, "blocks": size["store"] // 126}


#: PoUS's served size is `benchmarks/runs/onsite_full.toml`'s count of timed rounds, the warm-ups and the deployed limit,
#: over a store of 128 blocks of the small point: the registered point's setup takes far over a minute on a CPU
RUNS: tuple[Run, ...] = (
    Run("pous", _pous_served, lambda: {"store": 48, "challenges": 3, "warmups": 1, "limit_ns": 3_000_000},
        pous, _pous_capabilities, answers=True, shown=_pous_shown),
    Run("wipe", lambda: {"labels": 1 << 20, "chunk": 1 << 14, "reads": 2_152, "limit_ns": 20_000_000},
        lambda: {"labels": 4, "chunk": 3, "reads": 3, "limit_ns": 3_000_000},
        wipe, _wipe_capabilities, fill=True),
    Run("wipe-devices", lambda: {"labels": 1 << 24, "chunk": 1 << 14, "reads": 339, "limit_ns": 20_000_000},
        lambda: {"labels": 4, "chunk": 3, "reads": 3, "limit_ns": 3_000_000},
        wipe, _wipe_devices_capabilities, fill=True),
    Run("p2", _p2_session, _p2_session, p2, _p2_capabilities),
    Run("p2-devices", _p2_session, _p2_session, p2_devices, _p2_devices_capabilities),
)


@functools.cache
def here() -> Case:
    """The run `ENV` names, in the prover's process."""
    said = json.loads(of(__file__).get(ENV))
    run = next(r for r in RUNS if r.name == said["kind"])
    return run.case(said["size"], Path(said["out"]))


def capabilities(party: str) -> dict[str, Any]:
    return here().capabilities(party)


def __getattr__(name: str):
    if name == "PROTOCOL":
        return here().protocol
    raise AttributeError(name)
