"""The memory specs' runs the loop's benchmark makes, each with the spec, the run's configuration and what each party's
machine gives it: PoUS's run (`PousVerifier.RunSpec`), the wipe's (`MemoryAttester.WipeSpec`) and PoUB's P2 run
(`Poub.P2RunSpec`), under the test signers' schemes. The prover's process (`verity.runtime.process`) imports it by name
and reads the run it is in from `ENV`, whose protocol is the module's `PROTOCOL`."""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import verity_difftest as D
from verity_config.settings import of

from verity.runtime import loop

ROOT = Path(__file__).resolve().parents[2]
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
    """One run: its spec, its configuration, and what each party's machine gives it (`capabilities`)."""

    kind: str
    size: dict
    spec: loop.Hosted
    config: dict
    out: Path

    def capabilities(self, party: str) -> dict[str, Any]:
        return CAPABILITIES[self.kind](self, party)

    @property
    def protocol(self):
        return loop.protocol(self.spec)


def _config(spec: loop.Hosted, params: dict, statement: Any) -> dict:
    return {"protocol": spec.id, "params": {"params": params, "statement": statement},
            "party": [{"name": p, "machine": "local"} for p in spec.parties]}


def _pous_point(size: dict):
    from verity.protocols.accounting.memory.pous.verifier import period
    return period.point_for(size["store"], period.W, period.C0, k=size["challenges"], limit_ns=size["limit_ns"])


@functools.cache
def _pous_store(store: int, challenges: int, limit_ns: int):
    from verity.protocols.accounting.memory.pous.prover import period_prover
    point = _pous_point({"store": store, "challenges": challenges, "limit_ns": limit_ns})
    return point, period_prover.setup_store(bytes(i % 256 for i in range(store)), SECRET, point)


def pous(size: dict, out: Path) -> Case:
    """PoUS's run at the small point (`period.W`, 128-byte blocks), a store of `size["store"]` bytes,
    `size["challenges"]` timed rounds within `size["limit_ns"]` after `size["warmups"]` warm-ups."""
    _paths()
    from test_run import LEAN

    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.verifier import period
    M = _signers()
    spec = loop.Hosted.of((str(D.build(LEAN, "pous-run-protocol")), "--test", "spec"), mc.TEST_PREFIX + period.PROTOCOL)
    point, held = _pous_store(size["store"], size["challenges"], size["limit_ns"])
    signer = M.test_signer(M.SECRETS[0], 2, 1)
    params = {"point": period.point_json(point), "setup": held.published.to_json(),
              "trusted": [signer.public_key.hex()], "warmups": size["warmups"]}
    return Case("pous", size, spec, _config(spec, params, {"profile": period.profile(point),
                                                           "public": period.certify(point)}), out)


def _pous_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.prover import period_prover
    if party == ATTESTER:
        M = _signers()
        return {"programs": {case.spec.id: mc.programs(M.test_signer(M.SECRETS[0], 2, 1))}}
    if party != "prover":
        return {}
    _, held = _pous_store(case.size["store"], case.size["challenges"], case.size["limit_ns"])
    programs = period_prover.programs(held)

    def evidence(session: bytes) -> bytes:
        made = programs["evidence"](session)
        (case.out / "evidence.json").write_bytes(made)
        return made

    return {"programs": {case.spec.id: {**programs, "evidence": evidence}}}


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


def wipe(size: dict, out: Path) -> Case:
    """The wipe's run: a fill of `size["labels"]` labels, `size["reads"]` reads, each within `size["limit_ns"]`."""
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
    from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
    M = _signers()
    spec = loop.Hosted.of((str(D.build(M.PACKAGE, "wipe-protocol-test")), "spec"), mc.TEST_PREFIX + WP.PROTOCOL,
                          max_body=1 << 28)
    p = _wipe_params(size)
    signer = M.test_signer(M.SECRETS[0], 2, 1)
    params = {"k": p.k, "labels": p.labels, "limit_ns": p.limit_ns, "server": b"n0".hex(),
              "tiers": [[t, b] for t, b in p.tiers], "trusted": [signer.public_key.hex()]}
    statement = {"profile": WP.profile(p, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(p)}
    return Case("wipe", size, spec, _config(spec, params, statement), out)


def _wipe_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.prover import wipe_prover
    if party == ATTESTER:
        M = _signers()
        return {"programs": {case.spec.id: mc.programs(M.test_signer(M.SECRETS[0], 2, 1))}}
    if party != "prover":
        return {}
    programs = wipe_prover.programs(_wipe_params(case.size))
    ack = programs["ack"]

    def acked(fill: bytes) -> bytes:
        done = ack(fill)
        (case.out / "acked").write_text(str(len(fill)))
        return done

    return {"programs": {case.spec.id: {**programs, "ack": acked}}}


def _p2():
    _paths()
    return _module("loop_p2_run_spec", MEMORY / "poub/verifier/lean/test_p2_run_spec.py")


@functools.cache
def _p2_store():
    """`test_p2_party`'s store: its fixtures' 9-unit `C*` and registration."""
    T = sys.modules.get("test_p2_party") or _module("test_p2_party", MEMORY / "poub/verifier/lean/test_p2_party.py")
    return T.store.__wrapped__()


def p2(size: dict, out: Path) -> Case:
    """PoUB's P2 run at the auditor's session `size["session"]` (`p2_parties.SESSION` where it names none)."""
    from verity.protocols.accounting.memory.poub.verifier import p2_case, p2_parties
    S = _p2()
    package = S.PACKAGE
    spec = loop.Hosted.of((str(D.build(package, p2_case.EXE)), "spec"), p2_parties.ID)
    store = _p2_store()
    reg, auditor = store.registration, size.get("session") or p2_parties.SESSION
    params = {"auditor": auditor, "not_before_ns": 0, "registration": p2_parties.registration_json(reg),
              "store_root": reg.root.hex(), "trusted": [S.signer().public_key.hex()]}
    return Case("p2", size, spec, _config(spec, params, S.statement(reg, auditor)), out)


def _p2_capabilities(case: Case, party: str) -> dict[str, Any]:
    from verity.protocols.accounting.memory.poub.prover import p2_party_prover
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    S = _p2()
    if party == ATTESTER:
        return {"programs": {case.spec.id: mc.programs(S.signer())}}
    if party != "prover":
        return {}
    return {"programs": {case.spec.id: p2_party_prover.programs(S.Prover(_p2_store(), S.Clock()))}}


CASES = {"pous": pous, "wipe": wipe, "p2": p2}
CAPABILITIES = {"pous": _pous_capabilities, "wipe": _wipe_capabilities, "p2": _p2_capabilities}


@functools.cache
def here() -> Case:
    """The run `ENV` names, in the prover's process."""
    said = json.loads(of(__file__).get(ENV))
    return CASES[said["kind"]](said["size"], Path(said["out"]))


def capabilities(party: str) -> dict[str, Any]:
    return here().capabilities(party)


def __getattr__(name: str):
    if name == "PROTOCOL":
        return here().protocol
    raise AttributeError(name)
