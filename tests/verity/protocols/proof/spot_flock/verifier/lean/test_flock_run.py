"""Flock's run as a spec on the runtime (`VStar.FlockRun`, which `flock-run spec` hosts with its statement said first,
`Core.Hosted.asAdaptive`): the prover and the verifier each ask the Lean loop for their moves. The prover's device holds the statement's files and the real CPU prover's process
(`verity_flock.run_device`), every other byte is Lean's. One honest run of `plain_hidden.py`'s statement, the smallest
that runs, is accepted under the simulated clock. The prover is built by `check_build.sh bin`, which fetches nothing: on
a machine with no Flock checkout, not its Rust toolchain or not its crates the test skips, saying so. Each named refusal
is a `#guard` in the module, and each of the setup's refusals a statement can reach with the honest run's shape is a run
whose served files change in one place, refused at its last round with that refusal's message, which refuses the run. It takes over a minute, the prover's build and the statement's staging most of it: no
cheaper test holds the real prover's wire to the spec's order, its coin openings and the record the verifier builds.
SPOT over it (`VStar.SpotFlockRun`) runs the same statement at a level of `subset K` of its instances: the units the
prover proves are the ones the level's coins sample. With every coin the verifier's device's (`deviceSpec`), the
device is the live challenger's own code (`challenger_device.Device` on a development session, `local_challenger.Local`,
under a test key): one honest run of each is accepted, and the challenger's release log holds the level's coins, the tree
and each opening, in that order."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import verity_difftest as D
from verity_flock.run_device import COMMIT, Device

from verity.protocols.proof.spot.prover.audit.local_challenger import Local
from verity.protocols.proof.spot.verifier.challenger import challenger as Ch, challenger_session as AC, remote as R
from verity.protocols.proof.spot.verifier.challenger.challenger_device import Device as ChallengerDevice
from verity.runtime import loop
from verity.runtime.framing import decode
from verity.runtime.runner import run

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "tests").is_dir() and (p / "verity").is_dir())
LEAN = ROOT / "verity" / "protocols" / "proof" / "spot_flock" / "verifier" / "lean"
BUILD = ROOT / "verity" / "protocols" / "proof" / "flock" / "prover" / "check_build.sh"
STAGER = ROOT / "tests" / "verity" / "protocols" / "proof" / "flock" / "prover"
#: `check_build.sh bin`'s exit where the machine has no Flock checkout, not its toolchain or not its crates
NOTHING_TO_BUILD_ON = 3
ID = "verity/flock-run/v1"
SPOT_ID = f"spot({ID})"
DEVICE_ID = "verity/flock-run/device/v1"
SPOT_DEVICE_ID = f"spot/device({DEVICE_ID})"
#: the smallest level the zero-knowledge form proves
K = 1
TAGS = "verity/flock-circuit"
#: the statement's files in its order (`VStar.FlockRun.File`), as `plain_hidden.stage` writes them
FILES = ("circuit.txt", "pub-32.bin", "partition.json", "program.json")
CHUNK = 1 << 20
#: the run on the statement, after the prover says it
INNER = "1"
#: the verifier's reason where its run on the statement is rejected (`Core.ADAPTIVE`)
ADAPTIVE_REJECTED = "adaptive: the run on the statement is rejected"

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")


def _load(name: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, STAGER / f"{name}.py")
        sys.modules[name] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def prover(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("flock-circuit") / "flock-circuit"
    p = subprocess.run(["bash", str(BUILD), "bin", str(out)], capture_output=True, text=True)
    if p.returncode == NOTHING_TO_BUILD_ON:
        pytest.skip(p.stderr.strip())
    assert p.returncode == 0 and out.is_file(), f"check_build.sh bin: {p.stdout[-2000:]}\n{p.stderr[-4000:]}"
    return out


@pytest.fixture(scope="module")
def stage(tmp_path_factory) -> Path:
    _load("synthetic_sets")
    out = tmp_path_factory.mktemp("stage")
    _load("plain_hidden").stage(out)
    return out


def adaptive(id: str) -> str:
    """The id of the spec `id` with its statement said in the run."""
    return f"adaptive({id})"


def refusal(r) -> str:
    """The reason the verifier rejected the run on the statement, the run itself rejected for it."""
    said = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record" and e.kind == "output"]
    said = [s for s in said if "run" in s]
    assert said[-1] == {"run": [], "bit": False, "reason": ADAPTIVE_REJECTED}, said
    (inner,) = [s for s in said if s["run"] == [int(INNER)]]
    return inner["reason"]


def prove(prover: Path, stage: Path) -> list[str]:
    return [str(prover), "prove", "--zk", "--instances", str(stage / "inst-32.bin"), "--circuit", str(stage / "circuit.txt"),
            "--tables", str(stage / "tables"), "--runs", "1", "--warm", "0"]


def level_of(population: int) -> dict:
    """SPOT's one level: `subset K` of `population` units, under a 64-byte commitment."""
    return {"commitment": 64, "population": population, "design": {"law": "subset", "k": K}}


def test_the_executable_hosts_both_runs_with_two_parties() -> None:
    exe = str(D.build(LEAN, "flock-run"))
    for id_ in (ID, SPOT_ID, DEVICE_ID, SPOT_DEVICE_ID):
        assert loop.Hosted.of((exe, "spec"), adaptive(id_)).parties == ("prover", "verifier")


@pytest.mark.slow
def test_one_honest_run_is_accepted(prover: Path, stage: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "statement", TAGS, *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    assert [f["name"] for f in statement["files"]] == ["circuit", "public", "partition", "program"]
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(ID))
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id, "params": {"params": {"chunk": CHUNK, "tags": TAGS}},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"flock run",
                    authenticate=False, capabilities={"prover": {"programs": {ID: device.programs()},
                                                                 "given": loop.adaptive(statement, b"")}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    files = -(-sum(f["bytes"] for f in statement["files"]) // CHUNK)
    # the verifier answers Register, Hello, the two Opens, Commit, Link, each round and the two proofs; the prover sends
    # the statement, the files, those requests and Finish
    rounds = sent[("verifier", "prover")] - 8
    assert sent[("prover", "verifier")] == 1 + files + 9 + rounds and rounds > 0


@pytest.mark.slow
def test_one_honest_spot_run_proves_the_units_its_coins_sample(prover: Path, stage: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "spot-statement", TAGS, str(K), *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    population = statement["population"]
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(SPOT_ID))
    level = level_of(population)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id,
                  "params": {"params": {"levels": [level], "inner": {"chunk": CHUNK, "tags": TAGS}}},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
                    seed=b"spot flock run", authenticate=False,
                    capabilities={"prover": {"programs": {SPOT_ID: {COMMIT: device.commit}, ID: device.programs()},
                                             "given": loop.adaptive(statement, b"")}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in r.transcripts["prover"] if e.dir == "in" and e.channel == "verifier"]
    (coins,) = [m.body for m in got if m.fields["run"] == INNER and m.fields["place"] == 1]
    sampled = json.loads(subprocess.run([str(exe), "units", str(K), str(population), coins.hex()], capture_output=True,
                                        text=True, check=True).stdout)
    (answer,) = [m.body for m in got if m.fields["run"].startswith(INNER + ".") and m.body[:1] == b"\x06"]
    sample = json.loads(answer[5:])
    assert sample == {"k": K, "law": "subset", "population": population, "units": sampled} and len(sampled) == K


def _header(stage: Path, **fields) -> bytes:
    """The staged public file with `fields` added to its header, its first line."""
    head, rest = (stage / "pub-32.bin").read_bytes().split(b"\n", 1)
    return json.dumps({**json.loads(head), **fields}, separators=(",", ":")).encode() + b"\n" + rest


def _mask_slot(stage: Path, out: Path) -> Path:
    """The staged files with the circuit's mask slot at slot_log 12, at the address it has at 14, and the public file
    `FC.write` builds for that circuit: the run's shape is the honest one's, so the run reaches its last round."""
    from verity_flock import circuit as FC
    from verity_flock.input_sets import InputSet

    out.mkdir()
    for f in FILES[2:]:
        shutil.copy(stage / f, out / f)
    old = '{"count":1,"net":"mask","pos0":160,"slot_log":14,"type":"mask"}'
    text = (stage / "circuit.txt").read_text()
    assert text.count(old) == 1
    text = text.replace(old, '{"count":1,"net":"mask","pos0":640,"slot_log":12,"type":"mask"}')
    (out / "circuit.txt").write_text(text)
    (sets,) = (stage / "set" / "sets").iterdir()
    FC.write(text, InputSet.open(sets), 0, 32, out / "inst-32.bin", out / "pub-32.bin", list(range(32)))
    return out


def _last_round_reason(prover: Path, stage: Path, served: list[bytes], tags: str, log: Path) -> str:
    """The reason the run refuses at its last round when the prover's device serves `served` as the statement's files
    and the params name `tags`, the real prover proving the staged statement."""
    exe = D.build(LEAN, "flock-run")
    paths = []
    for name, data in zip(FILES, served):
        (log.parent / f"served-{name}").write_bytes(data)
        paths.append(str(log.parent / f"served-{name}"))
    statement = json.loads(subprocess.run([str(exe), "statement", TAGS, *paths], capture_output=True, text=True,
                                          check=True).stdout)
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(ID))
    with open(log, "wb") as out:
        device = Device(served, prove(prover, stage), out)
        config = {"protocol": spec.id, "params": {"params": {"chunk": CHUNK, "tags": tags}},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"flock run",
                    authenticate=False, capabilities={"prover": {"programs": {ID: device.programs()},
                                                                 "given": loop.adaptive(statement, b"")}})
        finally:
            device.close()
    assert r.status == "refused" and r.outcomes["verifier"]["refused"] == "rejected", r.outcomes
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    files = -(-sum(f["bytes"] for f in statement["files"]) // CHUNK)
    # every message of the honest run's was sent, so the refusal is the last round's
    rounds = sent[("verifier", "prover")] - 8
    assert sent[("prover", "verifier")] == 1 + files + 9 + rounds and rounds > 0
    return refusal(r)


def _staged(stage: Path) -> list[bytes]:
    return [(stage / f).read_bytes() for f in FILES]


@pytest.mark.slow
def test_the_last_round_refuses_an_identifier_the_verifier_holds_none_of(prover: Path, stage: Path,
                                                                        tmp_path: Path) -> None:
    served = _staged(stage)
    served[1] = _header(stage, identifier={"model": "x"})
    assert _last_round_reason(prover, stage, served, TAGS, tmp_path / "prover.log") == \
        "setup: identifier: the public header names an identifier; pass the verifier's own (--identifier F)"


@pytest.mark.slow
def test_the_last_round_refuses_registered_reads_without_registered_roots(prover: Path, stage: Path,
                                                                         tmp_path: Path) -> None:
    served = _staged(stage)
    served[1] = _header(stage, registered={})
    assert _last_round_reason(prover, stage, served, TAGS, tmp_path / "prover.log") == \
        "setup: registered reads: the statement reads registered values, and the verifier holds no registered roots" \
        " (--registered)"


@pytest.mark.slow
def test_the_last_round_refuses_a_mask_slot_zk_cannot_hide_in(prover: Path, stage: Path, tmp_path: Path) -> None:
    files = _mask_slot(stage, tmp_path / "mask")
    assert _last_round_reason(prover, stage, _staged(files), TAGS, tmp_path / "prover.log") == \
        "setup: slot_log = 12: --zk needs a mask slot of slot_log >= 13"


@pytest.mark.slow
def test_the_last_round_refuses_plain_leaves(prover: Path, stage: Path, tmp_path: Path) -> None:
    tags = "verity/flock-circuit+plain-leaves"
    assert _last_round_reason(prover, stage, _staged(stage), tags, tmp_path / "prover.log") == \
        f"refused: {tags}, a statement with plain SHA-512 leaves (flock-leaf/sha512-unsalted): --zk's hiding needs" \
        " hm96-sha512/v1 leaves"


def test_spot_over_the_run_with_no_level_is_refused_by_name(stage: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "spot-statement", TAGS, str(K), *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(SPOT_ID))
    config = {"protocol": spec.id, "params": {"params": {"levels": [], "inner": {"chunk": CHUNK, "tags": TAGS}}},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"spot flock run",
            authenticate=False, capabilities={"prover": {"given": loop.adaptive(statement, b"")}})
    assert r.outcomes["verifier"] == {"outcome": {"bit": False, "reason": ADAPTIVE_REJECTED}, "refused": "rejected"}
    assert refusal(r) == "levels-not-positive: the parameters name no level: an audit samples at least one level"


#: how many coins the challenger's family of a level's coins holds
LEVEL_COINS = 4


def challenger(tmp_path: Path) -> tuple[Local, R.RemoteChallenger]:
    """A withheld development session of the challenger, opened on a root of this test's own, and its client."""
    local = Local(tmp_path / "challenger", [])
    address, secret, _ = local.open(hashlib.sha512(b"flock run").hexdigest(), [["window", 1], [AC.FAMILY, LEVEL_COINS]],
                                    withhold=True)
    return local, R.RemoteChallenger.connect(address, bytes.fromhex(secret))


def released(local: Local, client: R.RemoteChallenger, dest: Path) -> list[dict]:
    """The session closed, and its release log's lines after its head."""
    client.close()
    directory, *_ = local.finish(dest)
    return [json.loads(x) for x in (directory / Ch.LOG_FILE).read_text().split("\n") if x][1:]


@pytest.mark.slow
def test_one_honest_run_with_the_challengers_coin_tree_is_accepted(prover: Path, stage: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "statement", TAGS, *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(DEVICE_ID))
    local, client = challenger(tmp_path)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id, "params": {"params": {"chunk": CHUNK, "tags": TAGS}},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"flock run",
                    authenticate=False,
                    capabilities={"prover": {"programs": {DEVICE_ID: device.programs()},
                                             "given": loop.adaptive(statement, b"")},
                                  "verifier": {"programs": {DEVICE_ID: ChallengerDevice(client, AC.FAMILY).programs()}}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    rounds = sent[("verifier", "prover")] - 8
    lines = released(local, client, tmp_path / "evidence")
    # the tree, the link points and each rep round's coins, each opened by the challenger
    assert [d["event"] for d in lines if d["event"] in (Ch.TREE_EVENT, Ch.OPEN_EVENT)] == \
        [Ch.TREE_EVENT] + [Ch.OPEN_EVENT] * (1 + rounds)


@pytest.mark.slow
def test_one_honest_spot_run_with_every_coin_the_challengers_is_accepted(prover: Path, stage: Path,
                                                                         tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "spot-statement", TAGS, str(K), *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    population = statement["population"]
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(SPOT_DEVICE_ID))
    local, client = challenger(tmp_path)
    verifier = ChallengerDevice(client, AC.FAMILY)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id,
                  "params": {"params": {"levels": [level_of(population)], "inner": {"chunk": CHUNK, "tags": TAGS}}},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
                    seed=b"spot flock run", authenticate=False,
                    capabilities={"prover": {"programs": {SPOT_DEVICE_ID: {COMMIT: device.commit},
                                                          DEVICE_ID: device.programs()},
                                             "given": loop.adaptive(statement, b"")},
                                  "verifier": {"programs": {SPOT_DEVICE_ID: {"coins": verifier.coins},
                                                            DEVICE_ID: verifier.programs()}}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in r.transcripts["prover"] if e.dir == "in" and e.channel == "verifier"]
    (coins,) = [m.body for m in got if m.fields["run"] == INNER and m.fields["place"] == 1]
    sampled = json.loads(subprocess.run([str(exe), "units", str(K), str(population), coins.hex()], capture_output=True,
                                        text=True, check=True).stdout)
    (answer,) = [m.body for m in got if m.fields["run"].startswith(INNER + ".") and m.body[:1] == b"\x06"]
    assert json.loads(answer[5:])["units"] == sampled and len(sampled) == K
    lines = released(local, client, tmp_path / "evidence")
    verifier.levels.settle()
    (segment,) = verifier.levels.segments
    # the level's coins are the family's, opened after the prover's commitment before the coin tree is sampled
    assert b"".join(o.coin for o in segment.openings)[:len(coins)] == coins and segment.label == AC.FAMILY
    events = [(d["event"], d.get("label")) for d in lines]
    assert events.index((Ch.TREE_EVENT, None)) > max(i for i, (_, label) in enumerate(events) if label == AC.FAMILY)
