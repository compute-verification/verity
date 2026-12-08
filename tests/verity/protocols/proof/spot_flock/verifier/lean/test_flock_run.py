"""Flock's run as a spec on the runtime (`VStar.FlockRun`, which `flock-run spec` hosts): the prover and the verifier each
ask the Lean loop for their moves. The prover's device holds the statement's files and the real CPU prover's process
(`verity_flock.run_device`), every other byte is Lean's. One honest run of `plain_hidden.py`'s statement, the smallest
that runs, is accepted under the simulated clock. The prover is built by `check_build.sh bin`, which fetches nothing: on
a machine with no Flock checkout, not its Rust toolchain or not its crates the test skips, saying so. Each named refusal
is a `#guard` in the module. It takes over a minute, the prover's build and the statement's staging most of it: no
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
from verity.protocols.proof.spot.verifier.challenger import challenger as Ch, remote as R
from verity.protocols.proof.spot.verifier.challenger.challenger_device import DRAW as DRAW_PROGRAM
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


def prove(prover: Path, stage: Path) -> list[str]:
    return [str(prover), "prove", "--zk", "--instances", str(stage / "inst-32.bin"), "--circuit", str(stage / "circuit.txt"),
            "--tables", str(stage / "tables"), "--runs", "1", "--warm", "0"]


def level_of(population: int) -> dict:
    """SPOT's one level: `subset K` of `population` units, under a 64-byte commitment."""
    return {"commitment": 64, "population": population, "design": {"law": "subset", "k": K}}


def test_the_executable_hosts_both_runs_with_two_parties() -> None:
    exe = str(D.build(LEAN, "flock-run"))
    for id_ in (ID, SPOT_ID, DEVICE_ID, SPOT_DEVICE_ID):
        assert loop.Hosted.of((exe, "spec"), id_).parties == ("prover", "verifier")


@pytest.mark.slow
def test_one_honest_run_is_accepted(prover: Path, stage: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "statement", TAGS, *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    assert [f["name"] for f in statement["files"]] == ["circuit", "public", "partition", "program"]
    spec = loop.Hosted.of((str(exe), "spec"), ID)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id, "params": {"params": {"chunk": CHUNK, "tags": TAGS}, "statement": statement},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"flock run",
                    authenticate=False, capabilities={"prover": {"programs": {spec.id: device.programs()}}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    files = -(-sum(f["bytes"] for f in statement["files"]) // CHUNK)
    # the verifier answers Register, Hello, the two Opens, Commit, Link, each round and the two proofs; the prover sends
    # the files, those requests and Finish
    rounds = sent[("verifier", "prover")] - 8
    assert sent[("prover", "verifier")] == files + 9 + rounds and rounds > 0


@pytest.mark.slow
def test_one_honest_spot_run_proves_the_units_its_coins_sample(prover: Path, stage: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = json.loads(subprocess.run([str(exe), "spot-statement", TAGS, str(K), *(str(stage / f) for f in FILES)],
                                          capture_output=True, text=True, check=True).stdout)
    population = statement["population"]
    spec = loop.Hosted.of((str(exe), "spec"), SPOT_ID)
    level = level_of(population)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id,
                  "params": {"params": {"levels": [level], "inner": {"chunk": CHUNK, "tags": TAGS}},
                             "statement": statement},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
                    seed=b"spot flock run", authenticate=False,
                    capabilities={"prover": {"programs": {SPOT_ID: {COMMIT: device.commit}, ID: device.programs()}}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in r.transcripts["prover"] if e.dir == "in" and e.channel == "verifier"]
    (coins,) = [m.body for m in got if m.fields["run"] == "" and m.fields["place"] == 1]
    sampled = json.loads(subprocess.run([str(exe), "units", str(K), str(population), coins.hex()], capture_output=True,
                                        text=True, check=True).stdout)
    (answer,) = [m.body for m in got if m.fields["run"] != "" and m.body[:1] == b"\x06"]
    sample = json.loads(answer[5:])
    assert sample == {"k": K, "law": "subset", "population": population, "units": sampled} and len(sampled) == K


#: the challenger family a level's coins come from, and how many coins it holds
DRAW = "draw"
DRAW_COINS = 4


def challenger(tmp_path: Path) -> tuple[Local, R.RemoteChallenger]:
    """A withheld development session of the challenger, opened on a root of this test's own, and its client."""
    local = Local(tmp_path / "challenger", [])
    address, secret, _ = local.open(hashlib.sha512(b"flock run").hexdigest(), [["window", 1], [DRAW, DRAW_COINS]],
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
    spec = loop.Hosted.of((str(exe), "spec"), DEVICE_ID)
    local, client = challenger(tmp_path)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id, "params": {"params": {"chunk": CHUNK, "tags": TAGS}, "statement": statement},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"flock run",
                    authenticate=False,
                    capabilities={"prover": {"programs": {spec.id: device.programs()}},
                                  "verifier": {"programs": {spec.id: ChallengerDevice(client).programs()}}})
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
    spec = loop.Hosted.of((str(exe), "spec"), SPOT_DEVICE_ID)
    local, client = challenger(tmp_path)
    verifier = ChallengerDevice(client, DRAW)
    with open(tmp_path / "prover.log", "wb") as log:
        device = Device([(stage / f).read_bytes() for f in FILES], prove(prover, stage), log)
        config = {"protocol": spec.id,
                  "params": {"params": {"levels": [level_of(population)], "inner": {"chunk": CHUNK, "tags": TAGS}},
                             "statement": statement},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
                    seed=b"spot flock run", authenticate=False,
                    capabilities={"prover": {"programs": {spec.id: {COMMIT: device.commit},
                                                          DEVICE_ID: device.programs()}},
                                  "verifier": {"programs": {spec.id: {DRAW_PROGRAM: verifier.draw},
                                                            DEVICE_ID: verifier.programs()}}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in r.transcripts["prover"] if e.dir == "in" and e.channel == "verifier"]
    (coins,) = [m.body for m in got if m.fields["run"] == "" and m.fields["place"] == 1]
    sampled = json.loads(subprocess.run([str(exe), "units", str(K), str(population), coins.hex()], capture_output=True,
                                        text=True, check=True).stdout)
    (answer,) = [m.body for m in got if m.fields["run"] != "" and m.body[:1] == b"\x06"]
    assert json.loads(answer[5:])["units"] == sampled and len(sampled) == K
    lines = released(local, client, tmp_path / "evidence")
    verifier.coins.settle()
    (segment,) = verifier.coins.segments
    # the level's coins are the draw family's, opened after the prover's commitment before the coin tree is sampled
    assert b"".join(o.coin for o in segment.openings)[:len(coins)] == coins and segment.label == DRAW
    events = [(d["event"], d.get("label")) for d in lines]
    assert events.index((Ch.TREE_EVENT, None)) > max(i for i, (_, label) in enumerate(events) if label == DRAW)
