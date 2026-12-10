"""Flock's plain run as a spec on the runtime (`VStar.FlockPlainRun`, which `flock-run spec` hosts with its statement said
first, `Core.Hosted.asAdaptive`): the prover's device
holds the statement's files and the real CPU prover's process on fresh coins (`verity_flock.run_device.PlainDevice`),
every other byte is Lean's. One honest run of `plain_hidden.py`'s statement, staged with plain leaves and run under
`Tags.circuitPlainLeaves`, is accepted under the simulated clock, and so is one of the run under recursion with `main`'s
row commitment (`FlockPlainFrames.rowCom`) and the toy outer argument system (`Core.SpecExample.shown`), SPOT's
over it with the toys (the two the spec examples' `flock-rec-example` hosts), and one with its coins from the
challenger's tree (`FlockPlainRun.deviceSpec`), whose verifier's
messages give the inner records the recursive audit reads (`flock-run plain-inner`). The prover is `check_build.sh bin`'s, as for `test_flock_run.py`, and the test skips where that
has nothing to build on. Each named refusal is a `#guard` in the module, and a wide-leaf statement's is a run refused at
its last round. Each request of the honest run's, cut into its rows and built back from them and the statement's
shape (`VStar.FlockPlainFrames`, `flock-run plain-frames`), is the request. No cheaper test holds the real prover's plain
wire to the spec's order and the record the verifier builds from its own coins."""
from __future__ import annotations

import json
import struct
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import verity_difftest as D
from test_flock_run import (ADAPTIVE_REJECTED, CHUNK, FILES, INNER as RUN, LEAN, _load, adaptive, challenger,  # noqa: F401
                            prover, refusal, released)
from verity_flock import circuit as FC
from verity_flock.run_device import COMMIT, OuterDevice, PlainDevice

from verity.commitments import hm96

from verity.commitments.randomness import parse_design
from verity.protocols.proof.spot.verifier.challenger import challenger_session as AC
from verity.protocols.proof.spot.verifier.challenger.challenger_device import Device as ChallengerDevice
from verity.runtime import loop
from verity.runtime.framing import decode
from verity.runtime.runner import run

ID = "verity/flock-plain-run/v1"
DEVICE_ID = "verity/flock-plain-run/device/v1"
TAGS = "verity/flock-circuit+plain-leaves"
REC_ID = f"rec({ID},hm96-sha512/row/v1,example/shown)"
SPOT_ID = f"spot({ID})"
REC_SPOT_ID = f"rec({SPOT_ID},example/sha512,example/shown)"
#: the plain run's id inside SPOT's under recursion with the toys
SPOT_INNER_ID = f"rec({ID},example/sha512,example/shown)"
#: the smallest level
K = 1
#: the most bytes of a proof's message
PROOF = 1 << 20
#: the toy outer argument system's most bytes (`Core.Example.shown`)
OUTER = 1 << 26
#: the bytes of a commitment: the toy scheme's, and `main`'s row commitment's, a commit string
COMMITMENT, ROW_COMMITMENT = 64, 128
#: the most coins the verifier flips in one message (`FlockRun.FLIP`)
FLIP = 1 << 16
#: a `Round` request's tag
ROUND = 4
#: the spec examples' package, whose `flock-rec-example` hosts the runs under recursion with the toy outer argument
#: system
EXAMPLES = Path(__file__).resolve().parents[7] / "tests/verity/runtime/lean"


@pytest.fixture(scope="module")
def staged(tmp_path_factory) -> Path:
    _load("synthetic_sets")
    out = tmp_path_factory.mktemp("files")
    _load("plain_hidden").stage(out, leaf_scheme=FC.LEAF_SCHEME_PLAIN)
    return out


def prove(prover: Path, staged: Path) -> list[str]:
    return [str(prover), "prove", "--instances", str(staged / "inst-32.bin"), "--circuit", str(staged / "circuit.txt"),
            "--tables", str(staged / "tables"), "--runs", "1", "--warm", "0"]


def _hosting(exe: Path, id_: str) -> tuple[str, ...]:
    """The command that hosts the run `id_`: `flock-rec-example` for one under recursion with the toy outer argument
    system, else `flock-run spec` (`exe`)."""
    if id_ in (REC_ID, REC_SPOT_ID):
        return (str(D.build(EXAMPLES, "flock-rec-example")),)
    return (str(exe), "spec")


def test_the_executables_host_the_plain_runs_and_their_recursions_with_two_parties() -> None:
    exe = D.build(LEAN, "flock-run")
    for id_ in (ID, REC_ID, SPOT_ID, REC_SPOT_ID):
        assert loop.Hosted.of(_hosting(exe, id_), adaptive(id_)).parties == ("prover", "verifier")


def _statement(exe: Path, staged: Path, *spot: str) -> dict:
    command = ["spot-plain-statement", TAGS, *spot] if spot else ["plain-statement", TAGS]
    return json.loads(subprocess.run([str(exe), *command, *(str(staged / f) for f in FILES)],
                                     capture_output=True, text=True, check=True).stdout)


def _run(exe: Path, id_: str, params: dict, statement: dict, prover: Path, staged: Path, log: Path, seed: bytes,
         device_of=PlainDevice):
    spec = loop.Hosted.of(_hosting(exe, id_), adaptive(id_))
    with open(log, "wb") as out:
        device = device_of([(staged / f).read_bytes() for f in FILES], prove(prover, staged), out)
        config = {"protocol": spec.id, "params": {"params": params},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        programs = {ID: device.programs(), REC_ID: device.programs(), SPOT_INNER_ID: device.programs(),
                    SPOT_ID: {COMMIT: device.commit},
                    REC_SPOT_ID: {COMMIT: device.commit}}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=seed,
                    authenticate=False,
                    capabilities={"prover": {"programs": programs, "given": loop.adaptive(statement, b"")}})
        finally:
            device.close()
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    return spec, r


@pytest.mark.slow
def test_the_last_round_refuses_a_wide_leaf_statement(prover: Path, staged: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged)
    tags = "verity/flock-circuit+wide-leaf"
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(ID))
    with open(tmp_path / "prover.log", "wb") as out:
        device = PlainDevice([(staged / f).read_bytes() for f in FILES], prove(prover, staged), out)
        config = {"protocol": spec.id, "params": {"params": {**INNER, "tags": tags}},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
                    seed=b"flock plain run", authenticate=False,
                    capabilities={"prover": {"programs": {ID: device.programs()}, "given": loop.adaptive(statement, b"")}})
        finally:
            device.close()
    assert r.outcomes["verifier"] == {"outcome": {"bit": False, "reason": ADAPTIVE_REJECTED}, "refused": "rejected"}
    assert refusal(r) == f"refused: {tags}, a wide-leaf statement, without --zk: the plain verifier reads fast100, the" \
        " other statement version's schedule"
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    # the statement, the files, the rows and the two proofs were sent, so the refusal is the last round's
    rows = sent[("prover", "verifier")] - 1 - -(-sum(f["bytes"] for f in statement["files"]) // CHUNK) - 2
    assert rows > 0 and sent[("verifier", "prover")] > 0


def _received(spec, r) -> list[tuple[str, bytes | None]]:
    """What the verifier was sent by the prover, in order: each message's run and body, or none for a frame the
    transcript keeps as its digest alone (past 64 KiB)."""
    registry = loop.manifest(spec).registry
    got = []
    for e in r.transcripts["verifier"]:
        if e.dir == "in" and e.channel == "prover":
            if e.elided:
                got.append((None, None))
            else:
                m = decode(registry, e.data)
                got.append((m.fields["run"], m.body))
    return got


INNER = {"chunk": CHUNK, "tags": TAGS, "proof": PROOF}


@pytest.mark.slow
def test_one_honest_plain_run_is_accepted(prover: Path, staged: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged)
    spec, r = _run(exe, ID, INNER, statement, prover, staged, tmp_path / "prover.log", b"flock plain run")
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    files = -(-sum(f["bytes"] for f in statement["files"]) // CHUNK)
    # the prover sends the statement, the files, its requests' rows and the two proofs; the verifier, coins after the
    # Commit and after each round, at most FLIP bytes a message
    rows = sent[("prover", "verifier")] - 1 - files - 2
    assert rows > 0 and sent[("verifier", "prover")] > 1


@pytest.mark.slow
def test_an_honest_plain_run_on_the_challengers_tree_gives_the_inner_bytes_the_audit_reads(
        prover: Path, staged: Path, tmp_path: Path) -> None:
    """The plain run with its coins from the challenger's tree (`FlockPlainRun.deviceSpec`) is accepted; what its
    verifier held, each message by its place, gives the challenger's record and the inner run's record that the recursive
    audit's readers read (`flock-run plain-inner`); and the outer prover's device stages V*'s parts over the run from the
    openings of its messages (`OuterDevice.stage`). No cheaper test holds the openings the challenger answers to the
    records a part's verdict decodes, or the outer prover's device to the inner run's bytes V*'s staging reads."""
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged)
    spec = loop.Hosted.of((str(exe), "spec"), adaptive(DEVICE_ID))
    local, client = challenger(tmp_path)
    files = [(staged / f).read_bytes() for f in FILES]
    with open(tmp_path / "prover.log", "wb") as log:
        device = OuterDevice(files, prove(prover, staged), log, flock_run=exe, statement=statement, tags=TAGS,
                             chunk=CHUNK, work=tmp_path / "outer", part_prove=lambda d: [])
        config = {"protocol": spec.id, "params": {"params": INNER},
                  "party": [{"name": p, "machine": "local"} for p in spec.parties]}
        try:
            r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
                    seed=b"flock plain run on the tree", authenticate=False,
                    capabilities={"prover": {"programs": {DEVICE_ID: device.programs()},
                                             "given": loop.adaptive(statement, b"")},
                                  "verifier": {"programs": {DEVICE_ID: ChallengerDevice(client, AC.FAMILY).programs()}}})
        finally:
            device.close()
    released(local, client, tmp_path / "released")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    registry = loop.manifest(spec).registry
    held: dict[int, bytes] = {}
    for e in r.transcripts["verifier"]:
        if e.channel == "prover" and e.dir in ("in", "out") and not e.elided:
            m = decode(registry, e.data)
            if m.fields["run"] == RUN:
                held[m.fields["place"]] = m.body
    (tmp_path / "statement.json").write_text(json.dumps(statement))
    (tmp_path / "held.bin").write_bytes(b"".join(struct.pack("<I", len(b)) + b
                                                 for b in (held.get(i, b"") for i in range(max(held) + 1))))
    out = subprocess.run([str(exe), "plain-inner", TAGS, str(CHUNK), str(tmp_path / "statement.json"),
                          str(tmp_path / "held.bin"), *(str(staged / f) for f in FILES)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    # both reps' rounds, each with its commit strings, and the link's two points
    assert len(got["commits"]) == 2 and min(got["commits"]) > 0 and got["link_points"] == 2
    bundle = b"".join(files)
    chunks = [bundle[i:i + CHUNK] for i in range(0, len(bundle), CHUNK)]
    rows = [row for *_, rs in device.kept for row in rs]
    openings = [(m, hm96.SHA512.fresh_salt()) for m in chunks + rows]
    parts = device.stage(openings)
    assert parts and all((d / f).is_file() for _, d in parts for f in ("circuit.txt", "inst.bin", "pub.bin"))
    assert json.loads((tmp_path / "outer" / "rows.json").read_text())["ports"]


@pytest.mark.slow
def test_each_request_of_an_honest_plain_run_is_built_back_from_its_rows(prover: Path, staged: Path,
                                                                          tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged)
    kept: list[bytes] = []

    class Kept(PlainDevice):
        def _next(self, answer, own, env=None):
            frame = super()._next(answer, own, env)
            kept.append(frame)
            return frame

    _run(exe, ID, INNER, statement, prover, staged, tmp_path / "prover.log", b"flock plain run's rows", Kept)
    (tmp_path / "statement.json").write_text(json.dumps(statement))
    (tmp_path / "requests.bin").write_bytes(b"".join(struct.pack("<I", len(f)) + f for f in kept))
    out = subprocess.run([str(exe), "plain-frames", TAGS, str(tmp_path / "statement.json"), str(tmp_path / "requests.bin"),
                          *(str(staged / f) for f in FILES)], capture_output=True, text=True, check=True)
    rounds = sum(1 for f in kept if f[0] == ROUND)
    # the Commit, the Link and every round of both reps
    assert rounds > 0 and json.loads(out.stdout) == {"not_rebuilt": [], "requests": 2 + rounds}


@pytest.mark.slow
def test_one_honest_plain_run_under_recursion_is_accepted(prover: Path, staged: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged)
    spec, r = _run(exe, REC_ID, {"inner": INNER, "outer": OUTER}, statement, prover, staged, tmp_path / "prover.log",
                   b"flock plain run under recursion")
    _only_commitments(_received(spec, r), RUN, -(-sum(f["bytes"] for f in statement["files"]) // CHUNK) + 4,
                      ROW_COMMITMENT)
    _withheld_after_last_coins(spec, r, RUN)


def _only_commitments(got: list, run_: str, least: int, size: int = COMMITMENT) -> None:
    """Every message of the prover's in the run `run_` that reaches the verifier is a commitment alone, and what the
    transcript keeps as a digest comes after them, in the outer argument system's run."""
    inner = [i for i, (r, _) in enumerate(got) if r == run_]
    assert len(inner) >= least and all(len(got[i][1]) == size for i in inner)
    assert all(r is not None for r, _ in got[:inner[-1] + 1])


def _withheld_after_last_coins(spec, r, run_: str) -> None:
    """In the run `run_`, the verifier is sent nothing by the prover after it sends its last coins: the messages after
    them, the proofs, are the outer prover's alone."""
    registry = loop.manifest(spec).registry
    order = [(e.dir, decode(registry, e.data).fields["run"]) for e in r.transcripts["verifier"]
             if e.channel == "prover" and e.dir in ("in", "out") and not e.elided]
    last_coins = max(i for i, (d, run) in enumerate(order) if d == "out" and run == run_)
    assert ("in", run_) in order[:last_coins] and ("in", run_) not in order[last_coins:]


def _level(statement: dict) -> dict:
    return {"commitment": COMMITMENT, "population": statement["population"], "design": parse_design(f"subset:{K}")}


@pytest.mark.slow
def test_one_honest_spot_run_over_the_plain_run_is_accepted(prover: Path, staged: Path, tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged, str(K))
    params = {"levels": [_level(statement)], "inner": INNER}
    _run(exe, SPOT_ID, params, statement, prover, staged, tmp_path / "prover.log", b"spot flock plain run")


@pytest.mark.slow
def test_one_honest_spot_run_over_the_plain_run_under_recursion_is_accepted(prover: Path, staged: Path,
                                                                             tmp_path: Path) -> None:
    exe = D.build(LEAN, "flock-run")
    statement = _statement(exe, staged, str(K))
    params = {"inner": {"levels": [_level(statement)], "inner": INNER}, "outer": OUTER}
    spec, r = _run(exe, REC_SPOT_ID, params, statement, prover, staged, tmp_path / "prover.log",
                   b"spot flock plain run under recursion")
    got = _received(spec, r)
    runs = Counter(r for r, _ in got if r and r.startswith(RUN + "."))
    flock = max((r for r in runs if r.count(".") == 1), key=runs.__getitem__)
    # the level's commitment, then Flock's plain run inside, each message of the prover's before its run's last coins
    # as its commitment alone
    _only_commitments(got, RUN, 1)
    _only_commitments(got, flock, -(-sum(f["bytes"] for f in statement["files"]) // CHUNK) + 4)
    _withheld_after_last_coins(spec, r, flock)
