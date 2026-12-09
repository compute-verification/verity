"""SPOT over a toy argument system on the runtime (`Spot.RunSpec.spec`, which `spot-spec-example` hosts over
`Spot.Test.RunSpec`'s `reveal`): the prover and the verifier each ask the Lean loop for their moves. The prover's
device commits to each block of its trace, the verifier flips the level's coins, which sample two of the four blocks,
the argument system runs once, on those two, and the verifier's bit is that run's. Two levels are the verifier's
refusal by name, before the prover's device is asked for anything. SPOT knows one prover: the same run with the prover
as two subparties, one that commits and one that is the prover in the argument system's run, sends the same messages.
Over the toy under recursion (`Core.Rec.spec`), the sampled blocks come after the argument system's last coins, so the
verifier is sent nothing where it was sent them and only the outer argument system's run is given them, and the prover in the outer argument system's run is a third subparty, which is given nothing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import verity_difftest as D

from verity.protocols.proof.spot.verifier import levels
from verity.runtime import loop
from verity.runtime.framing import decode
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

PACKAGE = Path(__file__).resolve().parents[7] / "verity/protocols/proof/spot/verifier/lean"
ID = "spot(example/reveal)"
REC = "spot(rec(example/reveal,example/sha512,example/shown))"
BLOCK = 4
BLOCKS = [bytes([1, 2, 3, 6]), bytes(4), bytes([5, 5, 5, 15]), bytes([9, 1, 0, 10])]
TRACE = b"".join(BLOCKS)
#: the argument system's run is the third of SPOT's order at one level
PROOF_SERVER = "proof-server"
SUBPARTIES = {"prover": {PROOF_SERVER: [[2]]}}
#: under recursion, the outer argument system's run is the second of the argument system's order: the blocks, after its
#: last coins, are withheld
OUTER_PROVER = "outer-prover"
REC_SUBPARTIES = {"prover": {PROOF_SERVER: [[2]], OUTER_PROVER: [[2, 1]]}}
#: bytes: the most in the toy outer argument system's message
SHOWN = 256


@pytest.fixture(scope="module")
def spec() -> loop.Hosted:
    return loop.Hosted.of((str(D.build(PACKAGE, "spot-spec-example")),), ID)


@pytest.fixture(scope="module")
def rec() -> loop.Hosted:
    return loop.Hosted.of((str(D.build(PACKAGE, "spot-spec-example")),), REC)


def level(population: int, k: int) -> dict:
    return {"commitment": 64 * population, "population": population, "design": {"law": "subset", "k": k}}


def one_run(spec: loop.Hosted, level_list: list[dict], inner=None):
    """One run at `level_list`, with what the prover's device was handed for each commitment."""
    handed: list[dict] = []

    def commit(asked: bytes) -> bytes:
        handed.append(json.loads(asked))
        return b"".join(hashlib.sha512(b).digest() for b in BLOCKS)

    roles = tuple(spec.roles())
    config = {"protocol": spec.id, "params": {"params": {"levels": level_list, "inner": inner}, "statement": None},
              "party": [{"name": r, "machine": "local"} for r in roles]}
    machines = {"prover": {"given": TRACE, "programs": {spec.id: {"commit": commit}}}, PROOF_SERVER: {"given": TRACE},
                OUTER_PROVER: {"given": b""}}
    r = run(config, roles, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"spot run spec",
            authenticate=False, capabilities={role: machines[role] for role in roles if role in machines})
    return r, handed


def sent(spec: loop.Hosted, r, role: str = "prover") -> list[tuple[str, int, bytes]]:
    """The messages `role` sent the verifier: each one's run, place and bytes."""
    registry = loop.manifest(spec).registry
    out = [decode(registry, e.data) for e in r.transcripts[role] if e.dir == "out" and e.channel == "verifier"]
    return sorted((m.fields["run"], m.fields["place"], m.body) for m in out)


def test_one_honest_run_at_one_level_is_accepted(spec) -> None:
    r, handed = one_run(spec, [level(4, 2)])
    assert spec.parties == ("prover", "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    assert handed == [{"sampled": []}]
    (_, _, commitment), (inner, place, revealed) = sent(spec, r)
    assert len(commitment) == 4 * 64 and (inner, place) == ("2", 0)
    units = [BLOCKS.index(revealed[i:i + BLOCK]) for i in range(0, len(revealed), BLOCK)]
    assert len(units) == 2 and units[0] < units[1]


def test_the_prover_as_two_subparties_sends_the_messages_of_the_prover(spec) -> None:
    whole, _ = one_run(spec, [level(4, 2)])
    split = dataclasses.replace(spec, subparties=SUBPARTIES)
    r, handed = one_run(split, [level(4, 2)])
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    assert handed == [{"sampled": []}]
    commitment, revealed = sent(spec, whole)
    assert sent(split, r) == [commitment] and sent(split, r, PROOF_SERVER) == [revealed]


def test_two_levels_are_refused_by_name_before_any_message(spec) -> None:
    r, handed = one_run(spec, [level(4, 2), level(2, 1)])
    assert r.outcomes["verifier"]["outcome"] == {"bit": False, "reason": levels.TWO_LEVELS_REFUSED}
    assert handed == [] and sent(spec, r) == []


def test_over_the_toy_under_recursion_the_verifier_is_sent_nothing_for_the_blocks(rec) -> None:
    inner = {"inner": None, "outer": SHOWN}
    whole, _ = one_run(rec, [level(4, 2)], inner)
    assert whole.status == "completed", whole.outcomes
    assert whole.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    (_, _, commitment), (outer, first, openings) = sent(rec, whole)
    assert len(commitment) == 4 * 64 and (outer, first) == ("2.1", 0)
    size = int.from_bytes(openings[:8], "big")
    blocks = openings[8:8 + size]
    # the blocks reach the outer argument system's run alone, under no salt
    assert loop.frame([blocks, b""]) == openings
    assert all(blocks[i:i + BLOCK] in BLOCKS for i in range(0, 2 * BLOCK, BLOCK)) and len(blocks) == 2 * BLOCK
    split = dataclasses.replace(rec, subparties=REC_SUBPARTIES)
    r, _ = one_run(split, [level(4, 2)], inner)
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    assert [len(sent(split, r, role)) for role in ("prover", PROOF_SERVER, OUTER_PROVER)] == [1, 0, 1]
    assert [(m[0], m[1]) for role in ("prover", PROOF_SERVER, OUTER_PROVER) for m in sent(split, r, role)] == [
        ("", 0), ("2.1", 0)]
