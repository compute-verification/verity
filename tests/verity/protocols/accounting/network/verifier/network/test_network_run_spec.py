"""Network attestation's run over one monitoring period as a spec on the runtime (`NetworkVerifier.RunSpec`, which
`network-period spec` hosts): the prover, the network attester and the verifier each ask the Lean loop for their
moves. The monitoring period is `period_case.build`'s smallest accepted one (`rows-honest`, small), and each device's
programs give its messages from it: the attester's its signed starts, each record's certificate and each epoch's
rows' registrations; the prover's the commitment and the answers. `build` synthesizes the certificates' records and
the rows rather than relaying traffic, so the attester observes nothing here, and its records, salts and output value
are empty. One honest run, in simulated time, is accepted by the check on the statement of what it publishes, which
the prover says first (`Core.Hosted.asAdaptive`) and the verifier relays to the attester."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import period_case as PC
import pytest
import verity_difftest as D

from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

LEAN = Path(__file__).resolve().parents[7] / "verity" / "protocols" / "accounting" / "network" / "verifier" / "lean"
ATTESTER = "network"


def _head(data: bytes) -> dict:
    """The head Lean hands a device's program, the first of the framed pieces (`Core.Protocol.frame`)."""
    n = int.from_bytes(data[:8], "big")
    return json.loads(data[8:8 + n])


def _text(value) -> bytes:
    return D.canonical(value).encode()


def attester_programs(evidence: dict) -> dict:
    """The network attester's programs over the monitoring period `evidence` holds: each gives the message its head
    names."""
    windows = evidence["windows"]

    def certificate(data: bytes) -> bytes:
        h = _head(data)
        return _text(next(c for w in windows for c in w["certificates"]
                          if (c["link"], c["direction"], c["window"]) == (h["link"], h["direction"], h["window"])))

    def registration(data: bytes) -> bytes:
        h = _head(data)
        return _text(next(w["registrations"] for w in windows
                          if (w["registrations"][0]["link"], w["registrations"][0]["window"]) == (h["link"], h["window"])))

    empty = lambda _: b""  # noqa: E731
    return {"start": lambda _: _text(evidence.get("starts", [])), "certificate": certificate,
            "registration": registration, "records": empty, "cells-salts": empty, "out-opening": empty,
            "out-record": empty}


def prover_programs(commitment: bytes, evidence: dict) -> dict:
    """The prover's programs: the commitment, and its part of the evidence, the compute audits' and epochs' answers."""
    part = {"audits": evidence["audits"], "windows": [w["answer"] for w in evidence["windows"]]}
    return {"commitment": lambda _: commitment, "evidence": lambda _: _text(part)}


def test_one_honest_run_is_accepted() -> None:
    case = PC.build("rows-honest", 0, small=True)
    answer = PC.reference(case)
    assert answer["verdict"] == PC.ACCEPT, answer
    spec = loop.Hosted.of((str(D.build(LEAN, "network-period")), "spec"), f"adaptive({PC.ID})")
    evidence = json.loads(bytes.fromhex(case["evidence"]))
    windows = case["params"]["windows"]
    config = {"protocol": spec.id, "params": {"params": case["params"]},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"network spec",
            authenticate=False,
            capabilities={"prover": {"programs": {PC.ID: prover_programs(bytes.fromhex(case["commitment"]), evidence)},
                                     "given": loop.adaptive(loop.outputs(answer), b"")},
                          ATTESTER: {"programs": {PC.ID: attester_programs(evidence)}}})
    assert spec.parties == ("prover", ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {(ATTESTER, "verifier"): 1 + 5 * windows, (ATTESTER, "prover"): 5 * windows,
                    ("prover", "verifier"): 1 + 2, ("verifier", "prover"): 1, ("verifier", ATTESTER): 1}
