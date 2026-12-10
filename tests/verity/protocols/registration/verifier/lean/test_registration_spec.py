"""Registration as a spec on the runtime (`verity.runtime.loop`): the prover says the statement and sends the log, and
the verifier's last round is the log's check (`Core.Registration.protocol` as `Core.Protocol.spec`, which
`core-registration spec` hosts with its statement said first). One honest run of the example's log is accepted, on the
statement that says what the check publishes of that log (its public view)."""

from __future__ import annotations

import json
import shutil

import pytest
import test_registration_difftest as T

import verity_difftest as D
from verity import lean_process
from verity.protocols.registration.verifier import registration as G
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")


def test_the_example_log_s_run_is_accepted_as_the_check_accepts_it() -> None:
    exe = str(D.build(T.REGISTRATION, "core-registration"))
    spec = loop.Hosted.of((exe, "spec"), f"adaptive({G.PROTOCOL})")
    assert spec.parties == ("prover", "verifier")
    case = T.case("onsite", T.chain("onsite", T.EXAMPLE))
    checked = json.loads(lean_process.run([exe, "serve"], input=D.canonical(case) + "\n").stdout)
    assert checked["verdict"] == "accept" and checked["protocol"] == G.PROTOCOL
    given = loop.checked(bytes.fromhex(case["commitment"]), bytes.fromhex(case["evidence"]))
    config = {"protocol": spec.id, "params": {"params": case["params"]},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"registration",
            authenticate=False, capabilities={"prover": {"given": loop.adaptive(loop.outputs(checked), given)}})
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
