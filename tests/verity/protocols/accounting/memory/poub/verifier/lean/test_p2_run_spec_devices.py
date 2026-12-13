"""PoUB-P2's run as a spec (`poub-p2-protocol spec`) on the devices a deployment binds: the memory attester's
(`loop_device.device`, its key at S1's deployed parameters under the pin its data holds) and the prover's over the
adapter's store (`p2_device.programs`: `bandwidth.Held` over a `weight_store.Store` of 4 blocks, one unit, encoded on
the CPU, its rows a CPU tensor). One honest run at the auditor's `SESSION` in simulated time is accepted, in this
process and with the prover in a process of its own over TCP, every party's clock virtual: there the attester waits for
each window's boundary alone while the prover's stream is open."""

from __future__ import annotations

import shutil

import pytest
from test_p2_run_spec import setup_params, statement

from tests.verity.protocols.accounting.memory import loop_devices as L
from tests.verity.protocols.accounting.memory.pous.attester import device_dir
from verity.protocols.accounting.memory.poub.prover import p2_device
from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth
from verity.protocols.accounting.memory.poub.verifier import p2_parties
from verity.protocols.accounting.memory.pous.attester import loop_device
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")
torch = pytest.importorskip("torch")

NODE = b"p2-devices-test/node"


def one_run(tmp_path, *, apart: bool) -> None:
    spec = L.hosted("p2")
    store = L.set_up(L.weights(), 4)
    reg = bandwidth.Held(store, NODE).registration
    public = device_dir.made(tmp_path / "device")
    attester = loop_device.device(device_dir.ATTESTER, str(device_dir.data(tmp_path / "device.toml", "device",
                                                                            [p2_parties.ID], public)))
    params = {"audit": L.AUDIT.hex(), "auditor": p2_parties.SESSION, "not_before_ns": 0, **setup_params(reg),
              "trusted": [public.hex()]}
    given = loop.adaptive(statement(reg, p2_parties.SESSION), b"")
    devices = {device_dir.ATTESTER: attester}
    if apart:
        here = [q for q in spec.parties if q != loop.PROVER]
        processes = {loop.PROVER: L.child(tmp_path / "prover.json", "p2", given, store=store, node=NODE)}
    else:
        here, processes = list(spec.parties), None
        devices["prover"] = {"programs": {p2_parties.ID: p2_device.programs(store, NODE)}, "given": given}
    r = run(L.config(spec, params), here, "live" if apart else "simulated", tmp_path / "state" if apart else None,
            protocols={spec.id: loop.protocol(spec)}, seed=b"p2 devices", authenticate=False, capabilities=devices,
            processes=processes)
    assert spec.parties == ("prover", device_dir.ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}


@pytest.mark.slow
def test_one_honest_run_on_the_adapters_store_is_accepted(tmp_path) -> None:
    one_run(tmp_path, apart=False)


@pytest.mark.slow
def test_one_honest_run_with_the_prover_in_a_process_of_its_own_over_tcp_is_accepted(tmp_path) -> None:
    one_run(tmp_path, apart=True)
