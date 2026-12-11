"""PoUB-P2's run as a spec (`poub-p2-protocol spec`) on the devices a deployment binds: the memory attester's
(`loop_device.device`, its key at S1's deployed parameters under the pin its data holds) and the prover's over the
adapter's store (`p2_device.programs`: `bandwidth.Held` over a `weight_store.Store` of 4 blocks, one unit, encoded on
the CPU, its rows a CPU tensor). One honest run at the auditor's `SESSION` in simulated time is accepted. With the
prover in a process of its own the run is the loop benchmark's `p2-devices`: on virtual clocks a live run never wakes
for an alarm while its sockets are open, and P2's windows wait on one."""

from __future__ import annotations

import shutil

import pytest
from test_p2_run_spec import statement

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


@pytest.mark.slow
def test_one_honest_run_on_the_adapters_store_is_accepted(tmp_path) -> None:
    spec = L.hosted("p2")
    store = L.store(4)
    reg = bandwidth.Held(store, NODE).registration
    public = device_dir.made(tmp_path / "device")
    attester = loop_device.device(device_dir.ATTESTER, str(device_dir.data(tmp_path / "device.toml", "device",
                                                                            [p2_parties.ID], public)))
    params = {"auditor": p2_parties.SESSION, "not_before_ns": 0, "registration": p2_parties.registration_json(reg),
              "store_root": reg.root.hex(), "trusted": [public.hex()]}
    prover = {"programs": {p2_parties.ID: p2_device.programs(store, NODE)},
              "given": loop.adaptive(statement(reg, p2_parties.SESSION), b"")}
    r = run(L.config(spec, params), spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
            seed=b"p2 devices", authenticate=False, capabilities={"prover": prover, device_dir.ATTESTER: attester})
    assert spec.parties == ("prover", device_dir.ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
