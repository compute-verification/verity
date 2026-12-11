"""The streamed wipe's run as a spec (`wipe-protocol spec`, under S1's LMS) on the devices a deployment binds: the
memory attester's (`loop_device.device`, its key under the pin its data holds) and the prover's over a node's memory
(`wipe_device.programs` on a `wipe_store.StoreProver` over `HostMemory`, the CPU's stand-in for a card's, its own
timings on a counting clock). One honest run at a fill of 4 labels in two messages is accepted, in this process and with the prover
in a process of its own over TCP, every party's clock virtual."""

from __future__ import annotations

import shutil

import pytest

from tests.verity.protocols.accounting.memory import loop_devices as L
from tests.verity.protocols.accounting.memory.pous.attester import device_dir
from verity.protocols.accounting.memory.pous.attester import loop_device
from verity.protocols.accounting.memory.pous.prover import wipe_device, wipe_store
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

LABELS, CHUNK, K = 4, 3, 3
#: ns: each link takes 1 ms in a simulated run, so a label reaches the attester 2 ms after it sent the index
LIMIT_NS = 3_000_000


def one_run(tmp_path, *, apart: bool):
    spec = L.hosted("wipe")
    public = device_dir.made(tmp_path / "device")
    attester = loop_device.device(device_dir.ATTESTER, str(device_dir.data(tmp_path / "device.toml", "device",
                                                                            [WP.PROTOCOL], public)))
    p = L.wipe_params(LABELS, K, LIMIT_NS)
    params = {"audit": L.AUDIT.hex(), "chunk": CHUNK, "fill": LABELS * sw.LABEL_BYTES, "k": K, "labels": LABELS,
              "limit_ns": LIMIT_NS, "server": b"n0".hex(), "tiers": [[t, b] for t, b in p.tiers],
              "trusted": [public.hex()]}
    given = loop.adaptive({"profile": WP.profile(p, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(p)}, b"")
    devices = {device_dir.ATTESTER: attester}
    if apart:
        here = [q for q in spec.parties if q != loop.PROVER]
        processes = {loop.PROVER: L.child(tmp_path / "prover.json", "wipe", given, wipe=(LABELS, K, LIMIT_NS))}
    else:
        here, processes = list(spec.parties), None
        store = wipe_store.StoreProver(p, wipe_store.HostMemory(), clock=L.counter())
        devices["prover"] = {"programs": {WP.PROTOCOL: wipe_device.programs(store)}, "given": given}
    r = run(L.config(spec, params), here, "live" if apart else "simulated", tmp_path / "state" if apart else None,
            protocols={spec.id: loop.protocol(spec)}, seed=b"wipe devices", authenticate=False, capabilities=devices,
            processes=processes)
    assert spec.parties == ("prover", device_dir.ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}


@pytest.mark.slow
def test_one_honest_run_on_the_nodes_memory_is_accepted(tmp_path) -> None:
    one_run(tmp_path, apart=False)


@pytest.mark.slow
def test_one_honest_run_with_the_prover_in_a_process_of_its_own_over_tcp_is_accepted(tmp_path) -> None:
    one_run(tmp_path, apart=True)
