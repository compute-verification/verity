"""PoUS's run as a spec (`pous-run-protocol spec`, under S1's LMS) on the devices a deployment binds: the memory
attester's (`loop_device.device`), its key loaded from a device directory under the pin its data holds, at S1's deployed
parameters, and the prover's over the adapter's store (`period_device.programs` on a `weight_store.Store` of one block,
encoded on the CPU). Each honest run is accepted: on the adapter's store at the small point as an audit holds it
(`period_prover.programs`), and at the registered point, each left by a run of the setup's spec (`loop_devices.set_up`),
and with the prover in a process of its own over TCP, every party's clock virtual. Data that pins no key is refused by
name before any key is read."""

from __future__ import annotations

import dataclasses
import shutil

import pytest

from tests.verity.protocols.accounting.memory import loop_devices as L
from tests.verity.protocols.accounting.memory.pous.attester import device_dir
from verity.channel import Refused
from verity.protocols.accounting.memory.pous.attester import loop_device
from verity.protocols.accounting.memory.pous.prover import period_device, period_prover
from verity.protocols.accounting.memory.pous.verifier import period
from verity.runtime import loop
from verity.runtime.runner import run

lake = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

STORE = bytes(range(48))
K, WARMUPS = 3, 1
#: ns: each link takes 1 ms in a simulated run, so a block reaches the attester 2 ms after it sent the index
LIMIT_NS = 3_000_000


@pytest.fixture
def attester(tmp_path) -> tuple[bytes, dict]:
    """The memory attester's public key and what its device gives it, pinned for PoUS's run."""
    public = device_dir.made(tmp_path / "device")
    data = device_dir.data(tmp_path / "device.toml", "device", [period.PROTOCOL], public)
    return public, loop_device.device(device_dir.ATTESTER, str(data))


def accepted(point, published, public: bytes, attester: dict, prover: dict | None = None, **placed) -> None:
    """One run of PoUS's spec on the store setup published at `point`, the verifier trusting `public`, is accepted:
    simulated with the prover's functions `prover`, else live with the prover where `placed` puts it."""
    spec = L.hosted("pous")
    params = {"audit": L.AUDIT.hex(), "point": period.point_json(point), "setup": published.to_json(),
              "trusted": [public.hex()], "warmups": WARMUPS}
    given = loop.adaptive({"profile": period.profile(point), "public": period.certify(point)}, b"")
    devices = {device_dir.ATTESTER: attester}
    if prover is not None:
        devices["prover"] = {"programs": {period.PROTOCOL: prover}, "given": given}
    here = list(spec.parties) if prover is not None else [p for p in spec.parties if p != loop.PROVER]
    processes = None if prover is not None else {loop.PROVER: placed["child"](given)}
    r = run(L.config(spec, params), here, "simulated" if prover is not None else "live", placed.get("state"),
            protocols={spec.id: loop.protocol(spec)}, seed=b"pous devices", authenticate=False, capabilities=devices,
            processes=processes)
    assert spec.parties == ("prover", device_dir.ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}


@lake
@pytest.mark.slow
def test_one_honest_run_with_the_attesters_pinned_device_is_accepted(attester) -> None:
    point = period.point_for(len(STORE), period.W, period.C0, k=K, limit_ns=LIMIT_NS)
    store = L.set_up(L.tensor(STORE), point.params.blocks_per_segment, width=L.SMALL)
    assert store.params == point.params
    held = store.held()
    accepted(point, held.published, attester[0], attester[1], period_prover.programs(held))


@lake
@pytest.mark.slow
def test_one_honest_run_on_the_adapters_store_is_accepted(attester) -> None:
    store = L.set_up(L.weights(), 1)
    point = dataclasses.replace(store.point, k=K, limit_ns=LIMIT_NS)
    accepted(point, store.published(), attester[0], attester[1], period_device.programs(store))


@lake
@pytest.mark.slow
def test_one_honest_run_with_the_prover_in_a_process_of_its_own_over_tcp_is_accepted(attester, tmp_path) -> None:
    """The prover's device in a child process over loopback, the attester's and the verifier's here; each party's
    clock is virtual and seeded, so no wall-clock time decides the session's deadlines."""
    store = L.set_up(L.weights(), 1)
    point = dataclasses.replace(store.point, k=K, limit_ns=LIMIT_NS)
    accepted(point, store.published(), attester[0], attester[1], state=tmp_path / "state",
             child=lambda given: L.child(tmp_path / "prover.json", "pous", given, store=store))


def test_data_that_pins_no_key_is_refused_by_name_before_any_key_is_read(tmp_path) -> None:
    with pytest.raises(Refused) as e:
        loop_device.device(device_dir.ATTESTER,
                           str(device_dir.data(tmp_path / "device.toml", "absent", [period.PROTOCOL], None)))
    assert e.value.name == "pin" and period.PROTOCOL in e.value.detail
