"""PoUS's run as a spec (`pous-run-protocol spec`, under S1's LMS) with the memory attester's device as a binding gives
it (`loop_device.device`): its key loaded from a device directory under the pin its data holds, at S1's deployed
parameters. One honest run at the small point is accepted; data that pins no key is refused by name before any key is
read."""

from __future__ import annotations

import shutil

import pytest
import verity_difftest as D
from test_run import LEAN

from tests.verity.protocols.accounting.memory.pous.attester import device_dir
from verity.channel import Refused
from verity.protocols.accounting.memory.pous.attester import loop_device
from verity.protocols.accounting.memory.pous.prover import period_prover
from verity.protocols.accounting.memory.pous.verifier import period
from verity.runtime import loop
from verity.runtime.runner import run

lake = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

STORE = bytes(range(48))
K, WARMUPS = 3, 1
#: ns: each link takes 1 ms in a simulated run, so a block reaches the attester 2 ms after it sent the index
LIMIT_NS = 3_000_000


def spec() -> loop.Hosted:
    return loop.Hosted.of((str(D.build(LEAN, "pous-run-protocol")), "spec"), f"adaptive({period.PROTOCOL})")


def accepted(spec: loop.Hosted, point, published, public: bytes, prover: dict, attester: dict) -> None:
    """One simulated run of `spec` on the store setup published at `point`, the verifier trusting `public`, is accepted."""
    params = {"point": period.point_json(point), "setup": published.to_json(), "trusted": [public.hex()],
              "warmups": WARMUPS}
    statement = {"profile": period.profile(point), "public": period.certify(point)}
    config = {"protocol": spec.id, "params": {"params": params},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"pous devices",
            authenticate=False, capabilities={"prover": {"programs": {period.PROTOCOL: prover},
                                                         "given": loop.adaptive(statement, b"")},
                                              device_dir.ATTESTER: attester})
    assert spec.parties == ("prover", device_dir.ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}


@lake
@pytest.mark.slow
def test_one_honest_run_with_the_attesters_pinned_device_is_accepted(tmp_path) -> None:
    public = device_dir.made(tmp_path / "device")
    attester = loop_device.device(device_dir.ATTESTER,
                                  str(device_dir.data(tmp_path / "device.toml", "device", [period.PROTOCOL], public)))
    point = period.point_for(len(STORE), period.W, period.C0, k=K, limit_ns=LIMIT_NS)
    held = period_prover.setup_store(STORE, b"the verifier's secret", point)
    accepted(spec(), point, held.published, public, period_prover.programs(held), attester)


def test_data_that_pins_no_key_is_refused_by_name_before_any_key_is_read(tmp_path) -> None:
    with pytest.raises(Refused) as e:
        loop_device.device(device_dir.ATTESTER,
                           str(device_dir.data(tmp_path / "device.toml", "absent", [period.PROTOCOL], None)))
    assert e.value.name == "pin" and period.PROTOCOL in e.value.detail
