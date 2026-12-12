"""PoUS's setup as a spec on the runtime (`PousVerifier.SetupSpec`, which `pous-setup spec` hosts): the prover sends
its commitment to `W`, the verifier flips the salt, the prover's device sends `C*` a segment at a time
(`period_prover.setup_programs`), and the verifier sends what the setup check publishes, which its device keeps. One
honest run is accepted and leaves in the verifier's kept store the setup that Python's `verifier_key_from_encoding`
gives at the salt the verifier flipped; a device that answers one segment with another's bytes is refused with the
setup check's refusal by name, which names the segment before Python's reason. The adapter's device
(`weight_store.Setup`) sends the segments `weight_store.encode` holds under the same salt and leaves that store.
`set_up` is the store such a run leaves, on which `test_run_spec` runs PoUS's run."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from typing import Any

import pytest
import verity_difftest as D
from test_run import LEAN

from verity.commitments.domains import POUS_P2_SETUP
from verity.commitments.identity import canonical_json_bytes
from verity.protocols.accounting.memory.pous.prover import period_prover
from verity.protocols.accounting.memory.pous.verifier import period
from verity.protocols.accounting.memory.pous.verifier import run as R
from verity.protocols.accounting.memory.pous.verifier import setup
from verity.protocols.accounting.memory.pous.verifier.schemes import p2 as P2
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

#: two segments of two blocks at the small width, so that one segment can be sent in another's place
POINT = R.Point(P2.P2Params(period.W, period.C0, 2, 2), 3, period.LIMIT_NS)
STORE = bytes(i % 251 for i in range(400))


def setup_run(store: bytes, point: R.Point, programs: Mapping[str, Callable[[bytes], bytes]] | None = None,
              ) -> tuple[Any, dict[str, str], list[bytes]]:
    """One run of the setup's spec on `store` at `point`, the prover's device `programs` (by default the honest one):
    the run, what the verifier's device kept (spec id -> hex) and each salt the prover's device was handed."""
    spec = loop.Hosted.of((str(D.build(LEAN, "pous-setup")), "spec"), POUS_P2_SETUP)
    q = point.params
    of = programs or period_prover.setup_programs(store, point)
    salts: list[bytes] = []
    device = {"segment": lambda asked: salts.append(asked[:-4]) or of["segment"](asked)}
    kept: dict[str, str] = {}
    config = {"protocol": spec.id, "params": {"params": q.manifest()},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"pous setup spec",
            authenticate=False,
            capabilities={"prover": {"programs": {spec.id: device}, "given": setup.commit(q, period_prover.payload(store, point))},
                          "verifier": {"kept": kept}})
    return r, kept, salts


def set_up(store: bytes, point: R.Point) -> tuple[period_prover.EncodedStore, dict[str, Any]]:
    """The store one honest run of the setup's spec leaves on the node, and what its verifier kept, the setup it
    published."""
    r, kept, salts = setup_run(store, point)
    assert r.status == "completed", r.outcomes
    published = bytes.fromhex(kept[POUS_P2_SETUP])
    return period_prover.set_up(store, point, salts[0], published), json.loads(published)


def test_the_device_s_segments_are_c_star_in_the_evidence_s_form_and_leave_the_store_setup_store_does() -> None:
    q, salt = POINT.params, bytes(range(setup.SALT_BITS // 8))
    segment = period_prover.setup_programs(STORE, POINT)["segment"]
    sent = [segment(salt + s.to_bytes(4, "big")) for s in range(q.segments)]
    *_, encoded = period.setup_inputs({"commitment": bytes(64).hex(),
                                                  "evidence": (len(sent).to_bytes(4, "big") + b"".join(sent)).hex()})
    w = period_prover.payload(STORE, POINT)
    assert encoded == period_prover.encode(q, salt, w)
    vk = setup.verifier_key_from_encoding(q, None, setup.commit(q, w), salt, encoded)
    published = R.Setup(q.blocks, setup.commit(q, w), vk.root, salt)
    left = period_prover.set_up(STORE, POINT, salt, canonical_json_bytes(published.to_json()))
    assert left == period_prover._encoded(POINT, w, published.commitment, salt, 1)
    with pytest.raises(ValueError, match="not of this W under this salt"):
        period_prover.set_up(STORE, POINT, bytes(len(salt)), canonical_json_bytes(published.to_json()))


def test_the_adapter_s_device_sends_the_segments_encode_holds_and_leaves_its_store() -> None:
    from tests.verity.protocols.accounting.memory import loop_devices as L
    from verity.protocols.accounting.memory.pous.prover import weight_store

    w = L.weights(3000)
    with L.narrowed(1):
        layout, commitment = weight_store.commit(L.SCHEME, w)
    q, salt = layout.params, bytes(range(setup.SALT_BITS // 8))
    assert q.segments == 2
    whole = weight_store.encode(layout, w, commitment, salt, "test", None)
    device = weight_store.Setup(layout, w, commitment)
    with pytest.raises(ValueError, match="segment 1 of C\\* is asked for after 0 of its 2"):
        device.segment(salt + (1).to_bytes(4, "big"))
    device = weight_store.Setup(layout, w, commitment)
    sent = [device.segment(salt + s.to_bytes(4, "big")) for s in range(q.segments)]
    assert sent == [period.framed_segment(seg) for seg in whole.segments()]
    with pytest.raises(ValueError, match="a second salt"):
        device.segment(bytes(len(salt)) + bytes(4))
    left = device.store(canonical_json_bytes(whole.published().to_json()))
    assert (left.salt, left.root, left.digests, left.segments()) == (salt, whole.root, whole.digests, whole.segments())
    other = R.Setup(q.blocks, commitment, whole.root, bytes(len(salt)))
    with pytest.raises(ValueError, match="not of this W under its salt"):
        device.store(canonical_json_bytes(other.to_json()))


def test_one_honest_run_is_accepted_and_the_verifier_keeps_the_setup_python_gives_at_its_salt() -> None:
    r, kept, salts = setup_run(STORE, POINT)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    salt, = set(salts)
    assert len(salts) == POINT.params.segments and len(salt) == setup.SALT_BITS // 8
    q, w = POINT.params, period_prover.payload(STORE, POINT)
    commitment = setup.commit(q, w)
    vk = setup.verifier_key_from_encoding(q, None, commitment, salt, period_prover.encode(q, salt, w))
    assert set(kept) == {POUS_P2_SETUP}
    assert bytes.fromhex(kept[POUS_P2_SETUP]) == canonical_json_bytes(R.Setup(q.blocks, commitment, vk.root, salt).to_json())


def test_a_segment_sent_in_another_s_place_is_refused_with_the_setup_check_s_refusal() -> None:
    honest = period_prover.setup_programs(STORE, POINT)["segment"]
    first = lambda asked: honest(asked[:-4] + bytes(4))  # noqa: E731
    r, kept, salts = setup_run(STORE, POINT, {"segment": first})
    q, w = POINT.params, period_prover.payload(STORE, POINT)
    segment = period_prover.encode_segment(q, salts[0], w, 0)
    with pytest.raises(ValueError) as refused:
        setup.verifier_key_from_encoding(q, None, setup.commit(q, w), salts[0], [segment, segment])
    assert r.outcomes["verifier"] == {
        "outcome": {"run": [], "place": 2 + q.segments, "reason": f"{POUS_P2_SETUP}: reject: segment 1: {refused.value}"},
        "refused": "abort"}
    assert kept == {}
