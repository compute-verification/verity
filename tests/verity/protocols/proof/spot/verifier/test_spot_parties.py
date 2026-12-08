"""SPOT[Flock]'s own deployment as the deployment layer declares it (`parties.SPOT_MANIFEST`): three roles with no
outer prover, no pin and no composite; parameters out of range are refused; and the placement holds each party to its
principal's machine and the samples to a link no developer's machine relays.

In two stages (`parties.SPOT_TWO_MANIFEST`) the interior docket and the second-stage sample join SPOT[Flock]'s channels,
and the placement holds as SPOT[Flock]'s does."""

from __future__ import annotations

import pytest

from verity.protocol import place, site_of
from verity.protocols.proof.spot.verifier import parties as P
from verity.channel import Refused


def test_its_parties_and_channels_are_spots_three_roles_with_no_zk_server():
    assert {(r.name, r.principal) for r in P.SPOT_MANIFEST.parties} == {
        (P.CHALLENGER, "auditor"), (P.INFERENCE_SERVER, "developer"), (P.PROOF_SERVER, "developer"), (P.VERIFIER, "auditor")}
    assert {(c.sender, c.receiver, c.messages) for c in P.SPOT_MANIFEST.channels} == {
        (P.CHALLENGER, P.VERIFIER, ("Challenger",)), (P.VERIFIER, P.CHALLENGER, ("Done",)),
        (P.INFERENCE_SERVER, P.VERIFIER, ("Registration",)), (P.INFERENCE_SERVER, P.PROOF_SERVER, ("Replay",)),
        (P.VERIFIER, P.PROOF_SERVER, ("Draw",)), (P.PROOF_SERVER, P.VERIFIER, ("Proof",))}
    assert not any("pin" in r.needs for r in P.SPOT_MANIFEST.parties)
    assert P.SPOT_ID not in {i for subs in P.SUBPROTOCOLS.values() for i in subs.values()}


@pytest.mark.parametrize("bad", [{"blocks": 0, "coins": "simulated"}, {"blocks": 1, "coins": "gate"}])
def test_parameters_out_of_range_are_refused(bad):
    with pytest.raises(ValueError):
        P.spot_params_of(bad["blocks"], bad["coins"])


def test_the_placement_holds_each_party_to_its_principals_machine_and_the_samples_off_the_developers():
    every = sorted({n for r in P.SPOT_MANIFEST.parties for n in r.needs})
    machines = [{"name": "inference-1", "owner": "developer", "provides": every},
                {"name": "prover-1", "owner": "developer", "provides": every},
                {"name": "auditor-1", "owner": "auditor", "provides": every}]
    direct = [{"ends": [a, b], "latency_ms": 1} for a, b in (("inference-1", "prover-1"), ("inference-1", "auditor-1"),
                                                            ("prover-1", "auditor-1"))]
    bound = {P.INFERENCE_SERVER: "inference-1", P.PROOF_SERVER: "prover-1", P.CHALLENGER: "auditor-1",
             P.VERIFIER: "auditor-1"}
    assert place(P.SPOT_MANIFEST, site_of(machines, direct), bound).mode == "placed"
    with pytest.raises(Refused) as e:
        place(P.SPOT_MANIFEST, site_of(machines, direct), {**bound, P.VERIFIER: "prover-1"})
    assert e.value.name == "principal"
    relayed = [*direct[:2], {"ends": ["prover-1", "auditor-1"], "latency_ms": 1, "via": ["inference-1"]}]
    with pytest.raises(Refused) as e:
        place(P.SPOT_MANIFEST, site_of(machines, relayed), bound)
    assert e.value.name == "coins-hop"


def test_two_stages_add_the_interior_and_the_second_sample_to_spots_channels():
    spot = {(c.sender, c.receiver, c.messages) for c in P.SPOT_MANIFEST.channels}
    two = {(c.sender, c.receiver, c.messages) for c in P.SPOT_TWO_MANIFEST.channels}
    assert two - spot == {(P.VERIFIER, P.PROOF_SERVER, ("Draw", "Second")),
                          (P.PROOF_SERVER, P.VERIFIER, ("Interior", "Proof"))}
    assert spot - two == {(P.VERIFIER, P.PROOF_SERVER, ("Draw",)), (P.PROOF_SERVER, P.VERIFIER, ("Proof",))}
    assert {r.name: (r.principal, r.needs) for r in P.SPOT_TWO_MANIFEST.parties} == {
        P.CHALLENGER: ("auditor", ("host",)), P.INFERENCE_SERVER: ("developer", ("serve", "replay")),
        P.PROOF_SERVER: ("developer", ("interior", "prove")), P.VERIFIER: ("auditor", ("draw", "second", "audit"))}
    assert P.SPOT_TWO_MANIFEST.channel(P.VERIFIER, P.PROOF_SERVER).carries_coins
    assert {s.type: s.kind for s in P.SPOT_TWO_MANIFEST.messages if s.type in ("Interior", "Second")} == {
        "Interior": "commitment", "Second": "coins"}
    assert P.SPOT_TWO_MANIFEST.protocol == P.SPOT_ID
    assert P.PROTOCOL.chosen({"levels": 2}) is P.PROTOCOL


def test_two_stages_place_as_spot_does():
    every = sorted({n for role in P.SPOT_TWO_MANIFEST.parties for n in role.needs})
    machines = [{"name": n, "owner": o, "provides": every}
                for n, o in (("inference-1", "developer"), ("prover-1", "developer"), ("auditor-1", "auditor"))]
    direct = [{"ends": [a, b], "latency_ms": 1} for a, b in (("inference-1", "prover-1"), ("inference-1", "auditor-1"),
                                                            ("prover-1", "auditor-1"))]
    bound = {P.INFERENCE_SERVER: "inference-1", P.PROOF_SERVER: "prover-1", P.CHALLENGER: "auditor-1",
             P.VERIFIER: "auditor-1"}
    assert place(P.SPOT_TWO_MANIFEST, site_of(machines, direct), bound).mode == "placed"
    relayed = [*direct[:2], {"ends": ["prover-1", "auditor-1"], "latency_ms": 1, "via": ["inference-1"]}]
    with pytest.raises(Refused) as e:
        place(P.SPOT_TWO_MANIFEST, site_of(machines, relayed), bound)
    assert e.value.name == "coins-hop"
