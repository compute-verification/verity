"""Remote and onsite as specs: after `spec`, each composite's executable hosts its list (`Core.Remote.V1.list`,
`Core.Onsite.list`, `Core.Onsite.countedList`) under the composite's id, onsite's hosts its memory accounting's beside
it (`Core.Onsite.memory`), and `product` hosts both composites' (`Core.Composites.lists`) and the three that are no
list: PoUS's setup, and Pearl+'s run and registration's log's check with their statements said first
(`Core.Composites.specs`). A list's parties are the
verifier and the prover, and each attester of an entry that is its run's own rounds: the memory attester in onsite's
two, for PoUS, PoUB and the wipe, and the network attester in onsite's, for the network period. Pearl+'s run, its own
rounds in remote's and onsite's, is between the prover and the verifier. A configuration that names a list builds
to it on the one loop (`verity.build.build`). The list's rule and each refusal it adds are the protocol examples' test
package's `#guard`s (`tests/verity/protocols/lean/ProtocolExamples/CompositionGuards.lean`). The host answers a list's
entries, by id, in its order, and none for a spec that is no list."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import verity_difftest as D
from verity import build as K
from verity.runtime import loop

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

ROOT = Path(__file__).resolve().parents[6]
ONSITE, REMOTE = "verity/protocols/onsite/verifier/lean", "verity/protocols/remote/verifier/lean"
CHECKS = ("verifier", "prover")
#: PoUS's setup, and Pearl+'s run and registration's log's check with their statements said first: specs that are no list
SETUP, PEARL_PLUS = "verity/pous/p2/v4/setup", "adaptive(verity/pouw/pearl-plus/v1)"
REGISTRATION = "adaptive(verity/registration/log/v1)"
PARTIES = {"verity/onsite/counted/v1": CHECKS, "verity/onsite/memory/v1": (*CHECKS, "memory"),
           "verity/onsite/v1": (*CHECKS, "network", "memory"), "verity/remote/v1": CHECKS, SETUP: ("prover", "verifier"),
           PEARL_PLUS: ("prover", "verifier"), REGISTRATION: ("prover", "verifier")}
#: each executable that hosts specs after `spec`, with their ids in the order it prints them
HOSTS = {(ONSITE, "onsite"): ["verity/onsite/v1", "verity/onsite/memory/v1"],
         (ONSITE, "onsite-counted"): ["verity/onsite/counted/v1"],
         (ONSITE, "product"): ["verity/onsite/v1", "verity/remote/v1", SETUP, PEARL_PLUS, REGISTRATION],
         (REMOTE, "remote-v1"): ["verity/remote/v1"]}


@pytest.mark.parametrize("host", sorted(HOSTS), ids=lambda h: h[1])
def test_an_executable_hosts_its_specs(host: tuple[str, str]) -> None:
    exe = D.build(ROOT / host[0], host[1])
    ids = subprocess.run([exe, "spec", "ids"], capture_output=True, text=True, check=True)
    assert ids.stdout.split() == HOSTS[host]
    for id in HOSTS[host]:
        assert loop.Hosted.of((str(exe), "spec"), id).parties == PARTIES[id]


@pytest.mark.parametrize("id", HOSTS[(ONSITE, "product")])
def test_a_configuration_builds_to_the_spec_it_names_on_the_loop(id: str) -> None:
    built = K.build({"protocol": id}, (str(D.build(ROOT / ONSITE, "product")), "spec"))
    assert built.manifest.protocol == id and tuple(built.parties) == PARTIES[id]
    assert all(isinstance(party(), loop.LoopParty) for party in built.parties.values())


#: each list's entries, in its order, as `product spec` answers them
ENTRIES = {"verity/onsite/v1": ("verity/certifier/v0", "verity/inference-only/v0", "verity/pous/p2/v4/run",
                                "verity/pouw/pearl-plus/v1", "verity/remote-bandwidth/p2/v0", "verity/sampled-proofs/v1",
                                "verity/wipe/v0"),
           "verity/remote/v1": ("verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"),
           SETUP: (), PEARL_PLUS: (), REGISTRATION: ()}


@pytest.mark.parametrize("id", HOSTS[(ONSITE, "product")])
def test_the_host_answers_a_specs_entries_in_its_order(id: str) -> None:
    assert loop.Hosted.of((str(D.build(ROOT / ONSITE, "product")), "spec"), id).entries == ENTRIES[id]
