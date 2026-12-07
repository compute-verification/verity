"""Remote and onsite as specs: after `spec`, each composite's executable hosts its list (`Core.Remote.V1.list`,
`Core.Onsite.list`, `Core.Onsite.countedList`) under the composite's id, onsite's hosts its memory accounting's beside
it (`Core.Onsite.memory`), and `product` hosts both composites' (`Core.Composites.lists`). A list's parties are the
verifier and the prover, and each attester of an entry that is its run's own rounds: the memory attester in onsite's
two, for PoUS, PoUB and the wipe, and the network attester in onsite's, for the network period. Pearl+'s run, its own
rounds in remote's and onsite's, is between the prover and the verifier. A configuration that lists a composite's
subprotocols builds to that list on the one loop
(`verity.build.build`). The list's rule and each refusal it adds are its package's `#guard`s
(`CoreComposition/Guards.lean`)."""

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
ONSITE, REMOTE = "verity/protocols/run/verifier/onsite", "verity/protocols/run/verifier/remote"
CHECKS = ("verifier", "prover")
PARTIES = {"verity/onsite/counted/v1": CHECKS, "verity/onsite/memory/v1": (*CHECKS, "memory"),
           "verity/onsite/v1": (*CHECKS, "network", "memory"), "verity/remote/v1": CHECKS}
#: each executable that hosts lists after `spec`, with their ids in the order it prints them
HOSTS = {(ONSITE, "onsite"): ["verity/onsite/v1", "verity/onsite/memory/v1"],
         (ONSITE, "onsite-counted"): ["verity/onsite/counted/v1"],
         (ONSITE, "product"): ["verity/onsite/v1", "verity/remote/v1"],
         (REMOTE, "remote-v1"): ["verity/remote/v1"]}


@pytest.mark.parametrize("host", sorted(HOSTS), ids=lambda h: h[1])
def test_an_executable_hosts_its_lists(host: tuple[str, str]) -> None:
    exe = D.build(ROOT / host[0], host[1])
    ids = subprocess.run([exe, "spec", "ids"], capture_output=True, text=True, check=True)
    assert ids.stdout.split() == HOSTS[host]
    for id in HOSTS[host]:
        assert loop.Hosted.of((str(exe), "spec"), id).parties == PARTIES[id]


@pytest.mark.parametrize("id", sorted(K.COMPOSITES))
def test_a_configuration_builds_to_its_composite_s_list_on_the_loop(id: str) -> None:
    names = K.COMPOSITES[id]
    built = K.build({"protocols": list(names)}, {n: K.Component(n, n, ()) for n in names},
                    (str(D.build(ROOT / ONSITE, "product")), "spec"))
    assert built.manifest.protocol == id and tuple(built.parties) == PARTIES[id]
    assert all(isinstance(party(), loop.LoopParty) for party in built.parties.values())
