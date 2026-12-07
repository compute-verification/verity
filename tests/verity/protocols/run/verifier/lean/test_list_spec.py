"""Remote and onsite as specs: after `spec`, each composite's executable hosts its list (`Core.Remote.V1.list`,
`Core.Onsite.list`, `Core.Onsite.countedList`) under the composite's id, with the verifier and the prover as its
parties. The list's rule and each refusal it adds are its package's `#guard`s (`CoreComposition/Guards.lean`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import verity_difftest as D

ROOT = Path(__file__).resolve().parents[6]
LISTS = {"verity/onsite/counted/v1": ("verity/protocols/run/verifier/onsite", "onsite-counted"),
         "verity/onsite/v1": ("verity/protocols/run/verifier/onsite", "onsite"),
         "verity/remote/v1": ("verity/protocols/run/verifier/remote", "remote-v1")}


@pytest.mark.parametrize("id", sorted(LISTS))
def test_a_composite_s_executable_hosts_its_list(id: str) -> None:
    package, name = LISTS[id]
    exe = D.build(ROOT / package, name)
    ids = subprocess.run([exe, "spec", "ids"], capture_output=True, text=True, check=True)
    assert ids.stdout.split() == [id]
    ask = json.dumps({"ask": "parties", "spec": id}) + "\n"
    parties = subprocess.run([exe, "spec", "serve"], input=ask, capture_output=True, text=True, check=True)
    assert json.loads(parties.stdout) == ["verifier", "prover"]
