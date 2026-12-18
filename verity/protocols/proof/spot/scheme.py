"""The sampled proofs' declaration in the one table (`verity.protocols.run.schemes`): a component that charges
nothing, under the composed id the accepted configurations list. The party's manifest and its registration records run
under ``verity/sampled-proofs/one-stage/v1`` (`verity.protocols.proof.spot.verifier.parties.MANIFEST`), its copy of
these parties and channels.

The built executables a sampled-proofs verdict runs (`EXECUTABLES`):

- ``spot-verifier``: the records audit's verdict of record on the registration, the sample and the proved blocks.
- ``spot-flock-caller``: the caller's check, which gates that verdict (`one_stage.verifier.check`).
- ``verity-verify-proof``: each sampled proof block's session, Flock's base verifier.
- ``vstar-recursive``: the composer's sampled-proofs row (``vstar-recursive sampled check``), from the proofs and
  public files.

Flock's outer prover (``flock-zk-server``) runs in the prover's environment and the table-read template's
(``flock-read-tmpl``) in the prover's compose: no verdict runs either."""
from __future__ import annotations


from verity.protocol import Channel, Role
from verity.protocols.accounting import scheme as S

CHARGES_NOTHING = S.Lacks("charges nothing: the sampled proofs credit no resource")
EXECUTABLES = (S.Executable("verity/protocols/proof/spot/verifier/lean", "spot-verifier"),
               S.Executable("verity/protocols/proof/spot_flock/verifier/lean", "spot-flock-caller"),
               S.Executable("verity/protocols/proof/flock/verifier", "verity-verify-proof"),
               S.Executable("verity/protocols/proof/spot_flock_recursion/verifier/lean", "vstar-recursive"))

S.register(S.Scheme(
    name="sampled-proofs",
    protocol="verity/sampled-proofs/v1",
    resource=CHARGES_NOTHING,
    blocks=CHARGES_NOTHING,
    assumptions=(),
    log=(),
    charges=(),
    parties=(Role("challenger", "auditor", needs=("host",)), Role("firewall", "developer", needs=("pin",)),
             Role("workers", "developer", needs=("serve",)),
             Role("verifier", "auditor", needs=("audit", "component", "product"))),
    channels=(Channel("challenger", "verifier", ("Challenger",), carries_coins=True),
              Channel("verifier", "challenger", ("Done",)),
              Channel("firewall", "verifier", ("Firewall",)),
              Channel("workers", "verifier", ("Registration",))),
    channel_schemas=S.Lacks("its messages' schemas are the verifier's manifest's"),
    colocated=(),
    needs=frozenset({"windows"}),
    depends=(),
    pieces={"workers": S.Launch(optional=("gate", "peer", "key", "gate-key", "loopback", "main-file"), reaches="challenger",
                                starts=("loopback", "main-file"), starts_optional=("loopback", "main-file"),
                                executables=EXECUTABLES)},
    answers=S.Lacks("has no piece that answers outside an exchange"),
    record="integrity",
    symbol=CHARGES_NOTHING,
    published=CHARGES_NOTHING,
    check=S.Lacks("the sampled proofs' verifier of record is their party's, which the one table does not load"),
    reader=CHARGES_NOTHING,
    premises=CHARGES_NOTHING,
    tables=CHARGES_NOTHING,
    output_format=CHARGES_NOTHING,
    product_family=CHARGES_NOTHING,
    y_committed=CHARGES_NOTHING,
    salt_open_root=CHARGES_NOTHING,
    kernels=CHARGES_NOTHING,
))
