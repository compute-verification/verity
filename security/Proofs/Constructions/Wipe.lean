import Proofs.Constructions.Wipe.Complete
import Proofs.Constructions.Wipe.Listed

/-!
# The wipe: what ties the deployed checks to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/Wipe.lean`. This folder holds what
reads the deployed checks:

* `Refines.lean` (a root of its own): the deployed last round refines the library's check and publishes its formula
  (`refines`, `publishes`, `counted_publishes`). It reads `Verifier`, `Relation` and `Codec`.
* `Sound`, `Complete`, `Listed`: what that round's accept establishes and when it accepts, and that onsite's list runs it.
  The list's accept certifies nothing (`certifies_nothing`).
* `Counted`, `CountedComplete`, `Composite`: the counted check, beside the network attester's span, and the composite
  `onsite-counted`. They build by name: imported here they pass the limit on memory mappings.
-/
