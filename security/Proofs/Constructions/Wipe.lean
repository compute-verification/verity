module

public import Proofs.Constructions.Wipe.Complete

/-!
# The wipe: what ties the deployed checks to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/Wipe.lean`. This folder holds what
reads the deployed checks:

* `Refines.lean` (a root of its own): the deployed last round refines the library's check and publishes its formula
  (`refines`, `publishes`, `counted_publishes`). It reads `Verifier`, `Relation` and `Codec`.
* `Sound`, `Complete`: what that round's accept establishes and when it accepts.
  The list's accept certifies nothing (`certifies_nothing`).
* `attester_is_run` (`Complete`): the attester the list runs is the device model's, where its reads are answered right and
  in time.
* `Counted`, `CountedComplete`, `Composite`: the counted check, beside the network attester's span, and the composite
  `onsite-counted`. They build by name: imported here they pass the limit on memory mappings.

What the deployed check does not establish:

* `erasure_needs_prf`: the PRF term cannot be dropped; a server that finds the key from the labels keeps its prior bits.
* `survivorBound_vacuous`: the deployed `WipeSurvivorBound` says nothing of the list's check, which certifies no accept;
  `survivorBound_misses_counted`: nor of the counted one.
* `egress_saturated`: the list's check publishes the saturated egress count, whatever the evidence gives.
* `short_wipe_says_nothing`: a counted wipe of a MiB or less certifies more foreign bits than it has memory.
* `memory_unheld`: the counted check accepts two wipes that declare different memory, comparing neither with what the
  auditor asked for.
* `started_unchecked`: nothing checks `started`; an accepted counted wipe can name certificates the network attester
  never gave.
-/

@[expose] public section
