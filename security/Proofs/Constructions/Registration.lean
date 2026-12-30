module

public import Proofs.Constructions.Registration.Complete
public import Proofs.Constructions.Registration.Encode

/-!
# Registration: what ties the deployed check to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/Registration.lean`. This folder
holds what reads the deployed check (`Core.Registration.check`):

* `Refines.lean` (a root of its own): the deployed check accepts a log exactly when the library's fold does
  (`refines_iff`), and an accepted run of the library's graph on the deployed entries gives it (`play_refines`).
  `registeredAtSetup_of_library`: the library's `registeredAtSetup`, not its headline, of the logs the deployed check
  accepts, where no two that share a head collide (`clean`) and on `reads`, a `Prop` still to be proved of a run.
* What it reads: `Relation`, `Verifier` and `Sound`, an accepted log as the model's; `Encode`, that an entry's canonical
  text determines it.
* `Complete`: a log with no configuration item that satisfies the relation is accepted.

What the deployed check does not establish:

* `not_registrationSound`: the deployed `RegistrationSound` is false; a valid log can leave a boundary link uncertified.
  What it should say is proved: `facts`, the registered facts of a valid log, and `holds_iff_facts`, that the deployed
  `View.Holds` adds to them only that, onsite, a boundary link which states why no certifier splits it is certified.
-/

@[expose] public section
