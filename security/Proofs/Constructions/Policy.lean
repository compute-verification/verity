module

public import Proofs.Constructions.Policy.Complete
public import Proofs.Constructions.Policy.Graph

/-!
# Policy: what ties the deployed check to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/Policy.lean`. This folder holds
what reads the deployed check (`InferenceOnlyVerifier.Protocol.check`):

* `Refines.lean` (a root of its own): the deployed check accepts exactly when the library's does (`refines_iff`, on a case in
  its form that carries the auditor's limits), and an
  accepted run of the graph on the deployed bytes gives the library's check (`play_refines`).
* What it reads: `Relation`, `Verifier`, `Sound` and `Complete`, the deployed accept as a statement on a registered
  circuit; `Graph`, the deployed check as Core's `Rounds.policyCheck`. `evaluate_describe`: the described circuit computes
  the registered one, where every gate is one bit. `roots`: an accept puts every registered gate under a root the deployment's first record registers.

What the deployed check does not establish:

* `vacuous`: at limits read off the division itself, every division of every circuit is accepted.
-/

@[expose] public section
