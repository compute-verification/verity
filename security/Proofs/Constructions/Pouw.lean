import Proofs.Constructions.Pouw.General

/-!
# PoUW: what ties the deployed Pearl+ check to its library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PearlPlus.lean`. This folder
holds what reads the deployed check (`PouwVerifier.PearlPlus.check`):

* `Refines.lean`: the deployed check refines the library's (`refines_tile`, `refines`, `refines_declared`).
* What `Refines.lean` reads: `Relation`, `Verifier`, `Sound` and `Sound/`, `Extract`, `Tied` and `Declared` take an
  accept of the deployed bytes to tile equations, salts and declared operands; `Coins` and `Graph` are its run as Core's
  graph; `Published`, `Caught`, `Tiles`, `TicketProver`, `Ordered`, `Weights`, `Salt`, `Passes`, `Sample`, `Numbers` and
  `General` carry that to a prover's runs over both challenges.
* `Prove.lean`, `Prove/`: the honest prover, compiled as `pearl-prove`, whose run the deployed check accepts.

`Refines` and `Prove/` are roots of their own.
-/
