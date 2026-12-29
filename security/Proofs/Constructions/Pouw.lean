import Proofs.Constructions.Pouw.General

/-!
# PoUW: what ties the deployed Pearl+ check to its library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PearlPlus.lean`. This folder
holds what reads the deployed check (`PouwVerifier.PearlPlus.check`):

* `Refines.lean`: the deployed check refines the library's (`refines_tile`, `refines`, `refines_declared`).
* What `Refines.lean` reads: `Relation`, `Verifier`, `Sound` and `Sound/`, `Extract`, `Tied` and `Declared` take an
  accept of the deployed bytes to tile equations, salts and declared operands; `Coins` and `Graph` are its run as Core's
  graph; `Published`, `Caught`, `Tiles`, `TicketProver`, `Weights`, `Salt`, `Passes`, `Sample` and
  `General` carry that to a prover's runs over both challenges.
* `sampleWithin_one`: the premise on the sample, `SampleWithin`, can hold.
* `Correct.lean`: the useful output read off a deployed tile is within a bound of the plain product.
* `Prove.lean`, `Prove/`: the honest prover, compiled as `pearl-prove`, whose run the deployed check accepts.

`Refines`, `Correct` and `Prove/` are roots of their own.

What the deployed check does not establish:

* `converse_fails_y`: where a call commits its outputs y, the deployed equation refuses an opening whose y rows do not
  open, which the library's words of the opening do not show (`openingOf_y`).
* `epsilon_three`: at the lists' three samples the published ε is about 78.5%.
-/
