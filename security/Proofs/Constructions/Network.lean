import Proofs.Constructions.Network.SpanSound

/-!
# Network accounting: what ties the deployed checks to the library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/Network.lean`. This folder
holds what reads the deployed checks:

* `Refines.lean` (a root of its own): the deployed period check refines the library's (`refines`). It reads `Verifier`,
  the four deployed checks and what an accept of the period's says.
* Checks of other deployed executables, which the library does not state: `Relation`, `Sound` (the records check),
  `Rows`, `RowsComplete` (the rows check, which the relay launches), `Span`, `SpanRows`, `SpanSound` (the span check,
  whose count the counted wipe reads: `Wipe/Counted.lean`, `Wipe/CountedComplete.lean`).
-/
