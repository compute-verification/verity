import Proofs.Constructions.Poub.Exhibit

/-!
# PoUB: what ties the deployed P2 check to its library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PoUB.lean`. This folder holds what
reads the deployed check (`P2Protocol.check`):

* `Refines`, `RefinesSession`, `RefinesDecoded`, `RefinesSampler` (roots of their own): the deployed check refines the
  library's (`refines`, `refines_decoded`), and its draw is fair, so the library's headline holds there (`samplerFair`,
  `deployed_headline`). They read `Verifier`, `Relation`, `Replay`, `Tree`, `Close`, `Decode` and `Sound`: what an accept
  establishes.
* What the library does not state: the pooled bound and the receipts' binding term, for any strategy on Core's `play`
  (`Graph`, `Lines`, `Strategy`, `Play`, `Binding`; numbers in `Numbers`), and the credited units' presence (`Compose`).
* `Exhibit`: the honest prover at which `sampling_play_bound`'s hypotheses hold (`honest_point`), and its accepted run
  (`example_outcome`). It reads `Frames`, `Example` and `Witness`.
* When the check accepts: `Complete`, `AcceptSession`, `AcceptLog` (`accept_ok`). `Rank`: the proof of the deployed premise
  `SketchRank` at `2^-95`. `ExamplePoint` (a root of its own): an accepted run with receipts left unopened.
-/
