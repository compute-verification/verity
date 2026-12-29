import Proofs.Constructions.Poub.Binding
import Proofs.Constructions.Poub.HonestLog
import Proofs.Constructions.Poub.Witness

/-!
# PoUB: what ties the deployed P2 check to its library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PoUB.lean`. This folder holds what
reads the deployed check (`P2Protocol.check`):

* `Refines`, `RefinesSession`, `RefinesDecoded`, `RefinesSampler` (roots of their own): the deployed check refines the
  library's (`refines`, `refines_decoded`), and its draw is fair, so the library's headline holds there (`samplerFair`,
  `deployed_headline`). They read `Verifier`, `Relation`, `Requests`, `Replay`, `Tree`, `Close`, `Decode` and `Sound`:
  what each request of a session does, and what an accept establishes.
* `RefinesCount`, `RefinesPooled` (roots of their own): the counts over the attester's coins for any deployed prover, no
  hash assumed: the receipts left unanswered (`deployed_point`, `relayed_point`), and the credit, by the pooled count
  (`pooled_count`, `exceeds_point`, `credited_point`, `relayed_credited_point`; at equal windows, `deployed_point_even`).
* On Core's graph (`Graph`), for any prover: the bound on receipts whose row does not carry the store's block (`Strategy`),
  and its binding term, a pass's collision across continuations, bounded on `cr/sha-512` (`Binding`). `Lines`: the
  attester's log is decoded. `Numbers`: the pooled bound at concrete parameters.
* `Compose`: the credited units' presence (`present_bound`). `Witness`: its premises hold together.
* When the check accepts: `Complete`, `AcceptSession`, `AcceptLog` (`accept_ok`). `Rank`: the proof of the deployed premise
  `SketchRank` at `2^-95`.

What the deployed check does not establish:

* `credit_uncharged`: the published credit is before every charge.
* `published_lt_sketch`: the published error leaves out the sketch term, which alone is over `2^23` times larger at the
  code's own budget.
* `same_bytes_two_ops`: a line's bytes alone do not name the request; two values that decode to equal bytes can differ in it.
-/
