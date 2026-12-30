module

public import Proofs.Constructions.PoUB.Binding
public import Proofs.Constructions.PoUB.HonestLog
public import Proofs.Constructions.PoUB.Witness

/-!
# PoUB: what ties the deployed P2 check to its library

The protocol, its headline and its hypotheses are stated in `experimental/constructions/PoUB.lean`. This folder holds what
reads the deployed check (`P2Protocol.check`):

* `Refines`, `RefinesSession`, `RefinesDecoded`, `RefinesSampler` (roots of their own): the deployed check refines the
  library's (`refines`, `refines_decoded`), and its draw is fair, so the library's headline holds there (`samplerFair`,
  `deployed_headline`). They read `Verifier`, `Relation`, `Requests`, `Replay`, `Tree`, `Close`, `Decode` and `Sound`:
  what each request of a session does, and what an accept establishes.
* `RefinesCount`, `RefinesPooled` (roots of their own): the counts over the attester's coins for any deployed prover, no
  hash assumed, on a commitment the verifier decoded: the receipts left unanswered (`deployed_point`), the same on the
  evidence the prover relays where the attester signs its own log alone (`Signs`) and its close is not broken
  (`relayed_point`), and the credit, by the pooled count
  (`pooled_count`, `exceeds_point`, `credited_point`, `relayed_credited_point`; at equal windows, `deployed_point_even`).
* `layout_eq` (`RefinesDriver`): the order those counts are over is the deployed one. `decoded_of_evidence` (`Decode`):
  evidence read by the deployed decoder meets the premise that its lines are decoded, whatever its bytes.
* An accepted run of Core's `Rounds.poub` is a case the deployed check accepts (`p2_accepted`, `Graph`), so it meets the
  check's relation (`p2_relation`).
* For any prover in that graph's message order, not the deployed one (`ReceiptProver`): the bound on
  receipts whose row does not carry the store's block (`sampling_graph_point`); at most 8,224 bytes are credited for each
  receipt that does (`credited_graph`), both probabilities over the attester's coins at `2^-40` and the binding term, on
  runs with no break of the store's root or of the close, given PoUS's setup (`Stored`) and trust in the attester's
  device (`Faithful`); and the binding term of both, a pass's collision across continuations, bounded on
  `cr/sha-512` (`binding_graph`, `Binding`). `Lines`: the attester's log is decoded. `Numbers`: the pooled bound at concrete
  parameters.
* `Compose`: the credited units' presence (`present_bound`), for a sketch model of 16 sign rows. No
  premise ties the model's keys, device or row count to the registration's, so at a registration of 64 rows the premises
  can still be met, by a model that is not of its sketch. It takes SHA-512's keys as within an error of uniform (`SketchHashRandom`), which is false
  of the fixed function at a small error. `Witness`: its premises hold together, on `Presentable`, a `Prop` still to be
  proved, at ideal keys.
* When the check accepts: `Complete`, `AcceptSession`, `AcceptLog` (`accept_ok`, on `Presentable`). `Rank`: the proof of the deployed premise
  `SketchRank` at `2^-95`.

What the deployed check does not establish:

* `credit_uncharged`: the published credit is before every charge.
* `published`, `published_lt_sketch`: the published error, `2^-40` and `2^-64` a sample, leaves out the
  sketch term, which alone is over `2^23` times larger at the code's own budget.
* `same_bytes_two_ops`: a line's bytes alone do not name the request; two values that decode to equal bytes can differ in it.
-/

@[expose] public section
