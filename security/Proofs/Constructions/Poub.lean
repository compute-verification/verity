import Proofs.Constructions.Poub.Tree
import Proofs.Constructions.Poub.Relation
import Proofs.Constructions.Poub.Decode
import Proofs.Constructions.Poub.Replay
import Proofs.Constructions.Poub.Close
import Proofs.Constructions.Poub.Verifier
import Proofs.Constructions.Poub.Sound
import Proofs.Constructions.Poub.Compose
import Proofs.Constructions.Poub.Complete
import Proofs.Constructions.Poub.AcceptSession
import Proofs.Constructions.Poub.AcceptLog
import Proofs.Constructions.Poub.Rank
import Proofs.Constructions.Poub.Witness
import Proofs.Constructions.Poub.Graph
import Proofs.Constructions.Poub.Lines
import Proofs.Constructions.Poub.Strategy
import Proofs.Constructions.Poub.Example
import Proofs.Constructions.Poub.Play
import Proofs.Constructions.Poub.Binding
import Proofs.Constructions.Poub.Frames
import Proofs.Constructions.Poub.Exhibit

/-!
# PoUB, proof of useful bandwidth (P2)

## (i) What the prover has to answer

Fixed before any coin: the declaration (the auditor's params, among them the trusted attester keys and the root of
PoUS's store `C*`, and the request, held to `P2Session.SESSION`: six windows of at least four passes, 1,024 samples a
window), the registration of `C*` under that root, the plan of units every pass reads, and the prover's strategy. The
attester draws each window's challenge `c_t` and its closing coins uniformly. Pass `i` of window `t` has the seed
`s_(t,i) = SHA-512(SEED_DOMAIN ‖ c_t ‖ i ‖ r_(t,i−1))` (`Poub.seed`), where `r_(t,i−1)` is the root the prover sent
before it (the previous window's last, or the registration's digest). For each unit `g` of the plan, the receipt is
`SHA-512(Z(domain ‖ s_(t,i)) ‖ g ‖ σ)`, where the sketch `σ = S(s_(t,i)) · u_g` is 16 (or 64) ±1 dot products with the
unit's bytes. The receipts are committed under `r_(t,i)`. Then the closing coins draw `min(1024, U_t)` of the window's
`U_t` receipts, which are opened against `r_(t,i)` and `C*` and recomputed.

Order. In the graph (`Graph.lean`, Core's `Rounds.poub`), the attester sends all six challenges, the prover every root,
the attester all closing coins, the prover every opening, and the attester runs the deployed check on its signed log of
them. The deployed session releases `c_t` at window `t − 1`'s boundary and closes window `t` before window `t + 1`'s
roots. Graph.lean's docstring names each difference (B1 to B7). The prover still chooses, after the challenges: each
window's number of passes (at least four) and every root, any 64 bytes. So it chooses every seed but `s_(0,0)`, and can
try many roots (through its leaf salts) for the next seed it prefers. After the coins it chooses the openings.

## (ii) What acceptance establishes

* `relation_of_accept`, `p2_relation`, `strategy_accepted` (one execution, no assumption). Every sampled receipt opens:
  its four blocks are on `C*`'s root, its leaf is on `r_(t,i)`, and it equals the receipt above of those blocks under
  `s_(t,i)`. So a receipt binds `(s_(t,i), g, σ)`: a function of the unit through its sketch only (`receipt_of_sketch`).
  It is fixed after the seed and before the closing coins.
* `store_receipt` (one execution, an explicit break). An opened receipt is the store's unit's, or a SHA-512 collision is
  exhibited. `coin_of_close`: the logged coins are the attester's, or an LMS forgery or a SHA-512 collision is
  exhibited.
* `liveRun`, `window_fixed` (every execution at one seed, no assumption). On the graph's order, every window is the same
  at every value of the closing coins, for every strategy. The deployed order is not covered.
* `sampling_play` (a probability over the closing coins, for every Core `Strategy` on `play`). The run is accepted with
  more wrong receipts than the pooled bound at `δ` with probability at most `δ` plus the binding term. `credited_play`
  says the same for the bytes credited, at `2^-40` plus the binding term. Hypotheses: `Stored` (a fact of PoUS's setup)
  and `Faithful` (trust in the attester device). The attester's log is decoded for every strategy (`decoded_logOf`).
* `binding_graph`, `shown_fixed` (`Binding.lean`; a probability over the closing coins, for every strategy). The binding
  term is at most `Σ_t √(U_t·1,024)·q_t/2^256.5`, `U_t` the session's bound on window `t`'s receipts: a number no
  outcome's window exceeds, `2^64 − 1` if none is known, which the check enforces. A prover that picks unequal windows
  pays each window's own term. One hypothesis, an explicit break returned as an advantage term: claim `cr/sha-512` at
  window `t`'s fork finder, the SHA-512 collision finder built from the strategy, which runs the strategy and the check
  on two values of the closing coins from window `t`'s on and costs `q_t` SHA-512 calls, the prover's hash budget.
  Without the claim the term is `Σ_t √(U_t·1,024·fork_t)`, `fork_t` the chance those two runs exhibit a collision
  (`binding_graph_fork`). That a window's roots don't split between two values of the closing coins is no assumption:
  the graph delivers every closing coin after the last root. The deployed order is not covered. `rawBindingBound`
  proves `RawBindingBound`, for any session, with the split left in.

At a parameter point (`Numbers.lean`; `sampling_play_point`, `sampling_play_even`, `credited_play_point` in `Play.lean`;
each a probability over the closing coins, with `sampling_play`'s hypotheses and no other). At the session the check
pins, six windows of `min(1024, U_t)` samples at `δ = 2^-40`: an accepted run with more than 2.71% of its receipts wrong
has probability at most `2^-40` plus the binding term, whatever sizes the prover picks (`ln(2^40)/1,024`: one window
holding nearly every receipt takes the whole budget); with six windows of one size `U ≥ 1,024`, more than 0.4502511%
(at `U` = 1,024 every receipt is opened and the share is 0). The share would fall under 10%, 5% and 1% at 44, 91 and 460
samples a window for equal sizes, and the 2.71% figure at 278, 555 and 2,773; the check admits only 1,024. The credit:
but for `2·(2^-40 +` the binding term`)`, it is at most 8,224 bytes for each correct receipt and at least 97.29% of the
receipts are correct. With the binding term bounded (`sampling_play_bound`, `sampling_play_even_bound`,
`credited_play_bound`) it is `6·√(U·1,024)·q/2^256.5` for six windows of at most `U` receipts at `q` SHA-512 calls each:
at most `6·2^-119` whatever sizes the prover picks at `q = 2^100` (`error_most`: the 2.71% bound holds but for
`2^-40 + 6·2^-119`), `6·2^-155` at `q = 2^64`, and `6·2^-180` at `U = 2^14`, `q = 2^64` (`binding_numbers`). At the
honest prover every hypothesis but the claim is proved (`honest_point`, `Exhibit.lean`; a probability over the
attester's coins): the store is on its root, the attester's one close at each outcome carries its closing coins, read
back across the byte boundary (`Frames.lean`: `bytes?_bitsOf`, `frames?_frame`), and its windows' bound is `2^64 − 1`.
Its `play` is accepted at one outcome (`example_outcome`, then a `#guard`: one execution, by evaluation), so the bound
is not vacuous there. The claim stays an explicit break: at the honest prover it says SHA-512 has no collision among the
messages the checks hash. What remains: the deployed order of delivery (B2), a cost model tying `q` to the prover, and
`ReadsCharged`. An honest run of 1,600 receipts, 256 never opened, is accepted by evaluation and credited 1,565
receipts' bytes; at its sizes the pooled bound is 34.31 receipts (`ExamplePoint.lean`, `pooled_run`).
* `present_bound`, `sketch` (a probability). Each credited unit was in memory or on a chip during its pass. This rests
  on an idealized primitive (`SketchHashRandom`, SHA-512 as a random oracle), a uniform store, and a restriction on the
  kind of computation (`Present`, `Receipted`, `KeyBudget`: devices that store sectors verbatim). It is no headline.

What acceptance does not establish. It does not show that any bytes crossed a particular interface; that needs a
hardware argument (`ReadsCharged` is an open `Prop`). It does not show on which device a sketch was computed: the check reads only the prover's messages
(`caseOf_eq`), so a second device holding `C*` can compute the sketches. The sketch's 512 bits per unit per pass (at 16
rows) limit only a counting argument over what the receipts determine; they say nothing about the cost of computing a
sketch, which is Core's to state.

## (iii) How Verity uses it

No Lean theorem of Verity reads these results yet. The first missing hypothesis is a chained window: `Rounds.poub`
returns only its verdict bit, so one window's last root can't feed the next window's seed, nor its coins the prover. A
session is its repetition once a window's graph takes the previous root and the earlier coins as inputs and outputs its
last root. After that, `Verity.PoUB.Requires` needs the node's incoming traffic in each window as a certified record,
which this check does not read.

Files: `Verifier` (the check, `relation_of_accept`), `Relation`, `Tree`, `Close`, `Decode`, `Replay`, `Sound`,
`Compose`, `Rank`, `Complete`, `AcceptSession`, `AcceptLog`, `Witness` (the earlier analysis); `Graph`, `Strategy`,
`Lines` (its log decoded), `Play` (the graph, a strategy on it); `Binding` (the binding term, bounded); `Frames` (the
byte boundary read back); `Exhibit` (the honest prover, every hypothesis but the claim proved, and its run accepted by
evaluation); `Numbers` (the pooled bound at concrete parameters); `Example` (an honest run through `play`, accepted by
evaluation; its declaration is not decoded from bytes, and its attester's key is computed from the signature);
`ExamplePoint` (one with receipts left unopened, a lake root of its own: its evaluation takes minutes).
-/
