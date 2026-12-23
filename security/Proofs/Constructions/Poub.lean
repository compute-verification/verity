import Proofs.Constructions.Poub.Relation
import Proofs.Constructions.Poub.Replay
import Proofs.Constructions.Poub.Verifier
import Proofs.Constructions.Poub.Sound
import Proofs.Constructions.Poub.Compose
import Proofs.Constructions.Poub.Complete
import Proofs.Constructions.Poub.Witness
import Proofs.Constructions.Poub.Adapter

/-!
# PoUB, proof of useful bandwidth: the reader's map

Memory-bandwidth accounting by sketch receipts over sampled units: scheme P2 (`verity/remote-bandwidth/p2/v0`), the one
onsite Verity lists. In each of six windows the prover reads its plan of PoUS's store `C*` at least four times, a pass at
a time, and sends each pass's receipt root; after the roots, fresh coins draw 1,024 of the window's receipts (all, if
fewer), and each drawn receipt opens against its pass's root and `C*`'s. The memory challenger signs the log; the
verifier replays it. The older v0 (`Poub.Session` over its own codec, `LineHeld`) is on no list and is **not covered**.

## The files

* `Relation.lean`: what an accept establishes. `Opens` (one receipt), `Audited` (one window), `Relation` (the run), and
  `Stored`, `StoreBreak` (a store under the root, and a break of it in the log's own data).
* `Replay.lean`: the invariant of the log's replay (`Good`, `Good.step`, `replay_good`), from one fact: nothing a sampled
  window's record reads ever changes (`Later`, `Good.record_eq`).
* `Verifier.lean`: `verify`, the deployed check (`P2Protocol.check`); `verify_iff`, `relation_of_accept`,
  `accept_of_relation`.
* `Sound.lean`: (a) `store_receipt`, `leaf_accepts`; (b) `sampling`, `credited_bound`; (c) `sketch`; (d) `error`,
  `published`, `published_lt_sketch`.
* `Compose.lean`: `present_bound`, the sampling and sketch bounds on one space.
* `Complete.lean`: `complete`, an honest run that `verify` accepts, evaluated, and `HonestAccepted`.
* `Witness.lean`: `premises_hold`, `present_bound`'s run premises together, from one accepted case.
* `Adapter.lean`: the only file that reads Core: `requires`, `answers_cap`, `credit_gap`.

## Headlines

* `relation_of_accept` (**unconditional**): `verify p c e = .accept out prof` gives a session `s` with
  `Relation p c e out s`: the registered root is PoUS's, a trusted key signed the case, the log replays to six windows,
  and in each the samples are the verifier's draw from the coins released at its close and every one opens. With
  `accept_of_relation`, `complete` is an equivalence.
* `sampling` (**conditional**): under `Stored`, `LiveRun` and `CoinsReleased`, for every strategy, the probability over the challenger's
  coins that its log is accepted, holds no `StoreBreak`, and has more wrong receipts than the pooled bound at `δ`, is at
  most `δ` plus the receipts' binding term. For one session.
* `credited_bound` (**conditional**, the same premises): but for `2^-40` plus the binding term, the bytes published are
  at most 8,224 for each correct receipt.
* `sketch` (**conditional**, drafted in the deployed tree): a correct receipt's unit was in memory or on a chip during
  its pass, but for `Q/2^96 + (Q + P)(ε + N/2^512) + (Q + P)²/2^257`.

* `present_bound` (**conditional**, the two above on one probability space): but for `error`, that is `2^-40`, a bound on
  the binding term and the sketch term, the bytes published are at most 8,224 for each unit a pass of the run read
  (`Trace.reads`: planned, its receipt correct, and in node memory or on a chip during the pass). It adds no independence
  assumption: the closing coins are among the sketch model's prover's coins, and `SketchHashRandom` is taken there.
  Present is not yet read from memory: nothing is charged for what stayed on a chip, was rebuilt, or came over a link. Its
  premises on the run hold together with an accepted outcome if the check accepts one honest case (`premises_hold`).

## Every remaining assumption

| Premise | Status | Where | Used by |
|---|---|---|---|
| SHA-512 collisions under `C*`'s root | not assumed: a break is an explicit witness in the log | `StoreBreak` | `sampling`, `credited_bound` |
| `Stored`: every block of the store has a path to the registered root | hypothesis; PoUS's setup's to give, not derived here | `Relation.lean` | same |
| `LiveRun`: accepted runs with the same coins up to window `t`'s closing coins have the same window `t` | **model assumption** (the prover sends its roots first) | `Sound.lean` | same |
| `CoinsReleased`: the logged closing coins are the challenger's, uniform | **model assumption** (the trusted device, its signature and its coin stream) | same | same |
| `Live`, `RefusedRaw` of the sampling model | **proved** (`run_live`, `refused`): the model is `run`, defined from the strategy; `Counted` isn't needed | `Proofs/Poub/RemoteHeld/RawSample.lean` | `sampling` |
| `BindingBelow`: the binding term is at most `bind` | **hypothesis** of `present_bound`, not discharged: `ReceiptsBindingOfCR` bounds it at the keyed sampler, by collision resistance and `split_t`, which nothing bounds | `Definitions/Poub/Guarantees/RemoteBinding.lean` | `present_bound` |
| at most `K` passes a window; the store has `N` units | hypotheses naming the model's sizes | `Compose.lean` | `present_bound` |
| a uniform store (the ideal model of PoUS's encoding) | **model assumption**, in the space | `Outcome` | `sketch`, `present_bound` |
| `SketchRank 16 257 12 ε` | **conditional**: evaluated outside Lean at `ε = 2^-95.2491` | `Definitions/Poub/Assumptions/RateAuditDeployed.lean` | `sketch`, `present_bound` |
| `SketchHashRandom` | **model assumption** (random oracle) | same area | same |
| `KeyBudget`, `Receipted`, `Present`, the seed and query counts | **model assumptions** about the device | `Definitions/Poub/Assumptions/RemoteSketch.lean` | same |
| `AcceptedCase`: the check accepts one honest case | evaluated by a `#guard`; **not provable** while the check's JSON parser is `partial` | `Witness.lean` | `premises_hold` |
| `HonestAccepted` | **open**, and not provable for the same reason | `Complete.lean` | nothing |
| `RawBindingBound`: the binding term at the raw draw | **open**, stated | `Compose.lean` | nothing |
| `ReadsCharged`: the units read less chips, rebuilds, disks and links are moved from memory | **open**, stated | `Compose.lean` | nothing |
| `Fresh`, `Many`, `Produced`, `Located`, `Hard` | **open** of the deployed run | `Adapter.lean` | `requires` (the first three) |

## Imported from the deployed tree

`P2Protocol.check` and what it runs; `Proofs/Properties/Poub/Remote/{Run,Window}.lean` (a session's bookkeeping);
`pooledSampleRaw`; `SketchBoundP2`; `pooledCoversRun`; `Proofs/Flock/Bridge/Spec/{Tree,Row,Hm96}.lean` (the code's trees
and leaves as the hash area's); `subset_spec` (a draw's units are of its population). Nothing is copied. The
umbrella's import closure is 696 of the repository's modules, 242 of them the check's own; `lineHeldAtSubprotocol` and `Frozen` are not in it.

## For Core: what looks wrong (recorded, not fixed)

* **No accept can be proved.** The check reads its lines by `Lean.Json.parse`, whose recursive functions are `partial`, so
  opaque: soundness takes what they return as given, but no theorem can show that any log is accepted. A total parser
  would open completeness.
* **`certify` leaves the sketch term out of the error it publishes** (checked: `published`, `published_lt_sketch`). It
  publishes `2^-40 + S/2^64`; at the code's own `Q = 2^80` the sketch term alone is over `2^23` times that (about
  `2^-14.6` at the evaluated rank tail).
* **It publishes no binding term either**, and the one bound on it has `split_t` free, so it can be vacuous.
* **A partial plan is accepted** (checked: `Complete.lean`'s `#guard`, one of two units): coverage is not part of an
  accept, and the plan's length is only in the profile (`plan_units`).
* **`account` declares `q_bytes` verified reads, before every charge** (checked: `credit_uncharged`). What is proved
  bounds correct receipts (`credited_bound`), with nothing taken off for chips, rebuilds, the host or the links.
* **P2's coins come from one secret's SHA-512 stream**; `CoinsReleased` takes them uniform, and the stream's
  advantage is priced nowhere.
* **The answers' width caps Core's credit** (checked: `answers_cap`, `credit_gap`): with the 64-byte sketches as the
  target, `Requires` gives under 1/128 of what `certify` credits. Full credit needs the units' bytes located in the block.
* **`Frozen.lean` proves `Replay.lean`'s fact for v0, but its imports bring in Flock's proofs** (through `Coins`). Its first
  390 lines or so, split into a light module, would let P2 and v0 share the invariant.
* The error is one session's, not pooled over a monitoring period, and the session is served by Python.
-/
