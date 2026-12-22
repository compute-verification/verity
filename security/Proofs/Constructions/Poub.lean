import Proofs.Constructions.Poub.Relation
import Proofs.Constructions.Poub.Replay
import Proofs.Constructions.Poub.Verifier
import Proofs.Constructions.Poub.Sound
import Proofs.Constructions.Poub.Complete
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
* `Complete.lean`: `complete`, an honest run evaluated, and `HonestAccepted`.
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

The last two are over different probability spaces and nothing here composes them: `error` is their sum, not a theorem
that some event has that probability. So no theorem here says that the bytes published were read.

## Every remaining assumption

| Premise | Status | Where | Used by |
|---|---|---|---|
| SHA-512 collisions under `C*`'s root | not assumed: a break is an explicit witness in the log | `StoreBreak` | `sampling`, `credited_bound` |
| `Stored`: every block of the store has a path to the registered root | hypothesis; PoUS's setup's to give, not derived here | `Relation.lean` | same |
| `LiveRun`: accepted runs with the same coins up to window `t`'s closing coins have the same window `t` | **model assumption** (the prover sends its roots first) | `Sound.lean` | same |
| `CoinsReleased`: the logged closing coins are the challenger's, uniform | **model assumption** (the trusted device, its signature and its coin stream) | same | same |
| `Live`, `RefusedRaw` of the sampling model | **proved** (`run_live`, `refused`): the model is `run`, defined from the strategy; `Counted` isn't needed | `Proofs/Poub/RemoteHeld/RawSample.lean` | `sampling` |
| the binding term is small | **conditional**, not used: `ReceiptsBindingOfCR` bounds it at the keyed sampler, by collision resistance and `split_t`, which nothing bounds | `Definitions/Poub/Guarantees/RemoteBinding.lean` | reading `sampling` |
| `SketchRank 16 257 12 ε` | **conditional**: evaluated outside Lean at `ε = 2^-95.2491` | `Definitions/Poub/Assumptions/RateAuditDeployed.lean` | `sketch` |
| `SketchHashRandom` | **model assumption** (random oracle) | same area | `sketch` |
| `KeyBudget`, `Receipted`, `Present`, the seed and query counts | **model assumptions** about the device | `Definitions/Poub/Assumptions/RemoteSketch.lean` | `sketch` |
| `HonestAccepted` | **open** | `Complete.lean` | nothing |
| `Fresh`, `Many`, `Produced`, `Located`, `Hard` | **open** of the deployed run | `Adapter.lean` | `requires` (the first three) |

## Imported from the deployed tree

`P2Protocol.check` and what it runs; `Proofs/Properties/Poub/Remote/{Run,Window}.lean` (a session's bookkeeping);
`pooledSampleRaw`; `SketchBoundP2`; `pooledCoversRun`; `Proofs/Flock/Bridge/Spec/{Tree,Row,Hm96}.lean` (the code's trees
and leaves as the hash area's); `subset_spec` (a draw's units are of its population). Nothing is copied. The
umbrella's import closure is 692 of the repository's modules, 242 of them the check's own; `lineHeldAtSubprotocol` and `Frozen` are not in it.

## For Core: what looks wrong (recorded, not fixed)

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
* The error is one session's, not pooled over a monitoring period, and the session is served by Python.
-/
