import Proofs.Constructions.Poub.Tree
import Proofs.Constructions.Poub.Relation
import Proofs.Constructions.Poub.Replay
import Proofs.Constructions.Poub.Close
import Proofs.Constructions.Poub.Verifier
import Proofs.Constructions.Poub.Sound
import Proofs.Constructions.Poub.Compose
import Proofs.Constructions.Poub.Complete
import Proofs.Constructions.Poub.Witness
import Proofs.Constructions.Poub.Adapter

/-!
# PoUB, proof of useful bandwidth

## Reader's map

Memory-bandwidth accounting by sketch receipts over sampled units: scheme P2 (`verity/remote-bandwidth/p2/v0`), the one
onsite Verity lists. In each of six windows the prover reads its plan of PoUS's store `C*` at least four times, a pass at
a time, and sends each pass's receipt root; after the roots, fresh coins draw 1,024 of the window's receipts (all, if
fewer), and each drawn receipt opens against its pass's root and `C*`'s. The memory challenger signs the log; the
verifier replays it. The older v0 (`Poub.Session` over its own codec, `LineHeld`) is on no list and is **not covered**.

* `Tree.lean`: `verifyPath_eq` (PoUS's path check is a recursion, `climb`), `store_bind`: two blocks with accepted paths
  at one index under one root are one, or the two checks' strings hold a SHA-512 collision (`pathHashed`).
* `Relation.lean`: what an accept establishes. `Opens` (one receipt), `Audited` (one window), `Relation` (the run), and
  `Stored`, `StoreBreak` (a store under the root, and a break of it in the log's own data: two blocks at one index,
  with the SHA-512 collision of their checks' strings that `store_bind` gives, `StoreBreak.of_ne`).
* `Replay.lean`: the invariant of the log's replay (`Good`, `Good.step`, `replay_good`), from one fact: nothing a sampled
  window's record reads ever changes (`Later`, `Good.record_eq`).
* `Close.lean`: `coin_of_close`: a coin the log releases is the challenger's, or the close is broken (`CloseBreak`: an LMS
  forgery or a SHA-512 collision); `Faithful`, `Decoded`, `OpOfBytes`.
* `Verifier.lean`: `verify`, the deployed check (`P2Protocol.check`); `verify_iff`, `relation_of_accept`,
  `accept_of_relation`.
* `Sound.lean`: (a) `store_receipt`, `leaf_accepts`; (b) `sampling`, `credited_bound`; (c) `sketch`; (d) `error`,
  `published`, `published_lt_sketch`.
* `Compose.lean`: `present_bound`, the sampling and sketch bounds on one space.
* `Complete.lean`: `complete`, an honest run that `verify` accepts, evaluated, and `HonestAccepted`.
* `Witness.lean`: `premises_hold`, `present_bound`'s run premises together, from one accepted case.
* `Adapter.lean`: the only file that reads Core: `requires`, `answers_cap`, `credit_gap`, `sound_of_run`.

Headlines:

* `relation_of_accept` (**unconditional**): `verify p c e = .accept out prof` gives a session `s` with
  `Relation p c e out s`: the registered root is PoUS's, a trusted key signed the case, the log replays to six windows,
  and in each the samples are the verifier's draw from the coins released at its close and every one opens. With
  `accept_of_relation`, `complete` is an equivalence.
* `sampling` (**conditional**): under `Stored`, `LiveRun`, `Decoded`, a `Faithful` challenger and `OpOfBytes`, for every
  strategy, the probability over the challenger's coins that its log is accepted, holds no `StoreBreak` and no
  `CloseBreak`, and has more wrong receipts than the pooled bound at `δ`, is at most `δ` plus the receipts' binding term.
  For one session.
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
* `Core.sound_of_run`: `Relation` for an accepted run of Core's period with this check as an accounting child.

Imported from the deployed tree: `P2Protocol.check` and what it runs; `Proofs/Properties/Poub/Remote/{Run,Window}.lean`
(a session's bookkeeping); `pooledSampleRaw`; `SketchBoundP2`; `pooledCoversRun`; `Proofs/Flock/Bridge/Spec/{Tree,Row,Hm96}.lean` (the code's trees
and leaves as the hash area's); `subset_spec` (a draw's units are of its population).

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| `C*`'s root binds | nothing | proved: a break, two blocks at one index under it, is an explicit SHA-512 collision of the strings the two path checks hash (`StoreBreak`, `store_bind`); leaves and nodes are separated by their first byte and every child is 64 bytes |
| `Live`, `RefusedRaw` of the sampling model | `sampling` | proved (`run_live`, `refused`): the model is `run`, defined from the strategy; `Counted` isn't needed |
| `Stored`: every block of the store has a path to the registered root | `sampling`, `credited_bound`, `present_bound` | conditional: PoUS's setup's to give, not derived here |
| `LiveRun`: accepted runs with the same coins up to window `t`'s closing coins have the same window `t` | same | conditional, model: the prover sends its roots first |
| no LMS forgery of the challenger's close, no SHA-512 collision of its chain | nothing | proved: a break is an explicit witness the event excludes (`CloseBreak`: a signature verifying by `MemoryAttester.lmsVerify Lms.deployed`, LMS-SHA512 n64 w1 h20, under a trusted key on a message the challenger signed under no close; or a collision of the two closes' strings) |
| `CoinsReleased`: off a `CloseBreak`, the logged closing coins are the challenger's | `refused` | proved (`coinsReleased`) from the three below |
| `Faithful`: each close the challenger signs is over decoded lines whose closing coins are its uniform coins | `sampling`, `credited_bound`, `present_bound` | conditional, model: an honest challenger meets it with its own log; the coins' uniformity is the trusted device's coin stream |
| `Decoded`: every line of the evidence is one `lineOf` decodes | same | conditional: `decodeEvidence` makes every line so; not derived here |
| `OpOfBytes`: two decoded lines with one byte string are one request | same | open: the close signs bytes, the replay reads requests; it holds if `canon` is injective where `opOf` succeeds |
| `BindingBelow`: the binding term is at most `bind` | `present_bound` | conditional: `ReceiptsBindingOfCR` bounds it at the keyed sampler, by collision resistance and `split_t`, which nothing bounds |
| at most `K` passes a window; the store has `N` units | `present_bound` | conditional: the model's sizes, named |
| a uniform store (the ideal model of PoUS's encoding) | `sketch`, `present_bound` | conditional, model: in the space (`Outcome`) |
| `SketchRank 16 257 12 ε` | `sketch`, `present_bound` | conditional: evaluated outside Lean at `ε = 2^-95.2491` |
| `SketchHashRandom` | same | conditional, model (random oracle) |
| `KeyBudget`, `Receipted`, `Present`, the seed and query counts | same | conditional, model: the device |
| `AcceptedCase`: the check accepts one honest case | `premises_hold` | open: evaluated by a `#guard`, and **not provable** while the check's JSON parser is `partial` |
| `HonestAccepted` | nothing | open, and not provable for the same reason |
| `RawBindingBound`: the binding term at the raw draw | nothing | open: a fork bound over the receipt trees, not a single-run collision finder (its docstring) |
| `ReadsCharged`: the units read less chips, rebuilds, disks and links are moved from memory | nothing | open |
| `Fresh`, `Many`, `Produced`, `Located`, `Hard` | `requires` (the first three) | open of the deployed run |

## For Core

What looks wrong (recorded, not fixed):

* **No accept can be proved.** The check reads its lines by `Lean.Json.parse`, whose recursive functions are `partial`, so
  opaque: soundness takes what they return as given, but no theorem can show that any log is accepted. The check reaches it
  at one place, `P2Session.jsonOf`; `Flock.JsonParse.parse`, total and already in the tree, there would open completeness.
* **`certify` leaves the sketch term out of the error it publishes** (checked: `published`, `published_lt_sketch`). It
  publishes `2^-40 + S/2^64`; at the code's own `Q = 2^80` the sketch term alone is over `2^23` times that (about
  `2^-14.6` at the evaluated rank tail).
* **It publishes no binding term either**, and the one bound on it has `split_t` free, so it can be vacuous.
* **A partial plan is accepted** (checked: `Complete.lean`'s `#guard`, one of two units): coverage is not part of an
  accept, and the plan's length is only in the profile (`plan_units`).
* **`account` declares `q_bytes` verified reads, before every charge** (checked: `credit_uncharged`). What is proved
  bounds correct receipts (`credited_bound`), with nothing taken off for chips, rebuilds, the host or the links.
* **The close signs bytes the replay doesn't read** (`OpOfBytes`): the check is given each line's bytes and its request
  (`Line`) and ties them nowhere; only `decodeEvidence` makes them agree. Parsing the requests from the signed bytes inside
  the check would remove the premise.
* **P2's coins come from one secret's SHA-512 stream**; `Faithful` takes them uniform, and the stream's
  advantage is priced nowhere.
* **The answers' width caps Core's credit** (checked: `answers_cap`, `credit_gap`): with the 64-byte sketches as the
  target, `Requires` gives under 1/128 of what `certify` credits. Full credit needs the units' bytes located in the block.
* **`Frozen.lean` proves `Replay.lean`'s fact for v0, but its imports bring in Flock's proofs** (through `Coins`). Its first
  390 lines or so, split into a light module, would let P2 and v0 share the invariant.
* The error is one session's, not pooled over a monitoring period, and the session is served by Python.
-/
