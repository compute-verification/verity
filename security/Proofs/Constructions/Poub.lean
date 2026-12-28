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
import Proofs.Constructions.Poub.Strategy
import Proofs.Constructions.Poub.Example
import Proofs.Constructions.Poub.Play

/-!
# PoUB, proof of useful bandwidth

## Reader's map

Memory-bandwidth accounting by sketch receipts over sampled units: scheme P2 (`verity/remote-bandwidth/p2/v0`), the one
onsite Verity lists. In each of six windows the prover reads its plan of PoUS's store `C*` at least four times, a pass at
a time, and sends each pass's receipt root; after the roots, fresh coins draw 1,024 of the window's receipts (all, if
fewer), and each drawn receipt opens against its pass's root and `C*`'s. The memory challenger signs the log; the
verifier replays it. The older v0 (`Poub.Protocol.check`, over its own codec), which no list runs and P2 superseded, has
no package here: one line of the table in `Constructions.lean`.

**No bound here is shown small for the deployed run.** The premises of `present_bound` are consistent: `premises_hold` meets
them all at once, with an accept, under `Presentable`. There the rank tail is `2^-95` (proved, `sketchRank_p2`) and the binding
term 0, so `error` is under `2^-14` at P2's `Q = 2^80` (`error_at_witness`), but by idealization: the keys are the outcome's own
coins, not SHA-512's, and the prover is accepted on one value of the coins. For the deployed run:

* `SketchRank` is proved, at `2^-95`: that premise is discharged for any run (`sketchRank_p2`);
* `SketchHashRandom` is no theorem and can't be one: SHA-512 is a fixed function, for which it is false at a small error;
* `BindingBelow` has no small bound: the deployed theorem leaves `split_t` free.

* `Tree.lean`: `store_bind`, over the shared `Merkle.lean`: two blocks with accepted paths at one index under one root
  are one, or the two checks' strings hold a SHA-512 collision (`pathHashed`).
* `Relation.lean`: what an accept establishes. `Opens` (one receipt), `Audited` (one window), `Relation` (the run), and
  `Stored`, `StoreBreak` (a store under the root, and a break of it in the log's own data: two blocks at one index,
  with the SHA-512 collision of their checks' strings that `store_bind` gives, `StoreBreak.of_ne`).
* `Replay.lean`: the invariant of the log's replay (`Good`, `Good.step`, `replay_good`), from one fact: nothing a sampled
  window's record reads ever changes (`Later`, `Good.record_eq`).
* `Decode.lean`: `op_of_bytes`: a decoded line's request is a function of its bytes; `same_bytes_two_ops`: not on `Lean.Json`
  values no parser builds; `decoded_of_evidence`: the deployed decoder's lines are all decoded.
* `Close.lean`: `coin_of_close`: a coin the log releases is the challenger's, or the close is broken (`CloseBreak`: an LMS
  forgery or a SHA-512 collision); `Faithful`.
* `Verifier.lean`: `verify`, the deployed check (`P2Protocol.check`); `verify_iff`, `relation_of_accept`,
  `accept_of_relation`.
* `Sound.lean`: (a) `store_receipt`, `leaf_accepts`; (b) `sampling`, `credited_bound`; (c) `sketch`; (d) `error`,
  `published`, `published_lt_sketch`.
* `Compose.lean`: `present_bound`, the sampling and sketch bounds on one space.
* `Complete.lean`: `complete`, an honest run that `verify` accepts, evaluated, and `HonestAccepted`.
* `Rank.lean`: `sketchRank_p2`, the sketch's rank tail at `2^-95`, by a count over `F2`.
* `AcceptSession.lean`, `AcceptLog.lean`, `Witness.lean`: **the satisfiability witness**, which no headline but `premises_hold`
  rests on. `accept_ok`, an accept proved with no SHA-512 evaluated, on `Presentable` alone; `premises_hold`, every premise of
  `present_bound` together with an accept, on the same; `error_at_witness`.
* `Adapter.lean`: the only file here that reads Core. `requires`, `answers_cap`, `credit_gap`, `sound_of_run`.

Headlines:

* `relation_of_accept` (**unconditional**): `verify p c e = .accept out prof` gives a session `s` with
  `Relation p c e out s`: the registered root is PoUS's, a trusted key signed the case, the log replays to six windows,
  and in each the samples are the verifier's draw from the coins released at its close and every one opens. With
  `accept_of_relation`, `complete` is an equivalence.
* `sampling` (**conditional**): under `Stored`, `LiveRun`, `Decoded` and a `Faithful` challenger, for every strategy, the
  probability over the challenger's coins that its log is accepted, holds no `StoreBreak` and no `CloseBreak`, and has more wrong receipts than the pooled bound at `δ`, is at most `δ` plus the receipts' binding term.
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
  premises hold together with an accepted outcome, on `Presentable` (`premises_hold`), as said above.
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
| `Decoded`: every line of the evidence is one `lineOf` decodes from a sorted value | same | conditional on the strategy's own log; proved of every log `decodeEvidence` returns (`decoded_of_evidence`) |
| two decoded lines with one byte string are one request | nothing | proved (`op_of_bytes`); false of arbitrary `Lean.Json` values (`same_bytes_two_ops`) |
| `BindingBelow`: the binding term is at most `bind` | `present_bound` | conditional; 0 at `premises_hold`'s run. The deployed `ReceiptsBindingOfCR` is proved: at most `Σ_t √(\|L_t\|·s_t·(q_t²/2^513 + split_t))` under `Claims.StrictBirthday` for each window's finder, at the keyed sampler, not the draw the check makes (`RawBindingBound`), and nothing bounds `split_t` |
| at most `K` passes a window; the store has `N` units | `present_bound` | conditional: the model's sizes, named |
| a uniform store (the ideal model of PoUS's encoding) | `sketch`, `present_bound` | conditional, model: in the space (`Outcome`) |
| `SketchRank 16 257 12 ε` | `sketch`, `present_bound` | **proved at `ε = 2^-95`** (`sketchRank_p2`); no deployed theorem gives a small one, and `timing.sign_rank_at_most` evaluates `2^-95.2491` in Python |
| `SketchHashRandom` | same | conditional, model (random oracle), assumed in the deployed tree too, whose docstring says it is false of a fixed function at a small error; met by keys that are the outcome's own coins (`honestRun`) |
| `KeyBudget`, `Receipted`, `Present`, the seed and query counts | same | conditional, model: the device |
| `Presentable`: some line reads, by the check's JSON reader, as each root and as each list of openings | `accept_ok`, `premises_hold` | open, and **not provable** while that reader is `Lean.Json.parse`, whose functions are `partial`. What is missing is its round trip on two shapes, `{"root": hex}` and `{"openings": [...]}`: for each such value some text it reads back with the same members. `Flock.JsonParse.parse` has it (`JsonRT.parse_canon`), so this would follow from the two readers' agreement on those texts, which only a difftest checks. The statement can't name that reader instead: `P2Session.jsonOf` is private to the deployed check, and a check with another reader is another check |
| `HonestAccepted` | nothing | open: `accept_ok` is it at one store, one plan and one draw, on `Presentable` |
| `RawBindingBound`: the binding term at the raw draw | nothing | open: a fork bound over the receipt trees, not a single-run collision finder (its docstring) |
| `ReadsCharged`: the units read less chips, rebuilds, disks and links are moved from memory | nothing | open |
| `Fresh`, `Many`, `Produced`, `Located`, `Hard` | `requires` (the first three) | open of the deployed run |

## For Core

What looks wrong (recorded, not fixed):

* **No accept can be proved outright.** The check reads its lines by `Lean.Json.parse`, whose recursive functions are
  `partial`, so opaque. It reaches it at one place, `P2Session.jsonOf`, and that is the whole gap: `accept_ok` proves an
  accept from what that reader returns. `Flock.JsonParse.parse`, total and already in the tree, there would close it.
* **`certify` leaves the sketch term out of the error it publishes** (checked: `published`, `published_lt_sketch`). It
  publishes `2^-40 + S/2^64`; at the code's own `Q = 2^80` the sketch term alone is over `2^23` times that (about
  `2^-14.6` at the evaluated rank tail).
* **It publishes no binding term either**, and the one bound on it has `split_t` free, so it can be vacuous.
* **A partial plan is accepted** (checked: `Complete.lean`'s `#guard`, one of two units): coverage is not part of an
  accept, and the plan's length is only in the profile (`plan_units`).
* **`account` declares `q_bytes` verified reads, before every charge** (checked: `credit_uncharged`). What is proved
  bounds correct receipts (`credited_bound`), with nothing taken off for chips, rebuilds, the host or the links.
* **The close signs bytes the replay doesn't read**: the check is given each line's bytes and its request (`Line`) and ties
  them nowhere. `decodeEvidence` does (`op_of_bytes`, `decoded_of_evidence`), but a caller that builds a `Line` or a
  `Lean.Json` of its own can hold one byte string and two requests (`same_bytes_two_ops`).
* **P2's coins come from one secret's SHA-512 stream**; `Faithful` takes them uniform, and the stream's
  advantage is priced nowhere.
* **The answers' width caps Core's credit** (checked: `answers_cap`, `credit_gap`): with the 64-byte sketches as the
  target, `Requires` gives under 1/128 of what `certify` credits. Full credit needs the units' bytes located in the block.
* **`Frozen.lean` proves `Replay.lean`'s fact for v0, but its imports bring in Flock's proofs** (through `Coins`). Its first
  390 lines or so, split into a light module, would let P2 and v0 share the invariant.
* The error is one session's, not pooled over a monitoring period, and the session is served by Python.
-/
