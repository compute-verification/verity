# PoUB: top layer

## What PoUB measures

PoUB (proof of useful bandwidth) establishes, pass by pass, how many bits of a registered store the hardware **read from
device memory into its chips**: the memory → chip link, not the network. It sits under memory accounting because the
store is memory-resident (P2's store is PoUS's `C*`) and because the memory line turns bits read, under a device model,
into memory held over time (`HeldAt`, `Credits`). One pass: a seed; a receipt (tags of every block) before the deadline;
sampled openings, checked. Two declarations exist (`scheme.py`): `bandwidth` (P2, listed by onsite) and `poub` (the
remote session, whose guarantee is the deployed `LineHeld`).

## 1. Dependency map

Closures count repository modules only (Mathlib and ArkLib left out), from `python3 security/extraction/closure.py
MODULE`. "No textual use" means no declaration of the imported file is named in the importer outside comments. This is
a textual check, not yet confirmed by a build.

| deployed guarantee | statement | statement closure | proof | proof closure | open premises (`trust_gap`) |
| --- | --- | --- | --- | --- | --- |
| `ResourceAccounting.Guarantees.Remote.AuditRO`: the per-pass lemma in the random-oracle model | `Definitions/Poub/Guarantees/RemotePass.lean:48` | 4 files, 447 lines | `Proofs/Poub/Bandwidth/AuditRO.lean:240` | 27 files, 4,427 lines | none |
| `ResourceAccounting.Guarantees.Remote.SketchBoundDeployed`: the deployed receipts' sketch bound | `Definitions/Poub/Guarantees/RemoteSketch.lean:81` | 42 files, 6,264 lines | `Proofs/Poub/RemoteHeld/Sketch.lean:445` | 95 files, 19,549 lines | `SketchHashRandom`, `SketchRank`, `KeyBudget`, `Present`, `Receipted` |
| `Properties.Poub.Line.LineHeld`: the memory line of record, over the Lean verifier's record | `Properties/Poub/Remote/Line.lean:211` | 134 files, 34,514 lines (18,564 of them Flock's verifier, through `Poub.Receipts → Flock.FV3` and `Poub.Window → Spot.Draw`) | `Proofs/Poub/RemoteHeld/Line.lean:575` | 1,844 files, 549,989 lines (1,398 files, 432,680 lines of `Proofs/Flock`) | `Covered`, `Covers`, `IngressCounted`, `Paced`, `SketchBoundAt`, `Counted`, `Live`, `Refused` |

`SketchBoundP2` (`RemoteSketchP2.lean:52`) is P2's sketch bound, drafted, not deployed.

What the closures carry that their proofs don't use:

- `AuditRO`: its proof imports `Definitions.Poub.Guarantees.Bandwidth` (the causal, interactive and relay games, and
  through them `Core.Site`, `Core.Accel.Isa`, `Core.Compiler`) and names nothing of it. Without it the proof closure is
  8 files, 1,241 lines: `Core.Game`, `Pous.Game.Prob`, `Poub.Bandwidth.Game`, `RemotePass`, `Proofs.Core.Game.Basic`,
  `Proofs.Pous.Prob`, `Bandwidth.Chip`, `AuditRO`.
- `lineHeld`: every Flock proof file arrives through one 107-line file of PoUB's, `Proofs/Properties/Poub/Remote/
  Sample.lean`, which imports `Proofs.Flock.SpotFlock.SampleBelow` (named only in a docstring: 908 files no other path
  reaches) and `Proofs.Flock.Claims.Sampling.Select.SecondUnits`, for three lemmas about `Flock.Draw.subset`
  (`subset_size`, `subset_nodup`, `onWith_take`). Dropping the first leaves 945 files, 243,210 lines; hoisting the three
  lemmas (with `Discharge.Exec.subset_spec`) leaves 242 files, 59,376 lines and no Flock proof.
- `SketchBoundDeployed`: smaller unused edges (`Assumptions.ResourceAccounting` from two assumption files, 25 to 28
  files each; `Assumptions.RateAudit` from `Guarantees.RateAuditDeployed`, 18 files).

## 2. The draft top layer

`experimental/security/Properties/PoUB.lean` (134 lines, statements only, plus `protocol_valid` by `rfl`), over Core's
`Rounds.poub` and the shared pieces (`deviate`, `trial`, `view`, `Accepted`, `Implements`, `Rounds.Model`, `atMost`,
`uniform`), shaped like `Properties/PoUW.lean`. Registered in `experimental/check.sh` (`properties`, and
`Attestation`, `memory/PoUB` in `shared`).

| declaration | what it is |
| --- | --- |
| `World`, `Trial` | the store and tag oracle, fixed before any coin; a trial adds the honest tape and the attester's coins |
| `Usage`, `Model` | a `Rounds.Model` whose report is a placed circuit and its pebbling, the pass's window, regenerations and tag computations |
| `Audit` | Core's `poub` with its functions at each oracle, the store's `N`, `b`, `s`, `h`, the shared `Experiment`, the attester's `Measurement` and `window`, which reads the pass's window off the measured clock |
| `MeasuresWindow` | the trusted-device premise: the attester's clock is measured, and every reading is the window the model reports for that run; `Sound` takes it |
| `protocol`, `protocol_valid` | the pass's rounds; Core accepts them at every oracle |
| `accepted` (`Model.Accepted`), `delivered`, `Bounded` | ⟨P,V⟩ = 1 for a program; bits delivered into the chips in the pass, from the pebbling; at most `S` bits held at the start, `G` regenerations, `q` tag computations |
| `short`, `passError` | the prohibited event `d + S + G·b + λ < k·b`; the deployed `((k−1)/N)^s + s/2^h + C(q,k)/2^λ`, with `C(q,k)` passed in as `ways` |
| `Sound` | `Security.Sound` under the budget, at `atMost trials (ε k q λ)` |
| `Complete` | a fixed honest program: within budget, `Model.Implements`, accepted with `N·b ≤ delivered` on every trial (`atMost … 0`) |
| `Private` | `Security.Private` against the verifier: the oracle and its view, simulated from the verdict; none against the attester |

What the review changed: the three-party run, `Pass`, `Pass.Valid`, `choose`, `Hardware`, `Experiment`, `Device`,
`realizes` and the existential hardware are gone. The pebbling is the model's report, so `Sound` has no free predicate
to make it vacuous, and `uniform` rules out an empty experiment.

Checks: `bash check.sh --definitions`, `--security`, `--review` and `--accounting` pass.

## 3. Open questions

1. **Measurements and usage are tied through the shared `Measurement`.** The attester's clock is the measured
   request, answered from the model's usage of the run being measured; `MeasuresWindow` says the reading is that
   usage's window. What remains is the trusted-device premise itself.
2. **The random oracle.** The oracle is in the world and the strategy sees it whole; the query bound `q` is the model's
   report (`calls`). Whether the hardware model can count tag computations itself is the lower layer's question.
3. **Linking the numbers.** `blocks`, `blockBits`, `samples`, `tagBits` are the audit's registration. That `position`
   draws `s` uniform blocks of `N` and that `check` compares `h`-bit tags are obligations of the layer below.
   `passError` takes `C(q,k)` as `ways` because the experimental tree is Mathlib-free.
4. **Side sources drop out of the statement.** `delivered` counts every arrival into the chips, so the side capacity
   `c` leaves the slack (the deployed `S + c + G·b + λ` becomes `S + G·b + λ`) and returns where arrivals are
   attributed to the memory link, beside the network attester's ingress count.
5. **Regenerations.** `G` is a count the model reports; in the pebbling a regenerated block is computed on the chips, so
   it could follow from the operation bound over the window instead.
6. **Knowledge soundness does not apply.** Bandwidth is a property of the hardware's run, not a witness relation. The
   compression argument fits the experimental `PoUB.Requires`: on accepted runs the arrivals, with the chip state,
   regenerations and naming bits, determine the k sampled-correct blocks. That is an alternative to `short`.
7. **Privacy holds by Core's schedule and fails in the deployed code.** In `Rounds.poub` the verifier receives only the
   report, so `Private` is structural. The deployed verifier party receives the openings in the clear (README, "Not
   yet"); the attester sees them in any design. The statement is the deployment's target.
8. **The line is a composition, not PoUB's theorem.** `LineHeld` composes the per-pass bound, the sketch bound, the
   pooled sample, commitments (hiding, binding, PRF) and the network attesters' ingress count over a session of passes
   with Fiat–Shamir pass seeds. It belongs a layer up.

## What looks generic and should be hoisted

- `Flock.Draw.subset`'s spec (`subset_size`, `subset_nodup`, `onWith_take`, `subset_spec`): k distinct indices below n.
  A draw fact, used by PoUB; it moves to the generic sampling layer and takes 1,600 files out of `lineHeld`'s closure.
- The compression bound (describing k uniform blocks of b bits needs `k·b` bits minus the names) in
  `Proofs/Poub/Bandwidth/Chip.lean` and `AuditRO.lean`: it never mentions PoUB's protocol. PoUS's wipe bound is the
  same kind of argument; check both against `Accounting.byte_states` in the experimental proofs before choosing one.
- `Usage`'s first three fields (a placed circuit and its pebbling) belong in `Models/Hardware.lean` once PoUS's model
  reports the same.

## 4. One useful theorem: an accepted pass on fixed hardware

`experimental/security/Proofs/Accounting/Pass.lean` (appended to `core` in `experimental/check.sh`).

- `Verity.PoUB.accepted_pass` (proved): on any trial of Core's `poub` with the prover deviating (`Supply` by
  occurrence), acceptance exposes the seed (the attester's request 0), the receipt `A 1 [s] (seedOnly s)` (the strategy
  holds only the seed, so the receipt is fixed before the position), the position (request 1), the opening and the
  measurement `z` (request 2) with `pass z [s, r, q, o] = true`. For a prover distinct from attester and verifier.
- `Verity.PoUB.measured_window` (proved): on a run whose program used `u`, a measured clock's answer is the device's
  reading of `u`, so `window z = pass u` when the device reads the window it watches.
- `Verity.PoUB.receipt_requires` (proved, conditional on its hypotheses): with hardware fixed first (placed circuit,
  legal pebbling, chips, window) and the store varying under one seed, if every store's pass is accepted at every
  position, then `Requires (starting cache, side bits) (arrivals into the chips) table (m − (held + c))`. With
  `Requires.traffic`, the chips received at least `m − (held + c)` bits in the window.

What each piece of the brief is in the theorem:

| piece | where |
| --- | --- |
| challenge release | round 0's seed; the receipt is `A 1 [s]`, so it is fixed before round 2's position |
| receipt deadline | the window `ticks`, from the seed's release to the receipt's arrival, the one the attester measured (`measured`) |
| starting cache | `q.resident chips ticks.lower`: what the chips hold when the window opens; subtracted as `held` |
| side information | `side : W → Bits c`, every input supplied inside the window (`fresh`); subtracted as `c` |
| permitted recomputation | free: inside the window the chips may compute anything; only information crossing in is charged |

Bandwidth versus regeneration: the charge is information, not reads. A store regenerated on the chips from a short
seed held at the start has few tables given the cache, so the charge drops to `m − held`; the theorem never claims
the bits were read when regeneration was possible.

Examples (both proved, in the same file): a positive one (one bit of store, nothing cached: the arriving bit is
charged, `Requires … 1`), and one that defeats an overstatement (the same bit arrives but the chips already hold it:
`Requires … 0` holds and `Requires … 1` fails, so arrivals of the store are not charged when cached).

| hypothesis | status |
| --- | --- |
| `accepted` (every store, every position) | conditional: the honest pass is accepted by Core's `bandwidth` instance (`evidence/Examples/Rounds/Period.lean`, `#guard`), not proved for a family |
| `emitted`: the receipt is read off the chips' block in the window | conditional; open: derive it from a `Rounds.Model` program's report |
| `measured`: the attester's measured window is the hardware's | conditional, sharpened: with the shared `Measurement` it follows from `measured_window` and the device premise (`MeasuresWindow`, trusted-device), once the fixed hardware's window is the model's usage window. No field is missing from `Measurement` |
| `binds`: a receipt passing at every position is the table | conditional; proved for the example construction as `Store.receipts_fixed` (two positions), not yet carried through `Rounds` |
| `many`: the table has `2^m` values | conditional; proved for the example table as `Store.table_cost` (`m = 16`) |
| `legal`, `fresh` | conditional: hardware premises |
| `seeded`: one seed across the family | conditional: the information is counted at a fixed seed |

Smallest blocker: `binds` through `Rounds` for the example (`checkPass` unpacked from messages), then `emitted` from a
model's report. Next lemma: `Store.receipts_fixed` restated over `bandwidth`'s `pass` function.
