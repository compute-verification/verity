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

`experimental/security/Properties/PoUB.lean` (one module, 186 lines, statements only; registered in
`experimental/check.sh`, which also moves `Attestation` and `memory/PoUB` into its shared set so `--security` builds
them). It reuses `Exchange.poub` and the hardware model's pebbling; it adds no execution model.

| declaration | what it is |
| --- | --- |
| `Construction P M` | the honest prover's receipt and opening, the attester's seed, challenge and check, with their widths |
| `Construction.protocol` | `Exchange.build (Exchange.poub …)` over `roles P Unit M Unit` |
| `Construction.honest`, `view`, `verdict` | the protocol's own prover on a store; any prover against the honest attester and verifier, run by `Exchange.interact`; the verifier's record and verdict |
| `Pass`, `Pass.Valid` | the bundled parameters `N, b, h, s, k, S, G, q, λ` |
| `Pass.short`, `errorNum`, `errorDen`, `within` | the prohibited event (fewer bits than `k·b`, after the slack `S + G·b + λ`) and the deployed error `((k−1)/N)^s + s/2^h + C(q,k)/2^λ` as a count over the experiment |
| `Hardware`, `Hardware.delivered` | a placed circuit and its pebbling; bits delivered into the chips from outside them in the pass |
| `Experiment`, `Device` | worlds (store, tag oracle) fixed before the attester's coins; a device's endpoint per world and its hardware per run |
| `Sound` | `Security.Sound`: for every device in 𝓗 that realizes its endpoint, accepted-and-short runs are within the error |
| `Complete` | `Security.Useful`, perfect: the honest prover has hardware in 𝓗 accepted and credited on every run |
| `Private` | `Security.Private`: the verifier's record is simulated from the verdict |

Checks: `bash check.sh --definitions`, `--security`, `--review`, `--accounting` and `--proofs` pass; `--review` takes
36 s.

## 3. Open questions

1. **The tie between Exchange and the hardware.** `Sound` and `Complete` take `realizes : Prover → Hardware → Prop` and
   `pass` (the window) as parameters. PoUB's meaning is that the receipt left the chips by the deadline, and Exchange
   has no clock; the deployed lemma avoids this by a second model (`Bandwidth.Chip`, a free monad over oracle, memory,
   side and regeneration steps). Lowering `AuditRO` needs either `realizes` defined from the placement (the receipt's
   output gates on the chips at ticks before the deadline) or the chip program accepted as 𝓗's refinement. This is
   the first decision for Core.
2. **The random oracle.** The deployed lemma quantifies over oracles; Exchange's check is a fixed function. The draft
   puts the oracle in the world, read by the device's endpoint as a whole function, and leaves the query bound `q` to
   𝓗 (tag computations are gates). Whether 𝓗 can count oracle queries, or the oracle must enter Exchange as a party,
   is open.
3. **Side sources drop out of the statement.** `delivered` counts every arrival into the chips, so the side capacity
   `c` leaves the slack (the deployed `S + c + G·b + λ` becomes `S + G·b + λ`) and returns where the arrivals are
   attributed to the memory link, beside the network attester's ingress count. The compression proof gives this form
   directly (side bits are part of what describes the blocks); the attribution is a separate statement.
4. **Regenerations.** `G` stays a parameter of the slack. In the pebbling model a regenerated block is computed on the
   chips, so `G` should follow from 𝓗's operation bound over the window rather than be counted.
5. **Knowledge soundness does not apply.** Bandwidth is a property of the hardware's run, not a witness relation; an
   extractor for the store would show possession, not reading in the window. The compression argument is extraction in
   spirit, and fits the experimental `PoUB.Requires` instead: on accepted runs the arrivals, with the chip state,
   regenerated blocks and the λ naming bits, determine the k sampled-correct blocks. Stating soundness as `Requires`
   plus `Requires.traffic` is the alternative to `Pass.short`.
6. **Privacy is trivial here and false in the deployed code.** In `Exchange.poub` the verifier sees one report bit, so
   `Private` holds with the identity simulator. The deployed line reads openings in the clear (README, "Not yet"). The
   statement is the target; the deployed proof has nothing to lower.
7. **The line is a composition, not PoUB's theorem.** `LineHeld` composes the per-pass bound, the sketch bound, the
   pooled sample, commitments (hiding, binding, PRF) and the network attesters' ingress count over a session of passes
   with Fiat–Shamir pass seeds. It belongs a layer up, as a construction over PoUB and the network attester.
8. **The three-party run.** `Properties.run` (`Argument`) runs prover and verifier only. PoUB's checking side is the
   attester plus the verifier; `Construction.view` writes that run out. If PoUS takes the same shape, `Properties.run`
   should take the checking parties as a list.

## What looks generic and should be hoisted

- `Flock.Draw.subset`'s spec (`subset_size`, `subset_nodup`, `onWith_take`, `subset_spec`): k distinct indices below n.
  A draw fact, used by PoUB; it moves to the generic sampling layer and takes 1,600 files out of `lineHeld`'s closure.
- The compression bound (describing k uniform blocks of b bits needs `k·b` bits minus the names) in
  `Proofs/Poub/Bandwidth/Chip.lean` and `AuditRO.lean`: it never mentions PoUB's protocol. PoUS's wipe bound is the
  same kind of argument; check both against `Accounting.byte_states` in the experimental proofs before choosing one.
- `Hardware` (a placed circuit and its pebbling) belongs in `Models/Hardware.lean` if a second protocol needs it.
- `choose` is local because the experimental tree is Mathlib-free.
