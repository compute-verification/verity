import Proofs.Flock.Masked.Honest
import Proofs.Flock.Masked.RepetitionAtTable

/-!
# VEIL applied to Flock: the reader's map

`Proofs/Veil` is VEIL alone: a pads code, the inner argument, soundness of one masked repetition and its hiding,
with no Flock in it. The modules below are where it meets Flock. `Proofs/Flock/Masked/Statement.lean` and
`Proofs/Flock/Masked.lean` are the deployed tree's and are not part of this map.

## The object

* `Masked/Repetition.lean`: Flock's masked repetition is a VEIL masked phase as it stands, and VEIL over it is
  Flock's deployed `--zk` repetition by definition (`veil_eq_repZK`). One masked repetition is sound within the
  clear repetition's error plus the inner proof's (`rep_sound`).
* `Masked/Properties.lean`: `zkRep` and `zkFlock`, the table of two such repetitions, and `maskedTable`, that
  table as run with every oracle a hash commitment. The three properties are stated for this one game.

## Knowledge soundness: proved

* `Masked/JointExtraction.lean`: the compiled masked table is the one-table compiled session, game for game.
* `Masked/KnowledgeSound.lean`: `rerun_sound` and `knowledge_sound` for the named extractor (`answer`), within
  `knowledgeError = ε_c⁻(σ) + runs·adv₀(σ) + 2^{logLen₀}/(e·runs)`. It rests on the arithmetic's code facts alone.

## Special honest-verifier zero knowledge: conditional

* `Masked/IdealLeaves.lean`: one repetition's view is simulated exactly where every unopened leaf is ideal
  (`rep_shvzk`), and the masked values' law is the simulator's fresh draws (`masked_hides`).
* `Masked/HashedLeaves.lean`: with the real hm96 leaves, at every coin vector, what the honest prover sends and
  what the simulator outputs are within `2·|Pre|·δ₁` in total variation (`proverSends_statClose`).
* `Masked/Properties.lean`: `transcript_statClose` and `shvzk` for the game, from a `ViewModel` that is `Valid` and
  `Realizes` the game's honest transcript. `family_statClose` is the form a composition over several statements
  would take; nothing uses it yet.
* `Masked/Honest.lean`: the game's honest prover through the deployed simulation, completeness, and the three
  properties together: `zkFlock_properties`, **conditional on its `Premises`**, none of which is discharged for a
  concrete table.

## What VEIL's own hiding result gives at Flock's table

* `Masked/RepetitionHiding.lean`: what reading a repetition as a `Veil.MaskedRun` takes (`RepAsMaskedRun`), and
  the repetition's simulation from `Veil.veil_real_eq` under it.
* `Masked/RepetitionAtTable.lean`: that reading for every table whose replay of the inner proof's constraint is a
  batch over a pads code (`BatchedReplay`, `reading`, `rep_simulated`), and the executable's table as one
  (`coinedReplay`, `coinedReading`, `coined_rep_simulated`). **One hypothesis is left**, `RowsVanish`: each replayed
  row vanishes on the honest pads. The deployed tree proves it inside a batch statement and exports only the batch.

No masked executable runs at Core's rounds: these are properties of the game, not yet of a verifier that runs.
General zero knowledge is not stated.
-/
