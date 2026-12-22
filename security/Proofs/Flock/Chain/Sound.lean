import Proofs.Flock.Soundness.CompiledSound
import Proofs.Flock.Chain.Table
import Proofs.Flock.Chain.Relation
import Proofs.Core.Game.Argument

/-!
# Ordinary soundness of one plain Flock table

`Game.SoundAt` at one table's game (`PlainTable.game`) and one strategy `σ`, the statement fixed with the
table: the run is the game's coins, its probability is over one play of `σ`, `⟨P,V⟩ = 1` is the output's
`accepted`, and the error is `ε_sound(σ)` (`PlainTable.soundError`).

* `sound`: the prohibited case is a table statement no witness satisfies.
* `sound_circuit`: the prohibited case is a circuit statement with no witness, for a circuit lowered into the
  table's statement (`Lowered`).
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game Spot.Sampling

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

open Classical in
/-- **Ordinary soundness of one plain Flock table.** For every strategy `σ`, over one play of `σ`, the
verifier accepts a table statement that no witness satisfies with probability at most `ε_sound(σ)`. -/
theorem sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (I : PlainTable A)
    (σ : Strategy (I.game H E)) :
    SoundAt (I.game H E) σ (fun out => out.accepted = true) I.S (fun S => ∀ z : Witness S.m, ¬ S.Satisfies z)
      (I.soundError H E σ) := by
  let p : OutC F D → Prop := fun out => out.accepted = true ∧
    ¬ Committed A I.S I.sch (C0star A H E I.S I.sch I.hm I.ptLocal I.mPts σ.1 σ.2)
  have hev : ∀ c : Coins (I.game H E),
      ((play (I.game H E) σ c).accepted = true ∧ ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) →
      p (play (I.game H E) σ c) :=
    fun _ h => ⟨h.1, fun hcommitted => hcommitted.elim fun _ hM => h.2 _ hM.2⟩
  exact (prPlay_mono (g := I.game H E) (s := σ) hev).trans <| (prPlay_out (I.game H E) σ p).trans_le <|
    table_sound_compiled A hA H E I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal I.mPts I.hlay σ

variable {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {Blind : Type} {width : ℕ}
variable {commit : Security.Commitment Blind width}

open Classical in
/-- **Ordinary soundness of one plain Flock table for the circuit relation.** The verifier accepts a lowered
circuit statement that has no witness with probability at most `ε_sound(σ)`. -/
theorem sound_circuit {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (I : PlainTable A) (lowered : Lowered I.S P commit) (σ : Strategy (I.game H E)) :
    SoundAt (I.game H E) σ (fun out => out.accepted = true) lowered.statement
      (fun statement => ¬∃ w, statement.Holds BoolOp.eval w) (I.soundError H E σ) :=
  (sound hA H E I σ).mono fun hno _ hz => hno ⟨_, lowered.holds hz⟩

end FlockChain
