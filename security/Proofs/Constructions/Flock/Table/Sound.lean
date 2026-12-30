module

public import Proofs.Constructions.Flock.Table.Game
public import Proofs.Core.Game.Rerun

/-!
# Soundness of one Flock table

`sound`: a probability over the coins of one play, at a fixed statement.
-/

@[expose] public section

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

open Classical in
/-- For any prover, at a fixed statement that no witness satisfies and under any leaf scheme, one play is accepted with
probability at most the soundness error. -/
theorem sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : FlockTable A) (σ : Strategy (I.game H E Lf)) :
    SoundAt (I.game H E Lf) σ (fun out => out.accepted = true) I.S (fun S => ∀ z : Witness S.m, ¬ S.Satisfies z)
      (I.soundError H E Lf σ) := by
  let p : OutCL F D Sl → Prop := fun out => out.accepted = true ∧
    ¬ Committed A I.S I.sch (C0starL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1 σ.2)
  have hev : ∀ c : Coins (I.game H E Lf),
      ((play (I.game H E Lf) σ c).accepted = true ∧ ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) →
      p (play (I.game H E Lf) σ c) :=
    fun _ h => ⟨h.1, fun hc => hc.elim fun _ hM => h.2 _ hM.2⟩
  refine (prPlay_mono (g := I.game H E Lf) (s := σ) hev).trans <| (prPlay_out (I.game H E Lf) σ p).trans_le <|
    (table_sound_compiledL A hA H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal I.mPts I.hlay
      σ).trans (le_of_eq ?_)
  unfold FlockTable.soundError FlockTable.epsMinus epsCminusL
  ring

end FlockArgument
