import Proofs.Flock.Argument.Table.Game
import Proofs.Core.Game.Rerun

/-!
# Ordinary soundness of one plain Flock table

`Game.SoundAt` at one table (`PlainTable`), one statement, one leaf scheme and one strategy `σ`: over one play of
`σ`, the verifier accepts while no witness satisfies the statement with probability at most `ε_sound(σ)`
(`PlainTable.soundError`). The statement is fixed; nothing here quantifies over statements.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

open Classical in
/-- **Ordinary soundness of one plain Flock table**, at a fixed statement and any leaf scheme: over one play of a
prover `σ`, the verifier accepts a statement no witness satisfies with probability at most `ε_sound(σ)`. -/
theorem sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) (σ : Strategy (I.game H E Lf)) :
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
  unfold PlainTable.soundError PlainTable.epsMinus epsCminusL
  ring

end FlockArgument
