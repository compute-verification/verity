import Proofs.Flock.Chain.Table

/-!
# Ordinary soundness of one plain Flock table

At one table (`PlainTable`), one statement, one leaf scheme and one strategy `σ`: if no witness satisfies the
statement, the verifier accepts with probability at most `ε_sound(σ)` (`PlainTable.soundError`). The statement is
fixed; nothing here quantifies over statements.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

open Classical in
/-- **Ordinary soundness of one plain Flock table**, at a fixed statement and any leaf scheme: a prover `σ` makes the
verifier accept a statement no witness satisfies with probability at most `ε_sound(σ)`. -/
theorem sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) (σ : Strategy (I.game H E Lf))
    (hno : ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) :
    expect (ind fun out : OutCL F D Sl => out.accepted = true) (I.game H E Lf) σ ≤ I.soundError H E Lf σ := by
  refine ((expect_mono (fun _ => ind_le_ind (q := fun out : OutCL F D Sl => out.accepted = true ∧
    ¬ Committed A I.S I.sch (C0starL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1 σ.2))
    fun h => ⟨h, fun hc => hc.elim fun _ hM => hno _ hM.2⟩) _ σ).trans
    (table_sound_compiledL A hA H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal I.mPts I.hlay
      σ)).trans (le_of_eq ?_)
  unfold PlainTable.soundError PlainTable.epsMinus epsCminusL
  ring

end FlockChain
