import Proofs.Flock.Soundness.CompiledSound
import Proofs.Flock.Chain.Table

/-!
# Ordinary soundness of one plain Flock table

At one table (`PlainTable`), one statement and one strategy `σ`: if no witness satisfies the statement, the
verifier accepts with probability at most `ε_sound(σ)` (`PlainTable.soundError`). The statement is fixed;
nothing here quantifies over statements.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

open Classical in
/-- **Ordinary soundness of one plain Flock table**, at a fixed statement: a prover `σ` makes the verifier
accept a statement no witness satisfies with probability at most `ε_sound(σ)`. -/
theorem sound {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (I : PlainTable A)
    (σ : Strategy (I.game H E)) (hno : ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) :
    expect (ind fun out : OutC F D => out.accepted = true) (I.game H E) σ ≤ I.soundError H E σ :=
  (expect_mono (fun _ => ind_le_ind (q := fun out : OutC F D => out.accepted = true ∧
    ¬ Committed A I.S I.sch (C0star A H E I.S I.sch I.hm I.ptLocal I.mPts σ.1 σ.2))
    fun h => ⟨h, fun hc => hc.elim fun _ hM => hno _ hM.2⟩) _ σ).trans
    (table_sound_compiled A hA H E I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hsch I.hm I.ptLocal I.mPts I.hlay σ)

end FlockChain
