import Proofs.Constructions.Flock.Table.Sound
import Proofs.Flock.Soundness.Refine.LiveCompiled
import Proofs.Flock.Soundness.Discharge.Exec.CompiledTableL

/-!
# From the table game to the verifier that runs

`live_sound` carries the table's soundness error to a prover that writes a session against live coins (`liveTable`),
given that every outcome the code accepts decodes to a run of the game (`Decodes`). The coin tree's openings are not
read: the challenger's coins are taken to be uniform draws.
-/

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Refine
open FlockSoundness.Discharge.Exec Verity Verity.Game

local notation "𝔽" => FlockLevel3.GF128

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {D Sl : Type} [Inhabited D] [Inhabited Sl]

open Classical in
/-- The table's output under a leaf scheme: both repetitions' verdicts, and both openings against the cap. -/
noncomputable def tableOut (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D) (Lf : Merkle.Leaf (List 𝔽) Sl D H)
    (cap : Cap D) (pend : PendL 𝔽 D × PendL 𝔽 D) (os : Opens 𝔽 D × Salts Sl) : OutCL 𝔽 D Sl :=
  ⟨pend.1.verdict os.1 && pend.2.verdict os.1 &&
    decide (OpensOKL H E Lf cap 0 pend.1 os.1 os.2 ∧ OpensOKL H E Lf cap 1 pend.2 os.1 os.2), cap, pend, os.1, os.2⟩

open Classical in
/-- Against any live prover, the code's verdict `pL` holds on a table statement no witness satisfies with probability at
most the soundness error of the simulated prover, under any leaf scheme. -/
theorem live_sound {A : Arith 𝔽 K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List 𝔽) D)
    (Lf : Merkle.Leaf (List 𝔽) Sl D H) (I : PlainTable A) (pL : LiveOut I.mPts → Prop)
    (opn : Array ByteArray → Opens 𝔽 D × Salts Sl) (dg : ByteArray → ByteArray)
    (dec : ℕ → ByteArray → List FlockSoundness.Game.Msg) (one : ℕ → Bool)
    (fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg) (capOf : ByteArray → Cap D) (N : ℕ)
    (hdec : Decodes (tableOut H E Lf) pL (·.accepted = true) opn dec one fin capOf
      (fun pts (r : Fin 2) => repC (D := D) A r.val I.S I.sch I.hm (extraClaims I.S I.ptLocal I.mPts pts)))
    (Pr : Strategy (liveTable dg I.mPts N)) (hno : ∀ z : Witness I.S.m, ¬ I.S.Satisfies z) :
    (prob pL (liveTable dg I.mPts N) Pr).toReal ≤
      I.soundError H E Lf ((simTable (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
        (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr) := by
  have hle := live_le (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec Pr
  generalize hσ : ((simTable (tableOut H E Lf) pL (·.accepted = true) opn dg dec one fin capOf N _
    (fun _ _ => allInh_repC A _ I.S _ I.hm _) hdec).strategy Pr : Strategy (I.game H E Lf)) = σ at hle ⊢
  have hfin : prob (fun o : OutCL 𝔽 D Sl => o.accepted = true) (I.game H E Lf) σ ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.one_ne_top (prob_le_one _ _ _)
  refine (ENNReal.toReal_mono hfin hle).trans ?_
  refine le_of_eq_of_le (Verity.Game.prob_toReal _ _ σ) ?_
  exact (sound hA H E Lf I σ).expect_le hno

end FlockArgument
