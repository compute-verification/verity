import security.Properties.PoUW
import security.Proofs.Finite

/-! Theorem 1 of PoUW: the gap game and work-weighted sampling give
    exhaustion, and their errors add. -/
set_option autoImplicit false
namespace Verity.Properties.PoUW
open Rounds

variable {I : Inputs} {Q R Tape Coins Workload X : Type}
  (a : Audit I Q R Tape Coins Workload X) (M : Model Q R Tape Coins)

theorem exhausts (credit : M.Program → Workload → Trial Q R Tape Coins → Rat)
    {g εs εopen : Rat} {t : Nat} {δ : Workload → Nat → Rat} (hg : g ≤ 1)
    (gap : Gap a M credit g δ) (sampling : Sampling a M credit t εs εopen) :
    Exhausts a M g εs fun x q => samplingError t εs + εopen + δ x q := by
  intro x prog T q bounded budget
  have cover : ∀ r, (accepted a M prog x r ∧ ¬breaks M prog r) →
      (accepted a M prog x r ∧ credit prog x r < (1 - εs) * a.registered x ∧ ¬breaks M prog r) ∨
      (T < (1 - g) * credit prog x r ∧ ¬breaks M prog r) := by
    rintro r ⟨accept, intact⟩
    by_cases low : credit prog x r < (1 - εs) * a.registered x
    · exact Or.inl ⟨accept, low, intact⟩
    · have scaled := Rat.mul_le_mul_of_nonneg_left (show (1 - εs) * a.registered x ≤ credit prog x r by grind)
        (show (0 : Rat) ≤ 1 - g by grind)
      exact Or.inr ⟨by grind, intact⟩
  have both := (Rat.natCast_le_natCast).mpr (hits.split (a.experiment x).trials cover)
  have low := sampling x prog
  have high := gap x prog T q bounded
  simp only [Experiment.atMost, atMost, Rat.natCast_add] at both low high ⊢
  show (hits _ _ : Rat) ≤ _
  grind

end Verity.Properties.PoUW
