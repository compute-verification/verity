module

public import security.Proofs.Examples.Salted

@[expose] public section

namespace Verity.Example.Changing
open Salted

/-- All operands and the salt are zero. Only output r is incorrect. -/
def run (r : Fin 4) : Bits 19 := fun g => g == resultGate r

theorem incorrect : ∀ r j : Fin 4, M (run r) j ↔ j = r := by
  unfold M
  decide

theorem onePerRun (r i j : Fin 4) (hi : M (run r) i) (hj : M (run r) j) : i = j :=
  ((incorrect r i).mp hi).trans ((incorrect r j).mp hj).symm

theorem everyPosition (j : Fin 4) : ∃ r, M (run r) j :=
  ⟨j, (incorrect j j).mpr rfl⟩

/-- The target is the run bit. Choosing its source after seeing the run
    succeeds even though neither fixed source computes that function. -/
def sources : Bits 2 := fun i => i == 1

theorem changingSource :
    (∀ b : Bool, ∃ i, sources i = b) ∧ ¬ ∃ i, ∀ b : Bool, sources i = b := by
  decide

end Verity.Example.Changing
