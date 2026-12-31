module

public import Proofs.Constructions.FlockTyped.OpeningRing

/-! An out-of-domain sample's law, at a field of characteristic 2 (`sample_correct`, the library's `SampleCorrect`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- **A sample's law** (`SampleCorrect`). -/
theorem sample_correct : SampleCorrect (E := F) := by
  intro g z
  rw [sample_eq]
  refine ⟨rfl, ?_⟩
  rw [inner_eq]
  simp only [foldl_range, ofE_sum, Function.comp, ofE_mul]

end Constructions.FlockTyped
