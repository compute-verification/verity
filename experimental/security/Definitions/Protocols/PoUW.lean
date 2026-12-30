module

/-! A position earns credit only when all of its prerequisites hold. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.PoUW
variable {W I B : Type}

/-- Every prerequisite must hold on the family used for the match. -/
def eligible (E : W → Prop) (positions : List I) (needs : I → List B)
    (good : W → B → Prop) (i : I) :=
  i ∈ positions ∧ ∀ b ∈ needs i, ∀ w, E w → good w b

/-- Exclude each position once if any prerequisite block is incorrect. -/
def credited (positions : List I) (needs : I → List B) (excluded : B → Bool) :=
  positions.filter fun i => (needs i).all fun b => !excluded b

end Verity.PoUW
