import security.Proofs.Protocols.PoUW

namespace Verity.PoUW
variable {W G I B : Type}

/-- Every prerequisite must hold on the family used for the match. -/
def eligible (E : W → Prop) (positions : List I) (needs : I → List B)
    (good : W → B → Prop) (i : I) :=
  i ∈ positions ∧ ∀ b ∈ needs i, ∀ w, E w → good w b

def credited (positions : List I) (needs : I → List B) (excluded : B → Bool) :=
  positions.filter fun i => (needs i).all fun b => !excluded b

theorem Matches.after_exclusions {E : W → Prop} {τ : W → G → Bool}
    {v : W → I → Bool} {S : G → Prop} {positions : List I} {needs : I → List B}
    {good : W → B → Prop} (work : Matches E τ v S (eligible E positions needs good))
    (excluded : B → Bool) (clear : ∀ b, excluded b = false → ∀ w, E w → good w b) :
    Matches E τ v S (· ∈ credited positions needs excluded) := by
  intro i h
  obtain ⟨inside,ok⟩ := List.mem_filter.mp h
  exact work i ⟨inside,fun b hb => clear b (by simpa using List.all_eq_true.mp ok b hb)⟩

end Verity.PoUW
