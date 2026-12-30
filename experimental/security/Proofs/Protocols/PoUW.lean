module

public import security.Definitions.Protocols.PoUW
public import security.Proofs.Correspondence

@[expose] public section

namespace Verity
open PoUW
variable {W G I B : Type}

theorem Matches.after_exclusions {E : W → Prop} {τ : W → G → Bool}
    {v : W → I → Bool} {S : G → Prop} {positions : List I} {needs : I → List B}
    {good : W → B → Prop} (work : Matches E τ v S (eligible E positions needs good))
    (excluded : B → Bool) (clear : ∀ b, excluded b = false → ∀ w, E w → good w b) :
    Matches E τ v S (· ∈ credited positions needs excluded) := by
  intro i h
  obtain ⟨inside,ok⟩ := List.mem_filter.mp h
  exact work i ⟨inside,fun b hb => clear b (by simpa using List.all_eq_true.mp ok b hb)⟩

end Verity
