module

public import security.Definitions.Protocols.Compute
public import security.Proofs.Correspondence

@[expose] public section

namespace Verity
open Compute
variable {W G I B : Type}

theorem Matches.after_exclusions {E : W → Prop} {τ : W → G → Bool}
    {v : W → I → Bool} {S : G → Prop} (batch : Batch I B)
    {good : W → B → Prop} (work : Matches E τ v S (batch.supportedOn E good))
    (excluded : B → Bool) (clear : ∀ b, excluded b = false → ∀ w, E w → good w b) :
    Matches E τ v S (· ∈ batch.survivors excluded) := by
  intro i h
  obtain ⟨inside,ok⟩ := List.mem_filter.mp h
  exact work i ⟨inside,fun b hb => clear b (by simpa using List.all_eq_true.mp ok b hb)⟩

end Verity
