module

public import security.Proofs.Accounting.Compute.Conditional
public import security.Proofs.Finite
public import security.Proofs.Protocols.Compute

@[expose] public section

namespace Verity
open CircuitDescription
variable {Run Block Pos : Type}

namespace Compute
open Replay

def coversErrors (D : Block → Bool) (M : Block → Prop) := ∀ b, D b = false → ¬ M b

/-- Fix one exclusion. Credit only values with fixed, distinct sources
    on its covered runs. The comparison circuit's task bound must hold
    on the entire experiment, even when those runs are rare. -/
theorem task_bound_of_exclusions {Op : Nat → Type} (C : CircuitDescription Op)
    (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)
    (runs : List Run) (one : Run → Prop) (M : Run → Block → Prop) (D : Block → Bool)
    (x : Run → C.Trace) (v : Run → Pos → Bool)
    (valid : ∀ w, one w → ∀ g, C.correctAt eval (x w) g)
    (batch : Batch Pos Block)
    (work : Matches (fun w => one w ∧ coversErrors D (M w)) x v (· ∈ C.computedGates)
      (batch.supportedOn (fun w => one w ∧ coversErrors D (M w)) (fun w b => ¬M w b)))
    (separate : DistinctOn (fun w => one w ∧ coversErrors D (M w)) v (batch.survivors D))
    (task : Run → (Fin C.outputCount → Bool) → Prop) (η : Nat)
    (hard : ∀ y, (available C x v (batch.survivors D)) ⟶[eval, (fun _ => True), (C.computedGates.length - (batch.survivors D).length)] y →
      hits runs (fun w => task w (y w)) ≤ η) :
    hits runs (fun w => (one w ∧ coversErrors D (M w)) ∧ task w (x w ∘ C.output)) ≤ η := by
  let E := fun w => one w ∧ coversErrors D (M w)
  obtain ⟨r,used,cost,ok⟩ := residual_of_matches C eval E x v (fun w h => valid w h.1)
    (batch.survivors D) (work.after_exclusions batch D (fun b hb _ h => h.2 b hb)) separate
  obtain ⟨q,price,f,o,same⟩ := recover_outputs eval C E x v _ r used cost ok
  let y := fun w => evaluate q eval (available C x v (batch.survivors D) w ∘ f) ∘ o
  apply Nat.le_trans _ (hard y ⟨q,price,f,o,fun _ _ => rfl⟩)
  apply hits.mono
  intro w h
  exact (show y w = x w ∘ C.output from same w h.1).symm ▸ h.2

end Compute
end Verity
