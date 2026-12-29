module

public import security.Proofs.Accounting.Compute.Conditional
public import security.Proofs.Finite

@[expose] public section

namespace Verity
open CircuitDescription
variable {Run Block Pos : Type}

namespace PoUW

def covers (D : Block → Bool) (M : Block → Prop) := ∀ b, D b = false → ¬ M b

/-- Fix one exclusion. Credit only values with fixed, distinct sources
    on its covered runs. The comparison circuit's task bound must hold
    on the entire experiment, even when those runs are rare. -/
theorem bound {Op : Nat → Type} (C : CircuitDescription Op)
    (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool)
    (runs : List Run) (one : Run → Prop) (M : Run → Block → Prop) (D : Block → Bool)
    (x : Run → C.Trace) (v : Run → Pos → Bool)
    (valid : ∀ w, one w → ∀ g, C.correctAt eval (x w) g)
    (positions : List Pos) (needs : Pos → List Block)
    (work : Matches (fun w => one w ∧ covers D (M w)) x v (· ∈ C.computedGates)
      (eligible (fun w => one w ∧ covers D (M w)) positions needs (fun w b => ¬M w b)))
    (separate : DistinctOn (fun w => one w ∧ covers D (M w)) v (credited positions needs D))
    (task : Run → (Fin C.outputCount → Bool) → Prop) (η : Nat)
    (hard : ∀ y, (given C x v (credited positions needs D)) ⟶[eval, (fun _ => True), (C.computedGates.length - (credited positions needs D).length)] y →
      hits runs (fun w => task w (y w)) ≤ η) :
    hits runs (fun w => (one w ∧ covers D (M w)) ∧ task w (x w ∘ C.output)) ≤ η := by
  let E := fun w => one w ∧ covers D (M w)
  obtain ⟨r,used,cost,ok⟩ := residual C eval E x v (fun w h => valid w h.1)
    positions needs D (fun w b => ¬M w b) (fun b hb _ h => h.2 b hb) work separate
  obtain ⟨q,price,f,o,same⟩ := rebuild eval C E x v _ r used cost ok
  let y := fun w => evaluate q eval (given C x v (credited positions needs D) w ∘ f) ∘ o
  apply Nat.le_trans _ (hard y ⟨q,price,f,o,fun _ _ => rfl⟩)
  apply hits.mono
  intro w h
  exact (show y w = x w ∘ C.output from same w h.1).symm ▸ h.2

end PoUW
end Verity
