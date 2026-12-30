module

public import verity.circuits.Description

@[expose] public section

namespace Verity.CircuitDescription
variable {Op : Nat → Type}
section
variable {V : Type} (C : CircuitDescription Op) (eval : ∀ {n}, Op n → (Fin n → V) → V)

theorem evaluate_correct (x : C.Gate → V) (g : C.Gate) :
    C.correctAt eval (evaluate C eval x) g := by
  unfold CircuitDescription.correctAt
  cases h : C.gate g with
  | input => trivial
  | apply op src => rw [evaluate, h]

theorem evaluate_input (x : C.Gate → V) (g : C.Gate) (h : C.computed g = false) :
    evaluate C eval x g = x g := by
  rw [evaluate]
  cases gate : C.gate g with
  | input => rfl
  | apply op src => simp [CircuitDescription.computed, gate] at h

theorem evaluate_eq (x y : C.Gate → V) (valid : ∀ g, C.correctAt eval y g)
    (h : ∀ g, C.computed g = false → x g = y g) : evaluate C eval x = y := by
  funext g
  induction g using (measure (fun i : C.Gate => i.val)).wf.induction with
  | h g ih =>
    rw [evaluate]
    have eq := valid g
    unfold CircuitDescription.correctAt at eq
    cases gate : C.gate g with
    | input => exact h g (by simp [CircuitDescription.computed, gate])
    | apply op src =>
      rw [gate] at eq
      rw [eq]
      apply congrArg (eval op)
      funext i
      exact ih _ (src i).isLt

theorem evaluate_congr (x y : C.Gate → V) (h : ∀ g, C.computed g = false → x g = y g) :
    evaluate C eval x = evaluate C eval y :=
  evaluate_eq C eval x _ (evaluate_correct C eval y) fun g hg =>
    (h g hg).trans (evaluate_input C eval y g hg).symm

end
end Verity.CircuitDescription
