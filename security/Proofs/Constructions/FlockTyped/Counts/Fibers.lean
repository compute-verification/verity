module

public import Proofs.Constructions.FlockTyped.Counts.Draws

/-! Counting an event of a block of coins fiber by fiber: an event of the first a coins and the k after them that
holds, at every first a, on at most b of the k (`hits_fiber`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity
open Constructions.Common (hits_map)

variable {E : Type}

/-- **Fiber by fiber.** If P x holds on at most b of the draws of k coins at every x, the draws of a + k coins whose
first a coins x and next k coins y satisfy P x y number at most |elements|^a · b. -/
theorem hits_fiber (elements : List E) (b : ℕ) : ∀ (n a k : ℕ) (h : a + k = n) (P : (Fin a → E) → (Fin k → E) → Prop),
    (∀ x, hits (draws elements k) (P x) ≤ b) →
    hits (draws elements n) (fun r => P (fun i => r ⟨i.val, by omega⟩) fun j => r ⟨a + j.val, by omega⟩) ≤
      elements.length ^ a * b
  | n, 0, k, h, P, few => by
    obtain rfl : n = k := by omega
    have same : ∀ r : Fin n → E, (fun j : Fin n => r ⟨0 + j.val, by omega⟩) = r := fun r =>
      funext fun j => congrArg r (Fin.ext (Nat.zero_add _))
    have none : ∀ r : Fin n → E, (fun i : Fin 0 => r ⟨i.val, by omega⟩) = Fin.elim0 := fun r =>
      funext fun i => i.elim0
    simp only [same, none, pow_zero, one_mul]
    exact few Fin.elim0
  | 0, a + 1, k, h, _, _ => absurd h (by omega)
  | n + 1, a + 1, k, h, P, few => by
    rw [draws, hits.flatMap]
    have each : ∀ e : E, hits ((draws elements n).map fun t => Fin.cons e t)
        (fun r : Fin (n + 1) → E => P (fun i : Fin (a + 1) => r ⟨i.val, by omega⟩)
          fun j : Fin k => r ⟨a + 1 + j.val, by omega⟩) ≤ elements.length ^ a * b := by
      intro e
      rw [hits_map]
      have first : ∀ t : Fin n → E, (fun i : Fin (a + 1) => (Fin.cons e t : Fin (n + 1) → E) ⟨i.val, by omega⟩) =
          Fin.cons e fun i : Fin a => t ⟨i.val, by omega⟩ := fun t => funext fun i => by
        cases i using Fin.cases with
        | zero => rfl
        | succ i =>
          rw [show (⟨(Fin.succ i).val, by omega⟩ : Fin (n + 1)) = Fin.succ ⟨i.val, by omega⟩ from Fin.ext (by simp),
            Fin.cons_succ, Fin.cons_succ]
      have rest : ∀ t : Fin n → E, (fun j : Fin k => (Fin.cons e t : Fin (n + 1) → E) ⟨a + 1 + j.val, by omega⟩) =
          fun j => t ⟨a + j.val, by omega⟩ := fun t => funext fun j => by
        rw [show (⟨a + 1 + j.val, _⟩ : Fin (n + 1)) = Fin.succ ⟨a + j.val, by omega⟩ from Fin.ext (by simp; omega),
          Fin.cons_succ]
      simp only [first, rest]
      exact hits_fiber elements b n a k (by omega) (fun x y => P (Fin.cons e x) y) fun x => few _
    refine Nat.le_trans (sum_le _ fun e _ => each e) (Nat.le_of_eq ?_)
    rw [Verity.sum_const, pow_succ]; ring

end Constructions.FlockTyped
