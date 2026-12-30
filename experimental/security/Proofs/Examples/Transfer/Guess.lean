module

public import security.Proofs.Transfer.Finite
public import verity.circuits.Program

/-! Counting exact guesses of k bits by toggling one bit at a time. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Classical
variable {X : Type} {k n : Nat}

def flip (p : Fin n) (x : Bits n) : Bits n := fun q => if q = p then !x q else x q

theorem twice (p : Fin n) (x : Bits n) : flip p (flip p x) = x := by
  funext b; by_cases h : b = p <;> simp [flip,h]

theorem guess {xs : List X} (u : Uniform xs) (A B : X → Bits k)
    (f : Fin k → X → X) (inv : ∀ i x, f i (f i x) = x)
    (stable : ∀ i x, A (f i x) = A x)
    (toggle : ∀ i x, B (f i x) = flip i (B x)) :
    2^k * hits xs (fun x => A x = B x) ≤ xs.length := by
  let good (is : List (Fin k)) (x : X) := ∀ i ∈ is, A x i = B x i
  have count (is : List (Fin k)) (nd : is.Nodup) :
      2^is.length * hits xs (good is) ≤ xs.length := by
    induction is with
    | nil => simp [hits,good]
    | cons i is ih =>
      obtain ⟨ne,nd'⟩ := List.nodup_cons.mp nd
      have invCount := permute (u.perm _ (inv i)) (good (i::is))
      have half : 2*hits xs (good (i::is)) ≤ hits xs (good is) := by
        rw [Nat.two_mul]
        have both (ys : List X) : hits ys (good (i::is)) +
            hits ys (fun x => good (i::is) (f i x)) ≤ hits ys (good is) := by
          induction ys with
          | nil => simp [hits]
          | cons x ys prev =>
            have keep : good (i::is) x → good is x :=
              fun h a ha => h a (List.mem_cons_of_mem _ ha)
            have keep' : good (i::is) (f i x) → good is x := by
              intro h a ha
              have diff : a ≠ i := by rintro rfl; contradiction
              simpa [stable,toggle,flip,diff] using h a (List.mem_cons_of_mem _ ha)
            have disjoint : good (i::is) x → ¬ good (i::is) (f i x) := by
              intro a b
              have one := a i (by simp)
              have two := b i (by simp)
              simp [stable,toggle,flip,one] at two
            simp only [hits,List.countP_cons,decide_eq_true_eq] at prev ⊢
            split <;> split <;> split <;> first | contradiction | omega | solve_by_elim
        simpa only [invCount] using both xs
      rw [List.length_cons,Nat.pow_succ,Nat.mul_assoc]
      exact Nat.le_trans (Nat.mul_le_mul_left _ half) (ih nd')
  have bound := count _ (List.nodup_finRange k)
  rw [List.length_finRange] at bound
  exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono xs
    (fun _ h i _ => congrFun h i))) bound

end Verity.Transfer.FullHash
