module

public import Proofs.Constructions.FlockTyped.InnerLaw
public import Proofs.Constructions.FlockTyped.Counts.Vanishing

/-! Soundness of the masked verifier's two linear tests at fixed pads.
The responses to the sacrifice challenge may depend on it. The rows
must be fixed before the independent batching challenges are drawn. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] {S : Constraints} {k : ℕ}

/-- Even when the two openings are chosen after ε, incorrect products
at fixed pads can satisfy all three rows for at most one ε. -/
theorem hits_sacrifice (elements : List F) (nodup : elements.Nodup)
    (h : Fin (padCount S) → F)
    (bad : ¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
      h (Slot.w : Slot S).index = h (Slot.x : Slot S).index * h (Slot.y : Slot S).index)) :
    hits elements (fun ε => ∃ ρ σ : F, ∀ e ∈ tripleRows (S := S) ε ρ σ, e.1.eval h = e.2.eval h) ≤ 1 := by
  refine (hits.mono _ ?_).trans (hits_affine elements nodup
    (h (Slot.product : Slot S).index - h (Slot.a : Slot S).index * h (Slot.b : Slot S).index)
    (h (Slot.w : Slot S).index - h (Slot.x : Slot S).index * h (Slot.y : Slot S).index)
    (by simpa only [sub_eq_zero] using bad))
  rintro ε ⟨ρ, σ, ok⟩
  exact ((sacrifice_iff h ε ρ σ).mp ok).2.2

omit [CharP F 2] in
theorem eval_batchRows (h : Fin k → F) (rows : List (Equation (Affine F k))) (γ : Fin rows.length → F) :
    (batchRows rows (List.ofFn γ)).eval h =
      ∑ i : Fin rows.length, (rows[i].1.eval h + rows[i].2.eval h) * γ i := by
  unfold batchRows
  rw [batchRows_part (fun a : Affine F k => a.eval h) (fun a b => eval_add a b h)
    (fun a g => eval_mul a g h) rows (List.ofFn γ) 0 (by simp), eval_zero, zero_add]
  simp [eval_add, List.getD_eq_getElem?_getD]

/-- If even one row fails at the fixed pads, at most one choice of its
coefficient can make the batch vanish for each choice of the others. -/
theorem hits_batch (elements : List F) (nodup : elements.Nodup)
    (h : Fin k → F) (rows : List (Equation (Affine F k)))
    (bad : ¬ ∀ e ∈ rows, e.1.eval h = e.2.eval h) :
    hits (draws elements rows.length) (fun γ => (batchRows rows (List.ofFn γ)).eval h = 0) ≤
      elements.length ^ (rows.length - 1) := by
  simp only [eval_batchRows]
  apply hits_linear elements nodup
  by_contra! all
  apply bad
  intro e he
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp he
  apply add_right_cancel (b := (rows.get i).2.eval h)
  rw [CharTwo.add_self_eq_zero]
  exact all i

/-- The two tests together cost at most 2/|elements|. Only h is fixed
before ε. All n rows, including the three sacrifice rows, may depend on ε.
No coefficient of the batch may be used to choose them. -/
theorem hits_inner_rows (elements : List F) (nodup : elements.Nodup) (h : Fin (padCount S) → F)
    (rows : F → List (Equation (Affine F (padCount S)))) (n : ℕ) (pos : 0 < n)
    (size : ∀ ε, (rows ε).length = n)
    (contains : ∀ ε, ∃ ρ σ, tripleRows (S := S) ε ρ σ ⊆ rows ε) :
    (elements.map fun ε => hits (draws elements n) fun γ =>
      (batchRows (rows ε) (List.ofFn γ)).eval h = 0 ∧
        ¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
          ∀ e ∈ rows ε, e.1.eval h = e.2.eval h)).sum ≤ 2 * elements.length ^ n := by
  classical
  let exceptional := fun ε => h (Slot.product : Slot S).index ≠
    h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
    ∃ ρ σ : F, ∀ e ∈ tripleRows (S := S) ε ρ σ, e.1.eval h = e.2.eval h
  have count : hits elements exceptional ≤ 1 := by
    by_cases ok : h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index
    · rw [hits.zero elements (event := exceptional) (fun _ _ ex => ex.1 ok)]; exact Nat.zero_le _
    · exact (hits.mono _ fun _ ex => ex.2).trans (hits_sacrifice elements nodup h fun p => ok p.1)
  have bound {A : Type} (l : List A) (P : A → Prop) : hits l P ≤ l.length :=
    (hits.mono l (fun _ _ => trivial)).trans_eq (hits.all l (fun _ _ => trivial))
  refine Nat.le_trans (sum_le (g := fun ε => if exceptional ε then elements.length ^ n
    else elements.length ^ (n - 1)) _ ?_) ?_
  · intro ε _
    split
    · exact (bound _ _).trans_eq (length_draws elements n)
    · next good =>
      by_cases valid : ∀ e ∈ rows ε, e.1.eval h = e.2.eval h
      · obtain ⟨ρ, σ, sub⟩ := contains ε
        have closed := not_not.mp (fun wrong => good ⟨wrong, ρ, σ, fun e he => valid e (sub he)⟩)
        exact Nat.le_trans (Nat.le_of_eq (hits.zero _ fun _ _ ok => ok.2 ⟨closed, valid⟩)) (Nat.zero_le _)
      · have fail := hits_batch elements nodup h (rows ε) valid
        rw [size ε] at fail
        exact (hits.mono _ fun _ ok => ok.1).trans fail
  · rw [Common.sum_two exceptional _ (elements.length ^ n) (elements.length ^ (n - 1)) elements
      (fun _ _ he => by simp [he]) (fun _ _ he => by simp [he])]
    refine (Nat.add_le_add (Nat.mul_le_mul_right _ count) (Nat.mul_le_mul_right _ (bound _ _))).trans_eq ?_
    rw [← pow_succ', Nat.sub_add_cancel pos, one_mul, two_mul]

/-- Once the batch, pads and sealed value are fixed, a false batch can
pass the dot product check at one β at most, even with adaptive padding. -/
theorem hits_padDot (elements : List F) (nodup : elements.Nodup)
    (l : Affine F k) (h μ : Fin k → F) (τ : F) (bad : l.eval h ≠ 0) :
    hits elements (fun β => ∃ y : List F, (∀ i : Fin k, y.getD i 0 = h i + β * μ i) ∧
      padDot l.coeff y = l.const + β * τ) ≤ 1 := by
  refine (hits.mono _ ?_).trans (hits_affine elements nodup
    (padDot l.coeff (List.ofFn μ) - τ) (l.eval h) fun both => bad both.2)
  rintro β ⟨y, consistent, eq⟩
  exact (padDot_iff l h μ β τ y consistent).mp eq

end Constructions.FlockTyped
