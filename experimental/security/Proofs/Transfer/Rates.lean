module

public import security.Proofs.Transfer.Sampling

/-! An inverse bound for checking a fixed number of positions.
    A strategy that passes often must frequently produce a report
    with few errors. No divisibility condition on the sample size. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity SPOT Classical
variable {W I : Type} {ws : List W} {k h a t : Nat}

private theorem groups (le : h ≤ k) (pos : 0 < h) :
    k ≤ 2*(k/h)*h := by
  have one : 1 ≤ k/h := (Nat.le_div_iff_mul_le pos).mpr (by simpa using le)
  have eq := Nat.mod_add_div k h
  rw [Nat.mul_assoc,Nat.mul_comm (k/h)]
  have : h ≤ h*(k/h) := by simpa using Nat.mul_le_mul_left h one
  have := Nat.mod_lt k pos
  omega

/-- If m ≤ k*t and more than 2/2^h of all inspections succeed,
    more than 1/2^h of the reports have at most 2*t*h errors. -/
theorem many_accurate (ids : List I) (le : h ≤ k) (pos : 0 < h)
    (cover : ids.length ≤ k*t) (wrong : W → I → Bool)
    (high : 2*(pairs ws (draws ids k)).length < 2^h * hits (pairs ws (draws ids k))
      (fun p => ∀ i ∈ p.2, wrong p.1 i ≠ true)) :
    ws.length < 2^h * hits ws (fun w => ids.countP (wrong w) ≤ 2*t*h) := by
  let good w := ids.countP (wrong w) ≤ 2*t*h
  let tests := draws ids k
  let pass (p : W × List I) := ∀ i ∈ p.2, wrong p.1 i ≠ true
  let rare (p : W × List I) := ¬good p.1 ∧ pass p
  have row (w) : 2^h * hits tests (fun l => rare (w,l)) ≤ tests.length := by
    by_cases small : good w
    · simp [hits,rare,small]
    let f i := decide (¬wrong w i = true)
    have eq := List.length_eq_countP_add_countP (wrong w) (l := ids)
    change ids.length = ids.countP (wrong w) + ids.countP f at eq
    have enough : ids.length ≤ (k/h)*(ids.length - ids.countP f) := by
      apply Nat.le_trans cover
      apply Nat.le_trans (Nat.mul_le_mul_right t (groups le pos))
      rw [show 2*(k/h)*h*t = (k/h)*(2*t*h) by ac_rfl]
      exact Nat.mul_le_mul_left _ (by unfold good at small; omega)
    have stop := repeated_bound ((Nat.le_div_iff_mul_le pos).mpr
      (by simpa using le : 1*h ≤ k)) enough (by omega) h
    have hk := Nat.sub_add_cancel (Nat.div_mul_le_self k h)
    have more := Nat.mul_le_mul (Nat.pow_le_pow_left
      (by omega : ids.countP f ≤ ids.length) (k-(k/h)*h)) stop
    rw [← Nat.mul_assoc,← Nat.pow_add,← Nat.pow_add,hk,Nat.mul_comm _ (2^h)] at more
    rw [hits.count _ (fun js => js.all f) (fun js => by simp [f,rare,small,pass,List.all_eq_true])]
    simpa only [tests,draws_length,draws_count] using more
  have few : 2^h * hits (pairs ws tests) rare ≤ ws.length * tests.length := by
    have bound := bound_rows ws tests rare (fun _ => True) (2^h) tests.length
      (by intro w _; simpa using row w)
    simpa [hits] using bound
  have normal := bound_rows ws tests (fun p => good p.1) good 1 tests.length
    (by intro w _; by_cases g : good w <;> simp [g,hits])
  rw [Nat.one_mul] at normal
  have cut := hits.split (pairs ws tests) (a := pass) (b := fun p => good p.1) (c := rare)
    (fun p h => if ok : good p.1 then .inl ok else .inr ⟨ok,h⟩)
  have h' := Nat.lt_of_lt_of_le high
    (Nat.mul_le_mul_left _ (Nat.le_trans cut (Nat.add_le_add_right normal _)))
  change 2*(pairs ws tests).length < 2^h * (hits ws good * tests.length + _) at h'
  rw [pairs_length,Nat.mul_add,← Nat.mul_assoc (2^h)] at h'
  exact Nat.lt_of_mul_lt_mul_right
    (show ws.length * tests.length < 2^h * hits ws good * tests.length from by omega)

end Verity.Transfer
